# !! This script is AI generated !!
# The goal was to adapt NanoQuant to our framework

import argparse
import gc
import json
import logging
import math
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "NanoQuant" / "src"))
sys.path.insert(0, str(ROOT / "src"))


def _linear_cross_entropy(embs, classifier, labels, shift=0):
    """Plain PyTorch replacement for cut_cross_entropy.linear_cross_entropy."""
    logits = (embs @ classifier.T).float()
    if shift:
        logits = logits[:, :-shift, :]
        labels = labels[:, shift:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


# Recent PyTorch removed TorchScript: make the two decorators/helpers used by NanoQuant no-ops
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn
if not hasattr(torch.jit, "is_scripting"):
    torch.jit.is_scripting = lambda: False

sys.modules["cut_cross_entropy"] = types.SimpleNamespace(linear_cross_entropy=_linear_cross_entropy)
if "loguru" not in sys.modules:
    try:
        import loguru  # noqa: F401
    except ImportError:
        sys.modules["loguru"] = types.SimpleNamespace(logger=logging.getLogger("nanoquant"))

from nanoquant.core.admm_nq import factorize_admm_nanoquant  
from nanoquant.core.importance import collect_stats, get_shrunk_stats, register_stats  
from nanoquant.modules.linear import NanoQuantLinear  
from nanoquant.optimi import AdamW 
from nanoquant.utils.hf_compat import (disable_activation_checkpointing, resolve_layer_kwargs,  
                                       sanitize_layer_kwargs, unwrap_layer_output)
from nanoquant.utils.load_utils import cache_inputs_and_kwargs 
from nanoquant.utils.utils import (calculate_ranks, find_layers, get_decoder_layers,  
                                   get_layers_to_factorize)

from bitdescent.modeling import load_model_and_tokenizer


# We reuse the original code in third_party/NanoQuant for the pieces that are
# device-agnostic (ADMM factorization, NanoQuantLinear, calibration statistics,
# rank allocation, input caching) and re-implement here the drivers that had
# "cuda" hard-coded (block reconstruction, tuning loops, model-level KD).
# The block/tuning logic is copied from core/compress_block.py and
# core/compress_model.py

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cleanup():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def weighted_mse(pred, tgt, importance):
    return ((pred.float() - tgt.float()).square() * importance).sum()


def get_calib_data(tokenizer, source, n_samples, seqlen, seed, data_path):
    """Returns a LongTensor [n_samples, seqlen] of random windows (no BOS, like our evaluation)."""
    g = np.random.default_rng(seed)
    if source == "fineweb":
        tokens = np.load(data_path, mmap_mode="r")
    elif source == "wikitext2":
        from datasets import load_dataset
        texts = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
        tokens = tokenizer("\n\n".join(texts), return_tensors="np", add_special_tokens=False).input_ids[0]
    else:
        raise ValueError(source)
    starts = g.integers(0, len(tokens) - seqlen - 1, size=n_samples)
    return torch.stack([torch.from_numpy(np.asarray(tokens[s:s + seqlen]).astype(np.int64)) for s in starts])


# Differences from the original, all documented in the README:
#   - device = mps (or cpu) instead of cuda; ADMM runs on CPU in fp32 by default;
#   - cut_cross_entropy is replaced by a plain PyTorch cross-entropy;
#   - KD stage computes teacher logits on the fly (no 17 GB logits cache);
#   - no per-block WikiText perplexity during compression (we evaluate at the end);
#   - calibration data: FineWeb-Edu (default, same data as our QAT runs) or wikitext2.


# ---------------------------------------------------------------------------
# Tuning loops (from core/compress_block.py, device made a parameter)
# ---------------------------------------------------------------------------
def make_scheduler(optimizer, total_steps, lr):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-4 * lr)


@torch.enable_grad()
def run_block_tuning(block, optimizer, scheduler, inputs, targets, importance, kwargs, epochs, batch_size, tag):
    n = inputs.shape[0]
    numel = targets.numel()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(n):
            idx = perm[i].item()
            y = unwrap_layer_output(block(inputs[idx:idx + 1], **kwargs))
            loss = weighted_mse(y, targets[idx:idx + 1], importance)
            (loss / batch_size).backward()
            if (i + 1) % batch_size == 0 or (i + 1) == n:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += loss.item()
        print(f"\t\t[{tag}] epoch {epoch + 1:02d}/{epochs:02d}  block loss {epoch_loss / numel:.4e}")


def tune_nonfact(block, inputs, targets, importance, kwargs, cfg):
    """Tune the still full-precision linear weights of the block to absorb previous quantization errors."""
    params = []
    for m in block.modules():
        if type(m) is nn.Linear:
            m.weight.requires_grad = True
            params.append(m.weight)
    if not params:
        return
    steps = math.ceil(inputs.shape[0] / cfg.nonfact_batch_size) * cfg.nonfact_epochs
    opt = AdamW(params, lr=cfg.nonfact_lr, weight_decay=0)
    run_block_tuning(block, opt, make_scheduler(opt, steps, cfg.nonfact_lr), inputs, targets, importance, kwargs,
                     cfg.nonfact_epochs, cfg.nonfact_batch_size, "nonfact")
    for p in params:
        p.requires_grad = False
    block.zero_grad(set_to_none=True)


def tune_fact(block, nano_linear, inputs, targets, importance, kwargs, cfg):
    """Tune latent binary matrices + scales of the freshly factorized layer (STE), then harden them."""
    groups = {"binary": [], "scale": [], "bias": []}
    for m in block.modules():
        for name, p in m.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            tag = getattr(p, "optim_group", None)
            if tag is None and p.ndim == 1 and "bias" in name:
                tag = "bias"
            if tag in groups:
                groups[tag].append(p)
    lrs = {"binary": cfg.fact_binary_lr, "scale": cfg.fact_scale_lr, "bias": cfg.fact_scale_lr}
    param_groups = [{"params": v, "lr": lrs[k]} for k, v in groups.items() if v]
    steps = math.ceil(inputs.shape[0] / cfg.fact_batch_size) * cfg.fact_epochs
    opt = AdamW(param_groups, weight_decay=0)
    run_block_tuning(block, opt, make_scheduler(opt, steps, cfg.fact_scale_lr), inputs, targets, importance, kwargs,
                     cfg.fact_epochs, cfg.fact_batch_size, "fact")
    nano_linear.finalize()


@torch.no_grad()
def factorize_and_replace(block, name, rank, cfg, dev):
    """ADMM factorization W ~ diag(s_post) U V diag(s_pre), then turn the nn.Linear into a NanoQuantLinear."""
    lin = find_layers(block)[name]
    W = lin.weight.data.clone()
    adev = torch.device(cfg.admm_device)
    t0 = time.time()
    res = factorize_admm_nanoquant(
        W.to(adev, torch.float32), lin.i_norm.to(adev, torch.float32), lin.o_norm.to(adev, torch.float32),
        mid_rank=rank, outer_iters=cfg.admm_iters, inner_iters=5, reg=3e-2,
        is_transpose=W.shape[0] < W.shape[1], rho_scheduler="linear", print_admm_steps=False)
    t_admm = time.time() - t0
    err = (res["W_final"].float().cpu() - W.float().cpu()).square().sum() / W.float().square().sum()
    # move factors to the working device BEFORE creating parameters (keeps the optim_group tags)
    res = argparse.Namespace(**{k: v.to(dev) for k, v in res.items()})
    lin.__class__ = NanoQuantLinear
    lin.__quant_convert__(do_train=cfg.fact_epochs > 0, rank=rank, factor_results=res)
    print(f"\t\tADMM rank {rank}: relative weight error {err.item():.4f} ({t_admm:.1f}s)")
    return lin


# ---------------------------------------------------------------------------
# Block-wise reconstruction (from core/compress_model.py: compress_block_recon)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compress_blocks(model, fp_model, calib, cfg, dev):
    model.cpu()
    for m in (model, fp_model):
        disable_activation_checkpointing(m)
        m.eval()
        m.config.use_cache = False
    q_blocks, fp_blocks = get_decoder_layers(model), get_decoder_layers(fp_model)
    names = get_layers_to_factorize(model.config.model_type)
    ranks = calculate_ranks(model, names, {"bits": cfg.bits, "admm_type": "nanoquant"})

    fp_inputs, kwargs = cache_inputs_and_kwargs(fp_model, calib, dev)
    kwargs = sanitize_layer_kwargs(kwargs)
    q_inputs = fp_inputs.clone()
    n = calib.shape[0]
    n_blocks = len(q_blocks) if cfg.max_blocks is None else min(cfg.max_blocks, len(q_blocks))

    for i in range(n_blocks):
        t0 = time.time()
        q_block, fp_block = q_blocks[i].to(dev), fp_blocks[i].to(dev)
        bkw = resolve_layer_kwargs(kwargs, i, model)
        targets = torch.zeros_like(fp_inputs)
        for j in range(n):
            targets[j:j + 1] = unwrap_layer_output(fp_block(fp_inputs[j:j + 1].to(dev), **bkw)).cpu()
        inputs_dev, targets_dev = q_inputs.to(dev), targets.to(dev)

        sub = find_layers(q_block)
        importance = sub["mlp.down_proj"].o_norm.to(dev).float()

        for name in names:
            if name not in sub:
                continue
            print(f"\tBlock {i + 1}/{n_blocks} {name}")
            if cfg.nonfact_epochs > 0:
                tune_nonfact(q_block, inputs_dev, targets_dev, importance, bkw, cfg)
            nano = factorize_and_replace(q_block, name, ranks[f"{i}.{name}"], cfg, dev)
            if cfg.fact_epochs > 0:
                tune_fact(q_block, nano, inputs_dev, targets_dev, importance, bkw, cfg)
            cleanup()

        fp_blocks[i] = fp_block.cpu()
        fp_inputs = targets
        for j in range(n):
            q_inputs[j:j + 1] = unwrap_layer_output(q_block(inputs_dev[j:j + 1], **bkw)).cpu()
        rel = (q_inputs.float() - targets.float()).square().sum() / targets.float().square().sum()
        q_blocks[i] = q_block.cpu()
        del inputs_dev, targets_dev
        cleanup()
        print(f"Block {i + 1}/{n_blocks} done in {time.time() - t0:.0f}s | relative output error {rel.item():.4f}")
    return model, ranks


# ---------------------------------------------------------------------------
# Model-level KD on the scales (from compress_model_recon, teacher on the fly)
# ---------------------------------------------------------------------------
def kd_scales(model, fp_model, calib, cfg, dev):
    model.to(dev).train()
    fp_model.to(dev).eval()
    params = []
    for m in model.modules():
        if isinstance(m, NanoQuantLinear):
            m.do_train = True
            for name, p in m.named_parameters():
                if "scale" in name:
                    p.requires_grad = True
                    params.append(p)
    print(f"KD on {len(params)} scale tensors")
    opt = AdamW(params, lr=cfg.kd_lr)
    steps = cfg.kd_epochs * calib.shape[0]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for epoch in range(cfg.kd_epochs):
        total = 0.0
        for idx in torch.randperm(calib.shape[0]).tolist():
            batch = calib[idx:idx + 1].to(dev)
            with torch.no_grad():
                t_logits = fp_model(batch).logits.float()
            s_logits = model(batch).logits.float()
            loss = -(F.softmax(t_logits, -1) * F.log_softmax(s_logits, -1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"KD epoch {epoch + 1}/{cfg.kd_epochs}  loss {total / calib.shape[0]:.4f}")
    for m in model.modules():
        if isinstance(m, NanoQuantLinear):
            m.do_train = False
    for p in params:
        p.requires_grad = False
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Dense export + bit accounting
# ---------------------------------------------------------------------------
@torch.no_grad()
def to_dense(model):
    """Replace each NanoQuantLinear by an nn.Linear holding W = diag(s_post) U [diag(s_mid)] V diag(s_pre)."""
    stats = {"factor_bits": 0, "scale_bits": 0, "weights": 0}
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, NanoQuantLinear)]
    for name, m in targets:
        U, V = m.U.float(), m.V.float()                      # (out, r), (r, in), values in {-1, +1}
        assert torch.all(U.abs() == 1) and torch.all(V.abs() == 1), f"{name}: factors are not binary"
        mid = U * m.scale_mid.float() if getattr(m, "scale_mid", None) is not None else U
        W = m.scale_post.float().T * (mid @ V) * m.scale_pre.float()
        out_f, in_f = W.shape
        lin = nn.Linear(in_f, out_f, bias=m.bias is not None, device=W.device, dtype=torch.bfloat16)
        lin.weight.copy_(W.to(torch.bfloat16))
        if m.bias is not None:
            lin.bias.copy_(m.bias)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, lin)
        stats["factor_bits"] += U.numel() + V.numel()
        stats["scale_bits"] += 16 * (in_f + out_f)
        stats["weights"] += in_f * out_f
    stats["bpw"] = (stats["factor_bits"] + stats["scale_bits"]) / stats["weights"]
    print(f"{len(targets)} NanoQuantLinear -> dense nn.Linear | effective bits/weight = {stats['bpw']:.3f}")
    return model, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/MobileLLM-ParetoQ-125M-BF16")
    p.add_argument("--run-name", required=True)
    p.add_argument("--bits", type=float, default=1.0)
    p.add_argument("--calib", choices=["fineweb", "wikitext2"], default="fineweb")
    p.add_argument("--data-path", default="data/fineweb_edu_100M.npy")
    p.add_argument("--n-calib", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calib-shrinkage", type=float, default=0.4)
    p.add_argument("--nonfact-epochs", type=int, default=8)
    p.add_argument("--nonfact-lr", type=float, default=1e-4)
    p.add_argument("--nonfact-batch-size", type=int, default=4)
    p.add_argument("--fact-epochs", type=int, default=8)
    p.add_argument("--fact-binary-lr", type=float, default=1e-5)
    p.add_argument("--fact-scale-lr", type=float, default=1e-5)
    p.add_argument("--fact-batch-size", type=int, default=1)
    p.add_argument("--admm-iters", type=int, default=400)
    p.add_argument("--admm-device", default="cpu")
    p.add_argument("--kd-epochs", type=int, default=8, help="0 disables the model-level KD stage")
    p.add_argument("--kd-lr", type=float, default=1e-5)
    p.add_argument("--max-blocks", type=int, default=None, help="debug: only compress the first N blocks")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    cfg = p.parse_args()

    set_seed(cfg.seed)
    dev = torch.device(cfg.device)
    out_dir = ROOT / "runs" / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    model, tokenizer = load_model_and_tokenizer(cfg.model, dtype=torch.bfloat16, device="cpu", attn_implementation="sdpa")
    fp_model, _ = load_model_and_tokenizer(cfg.model, dtype=torch.bfloat16, device="cpu", attn_implementation="sdpa")
    model.seqlen = fp_model.seqlen = cfg.seqlen

    calib = get_calib_data(tokenizer, cfg.calib, cfg.n_calib, cfg.seqlen, cfg.seed, ROOT / cfg.data_path)
    print(f"Calibration: {cfg.calib}, {tuple(calib.shape)}")

    # 1) importance statistics (diagonal Fisher-like i_norm / o_norm per linear layer)
    raw = collect_stats(model, calib, dev, strategy="online")
    model = register_stats(model, get_shrunk_stats(raw, shrinkage=cfg.calib_shrinkage))
    model.zero_grad(set_to_none=True)
    for prm in model.parameters():
        prm.requires_grad = False
    cleanup()

    # 2) block-wise: tune -> ADMM binary low-rank factorization -> tune
    model, ranks = compress_blocks(model, fp_model, calib, cfg, dev)

    # 3) model-level KD on the scales
    if cfg.kd_epochs > 0 and cfg.max_blocks is None:
        model = kd_scales(model, fp_model, calib, cfg, dev)

    # 4) dense export, evaluated later with scripts/eval.py
    model, stats = to_dense(model)
    model.to(torch.bfloat16)
    model.config.use_cache = True
    export = out_dir / "export"
    model.save_pretrained(export)
    tokenizer.save_pretrained(export)
    info = {**vars(cfg), **stats, "ranks": ranks, "minutes": (time.time() - t_start) / 60}
    (out_dir / "nanoquant_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"Saved to {export} | total {info['minutes']:.0f} min")


if __name__ == "__main__":
    main()
