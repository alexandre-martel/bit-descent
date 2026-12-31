import argparse
import json
import time

import torch
import yaml
from transformers import Trainer, TrainerCallback, TrainingArguments

from bitdescent.callbacks import BitScheduleCallback
from bitdescent.data import PackedDataset
from bitdescent.modeling import export_quantized, get_device, load_model_and_tokenizer, quantize_model
from bitdescent.quantizers import QuantLinear

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--device", default=None, help="device to use: cpu, mps, cuda, or cuda:N (default: mps if available, else cpu)")
p.add_argument("--max-steps", type=int, default=None)
# Optional overrides of the config (used for the speed tests and the LR sweep)
p.add_argument("--run-name", default=None)
p.add_argument("--seq-len", type=int, default=None)
p.add_argument("--batch-size", type=int, default=None)
p.add_argument("--grad-accum", type=int, default=None)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--bf16", action="store_true", help="bf16 mixed precision (weights stay fp32)")
p.add_argument("--fp16", action="store_true", help="fp16 mixed precision, for GPUs without bf16 (T4, P100)")
p.add_argument("--attn", default=None, help="attention implementation, e.g. sdpa or eager")
p.add_argument("--no-save", action="store_true", help="do not save/export at the end (speed tests)")
# Overrides used by the main experiments and the ablations
p.add_argument("--bits", type=float, default=None, help="target bit-width (end of the descent in relax mode)")
p.add_argument("--relax", action="store_true", help="progressive bit-width descent (RelaxSEQ)")
p.add_argument("--b-start", type=float, default=None, help="start bit-width of the descent")
p.add_argument("--descent-frac", type=float, default=None, help="fraction of the steps used for the descent")
p.add_argument("--seed", type=int, default=None)
p.add_argument("--data-path", default=None)
p.add_argument("--alpha-reset", action="store_true", help="relax: reset alpha to the 1-bit optimum at the end of the descent")
p.add_argument("--alpha-lr-mult", type=float, default=None,
               help="learning rate of alpha = lr * this factor (default 1: same as the weights)")
p.add_argument("--alpha-init-1bit", action="store_true",
               help="relax: initialise alpha at the 1-bit optimum (2*mean|W|) from the start, instead of max|W|")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))

if args.alpha_reset:
    cfg["alpha_reset"] = True
if args.alpha_init_1bit:
    cfg["alpha_init_1bit"] = True
if args.alpha_lr_mult is not None:
    cfg["alpha_lr_mult"] = args.alpha_lr_mult

for key, val in [("max_steps", args.max_steps), ("run_name", args.run_name), ("seq_len", args.seq_len),
                 ("batch_size", args.batch_size), ("grad_accum", args.grad_accum), ("lr", args.lr),
                 ("attn", args.attn), ("bits", args.bits), ("b_start", args.b_start),
                 ("descent_frac", args.descent_frac), ("seed", args.seed), ("data_path", args.data_path)]:
    if val is not None:
        cfg[key] = val
if args.bf16:
    cfg["bf16"] = True
if args.fp16:
    cfg["fp16"], cfg["bf16"] = True, False
if args.relax:
    cfg["relax"] = True
if float(cfg["bits"]).is_integer():
    cfg["bits"] = int(cfg["bits"])      # 1.0 -> 1, so that the ParetoQ 1-bit path (binarize_ste) is used
print("Config :", cfg)
out = f"runs/{cfg['run_name']}"
tokens_per_step = cfg["batch_size"] * cfg["grad_accum"] * cfg["seq_len"]
device = get_device(args.device)
if device.type == "cuda":
    torch.cuda.set_device(device)


# !! AI Generated code !! ------
class SpeedCallback(TrainerCallback):
    def __init__(self, device):
        self.device = device

    def on_train_begin(self, *a, **k):
        self.t, self.step = time.time(), 0
    def on_log(self, targs, state, control, logs=None, **k):
        if not logs or "loss" not in logs:      # final summary log: nothing to print
            return
        dt = time.time() - self.t
        speed = (state.global_step - self.step) * tokens_per_step / max(dt, 1e-9)
        if self.device.type == "cuda":
            mem = torch.cuda.memory_allocated(self.device) / 1e9
        elif self.device.type == "mps":
            mem = torch.mps.driver_allocated_memory() / 1e9
        else:
            mem = 0
        print(f"step {state.global_step} | loss {logs.get('loss', float('nan')):.3f} | "
              f"{speed:,.0f} tokens/s | GPU Memory {mem:.1f} GB")
        self.t, self.step = time.time(), state.global_step
#---------------------------------


# MODEL + TOKENIZER
model, tok = load_model_and_tokenizer(
    cfg["model"], dtype=torch.float32, device=device, attn_implementation=cfg.get("attn")
)
print("attention cfg :", model.config._attn_implementation)

callbacks = [SpeedCallback(device)]

if cfg.get("relax", False):

    descent_steps = int(cfg["descent_frac"] * cfg["max_steps"])
    quantize_model(model, cfg["b_start"], relax=True)
    if cfg.get("alpha_init_1bit", False):
        # alpha such that the final 1-bit weights (±alpha/2) start at the optimum ±mean|W| per row
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, QuantLinear):
                    m.alpha.copy_(2 * m.weight.float().abs().mean(dim=-1, keepdim=True))
        print("alpha initialised at the 1-bit optimum (2 * mean|W|)")
    callbacks.append(BitScheduleCallback(model, cfg["b_start"], cfg["bits"], descent_steps, alpha_reset=cfg.get("alpha_reset", False)))
    print(f"Relax: {cfg['b_start']} -> {cfg['bits']} bits over {descent_steps} steps, then hold")

else:
    quantize_model(model, cfg["bits"])



model.config.use_cache = False

dataset = PackedDataset(cfg["data_path"], cfg["seq_len"])
print(f"{len(dataset):,} blocks of {cfg['seq_len']} tokens, with around {tokens_per_step:,} tokens by step")


targs = TrainingArguments(
    output_dir=out,
    max_steps=cfg["max_steps"],
    per_device_train_batch_size=cfg["batch_size"],
    gradient_accumulation_steps=cfg["grad_accum"],
    learning_rate=cfg["lr"],
    lr_scheduler_type="cosine",         
    warmup_steps=0,
    weight_decay=0.0,
    logging_steps=cfg["logging_steps"],
    save_strategy="no",                  
    report_to="none",
    dataloader_pin_memory=False,        
    seed=cfg.get("seed", 0),
    bf16=cfg.get("bf16", False),         # mixed precision: compute in bf16, weights stay fp32
    fp16=cfg.get("fp16", False),         # fp16 mixed precision + loss scaling, for T4/P100
    use_cpu=device.type == "cpu",
)
# Optimizer: by default the Trainer builds its own AdamW. With alpha_lr_mult != 1,
# we build AdamW ourselves with a separate learning rate for the alpha parameters.
optimizers = (None, None)
alpha_lr_mult = cfg.get("alpha_lr_mult", 1.0)
if alpha_lr_mult != 1.0:
    alpha_params = [p for n, p in model.named_parameters() if n.endswith(".alpha")]
    other_params = [p for n, p in model.named_parameters() if not n.endswith(".alpha")]
    opt = torch.optim.AdamW([{"params": other_params, "lr": cfg["lr"]},
                             {"params": alpha_params, "lr": cfg["lr"] * alpha_lr_mult}],
                            lr=cfg["lr"], weight_decay=0.0)
    optimizers = (opt, None)            # None: the Trainer still builds the cosine schedule (both groups)
    print(f"alpha learning rate = {cfg['lr'] * alpha_lr_mult:.1e} ({alpha_lr_mult}x), "
          f"{len(alpha_params)} alpha tensors")

trainer = Trainer(model=model, args=targs, train_dataset=dataset, callbacks=callbacks, optimizers=optimizers)
trainer.train()

# SAVING
if args.no_save:
    raise SystemExit("--no-save : nothing saved")
json.dump(trainer.state.log_history, open(f"{out}/log_history.json", "w"), indent=1)  
torch.save(model.state_dict(), f"{out}/latent_state.pt")       
export_quantized(model)

model.to(torch.bfloat16).save_pretrained(f"{out}/export")      
tok.save_pretrained(f"{out}/export")
print(f"Model save at {out}/export")