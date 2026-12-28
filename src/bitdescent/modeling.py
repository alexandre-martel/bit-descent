import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from bitdescent.quantizers import quantize_paretoq, QuantLinear


def get_device(device=None):
    if device is None:
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    requested = torch.device(device)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA-enabled PyTorch device is available.")
        if requested.index is not None and requested.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {requested.index} is not available.")
    elif requested.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but it is not available on this system.")
    elif requested.type != "cpu":
        raise ValueError(f"Unsupported device '{requested}'. Choose cpu, mps, or cuda.")

    return requested

def load_model_and_tokenizer(model_id, dtype=torch.bfloat16, device=None, attn_implementation=None):
    device = get_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})
    
    extra = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, dtype=dtype, **extra).to(device)
    model.eval()


    return model, tokenizer

@torch.no_grad()
def quantize_model_direct(model, bits):
    """Replace in place all nn.Linear weights by their quantized version"""
    n = 0
    for name, module in model.named_modules():
        
        if not isinstance(module, torch.nn.Linear) or isinstance(module, QuantLinear) or "lm_head" in name:
            continue

        W = module.weight.data.float()
        Wq = quantize_paretoq(W, bits)
        module.weight.data.copy_(Wq.to(module.weight.dtype)) 
        n += 1

    print(f"{n} quantized layers at {bits} bit(s)")

    return model

def quantize_model(model, bits, relax=False):
    """Replace every Linear (except lm_head) with a QuantLinear"""
    
    targets = [(name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not isinstance(m, QuantLinear) and "lm_head" not in name]

    for name, lin in targets:
  
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)

        q = QuantLinear(lin.in_features, lin.out_features, bits, bias=lin.bias is not None, device=lin.weight.device, dtype=lin.weight.dtype, relax=relax)
        
        with torch.no_grad():
            q.weight.copy_(lin.weight)
            if lin.bias is not None:
                q.bias.copy_(lin.bias)

        q.init_alpha()

        setattr(parent, child_name, q)
    print(f"{len(targets)} layers replaced by QuantLinear ({bits} bits)")
    return model


@torch.no_grad()
def export_quantized(model):
    """Repace by the quantized weights and save"""

    targets = [(name, m) for name, m in model.named_modules() if isinstance(m, QuantLinear)]

    for name, qin in targets:
      
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)

        l = nn.Linear(qin.in_features, qin.out_features, bias=qin.bias is not None, device=qin.weight.device, dtype=qin.weight.dtype)
        
        with torch.no_grad():
            l.weight.copy_(qin.quantized_weight())   # the QUANTIZED weights, not the latent ones
            if qin.bias is not None:
                l.bias.copy_(qin.bias)

        setattr(parent, child_name, l)
    print(f"{len(targets)} layers replaced by quantized nn.Linears")
    return model
    