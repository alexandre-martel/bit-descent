import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from bitdescent.quantizers import quantize_1bit, quantize_seq

def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def load_model_and_tokenizer(model_id, dtype=torch.bfloat16, device=None):
    device = device or get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})
    
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device)
    model.eval()


    return model, tokenizer

@torch.no_grad()
def quantize_model_direct(model, bits):
    """Replace in place all nn.Linear weights by their quantized version"""
    n = 0
    for name, module in model.named_modules():
        
        if not isinstance(module, torch.nn.Linear) or "lm_head" in name:
            continue

        W = module.weight.data.float()                 
        Wq = quantize_1bit(W) if bits == 1 else quantize_seq(W, bits=bits)
        module.weight.data.copy_(Wq.to(module.weight.dtype)) 
        n += 1

    print(f"{n} quantized layers at {bits} bit(s)")

    return model

