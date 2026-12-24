import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def load_model_and_tokenizer(model_id, dtype=torch.bfloat16, device=None):
    device = device or get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})
    
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=dtype).to(device)
    model.eval()

    return model, tokenizer
