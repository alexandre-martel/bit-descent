import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "facebook/MobileLLM-ParetoQ-125M-BF16"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})

ids = tokenizer("The capital of France is")["input_ids"]
print("ids    :", ids)
print("tokens :", tokenizer.convert_ids_to_tokens(ids))
print("vocab  :", len(tokenizer))

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16  

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=dtype).to(device)
model.eval()

print(model.config)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nParams : {n_params / 1e6:.1f} M,  device : {device},  dtype : {dtype}")