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


# TESTS

prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
print("\n" + tokenizer.decode(out[0], skip_special_tokens=True))


print(f"\n{'name':50s} {'shape (in x out)':>24s}")
total_linear = 0
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        print(f"{name:50s} {str(tuple(module.weight.shape)):>24s}")
        if "lm_head" not in name:
            total_linear += module.weight.numel()

emb = model.get_input_embeddings().weight
print(f"\nQuantizable weights (nn.Linear without lm_head) : {total_linear / 1e6:.1f} M")
print(f"Embedding : {tuple(emb.shape)} = {emb.numel() / 1e6:.1f} M")
print(f"lm_head weights = embedding weights ? : {model.get_output_embeddings().weight is emb}")