import argparse
import torch
from bitdescent.modeling import load_model_and_tokenizer

MODEL_ID = "facebook/MobileLLM-ParetoQ-125M-BF16"

p = argparse.ArgumentParser()
p.add_argument("--device", default=None, help="device to use: cpu, mps, cuda, or cuda:N (default: mps if available, else cpu)")
args = p.parse_args()

dtype = torch.bfloat16
model, tokenizer = load_model_and_tokenizer(MODEL_ID, dtype=dtype, device=args.device)
ids = tokenizer("The capital of France is")["input_ids"]
print("ids    :", ids)
print("tokens :", tokenizer.convert_ids_to_tokens(ids))
print("vocab  :", len(tokenizer))

device = next(model.parameters()).device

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