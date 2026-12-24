import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bitdescent.evaluate import perplexity, zero_shot, TASKS


MODEL_ID = "facebook/MobileLLM-ParetoQ-125M-BF16"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16  

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=dtype).to(device)
model.eval()

# CHECK PERPLEXITY with max_chunk=5

loss = perplexity(model, tokenizer, seq_len=2048, max_chunks=5)

loss2 = perplexity(model, tokenizer, seq_len=1024, max_chunks=5)

print(f"Perplexity loss (seq_len=2048) {loss:.2f}")
print(f"Perplexity loss (seq_len=1024) {loss2:.2f}")

# CHECK ZERO_SHOT with limit =50

score = zero_shot(model, tokenizer, tasks=TASKS, limit=50, batch_size=16)
print(f"Scores for zero shot (limit=50) {score}")