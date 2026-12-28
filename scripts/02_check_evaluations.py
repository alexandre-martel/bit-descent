import argparse
import torch
from bitdescent.evaluate import perplexity, zero_shot, TASKS
from bitdescent.modeling import load_model_and_tokenizer

MODEL_ID = "facebook/MobileLLM-ParetoQ-125M-BF16"

p = argparse.ArgumentParser()
p.add_argument("--device", default=None, help="device to use: cpu, mps, cuda, or cuda:N (default: mps if available, else cpu)")
args = p.parse_args()

dtype = torch.bfloat16  
model, tokenizer = load_model_and_tokenizer(MODEL_ID, dtype=dtype, device=args.device)

# CHECK PERPLEXITY with max_chunk=5

loss = perplexity(model, tokenizer, seq_len=2048, max_chunks=5)

loss2 = perplexity(model, tokenizer, seq_len=1024, max_chunks=5)

print(f"Perplexity loss (seq_len=2048) {loss:.2f}")
print(f"Perplexity loss (seq_len=1024) {loss2:.2f}")

# CHECK ZERO_SHOT with limit =50

score = zero_shot(model, tokenizer, tasks=TASKS, limit=50, batch_size=16)
print(f"Scores for zero shot (limit=50) {score}")