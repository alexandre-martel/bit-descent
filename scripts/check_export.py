import argparse
from bitdescent.modeling import load_model_and_tokenizer

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--device", default=None, help="device to use: cpu, mps, cuda, or cuda:N (default: mps if available, else cpu)")
args = p.parse_args()

m, _ = load_model_and_tokenizer(args.model, device=args.device)
W = m.model.layers[0].self_attn.q_proj.weight
print(args.model, "| distinct values per row:", [W[i].float().unique().numel() for i in range(3)])