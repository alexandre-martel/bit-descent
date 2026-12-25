import sys
import torch

# The goal of this script is to compare the size of the 1-bit weights with the optimal one (mean abs(W) per row).
# if ratio = 1 it's optimal (least squares) else ratio > 1, alpha too large
# mode = "paretoq" (alpha) or "relax" (alpha/2)
path, mode = sys.argv[1], sys.argv[2]          
sd = torch.load(path, map_location="cpu")

ratios = []
for key in sd:
    if key.endswith(".alpha"):
        W = sd[key[:-len("alpha")] + "weight"].float()
        alpha = sd[key].float()
        magnitude = alpha / 2 if mode == "relax" else alpha
        ratios.append((magnitude / W.abs().mean(dim=-1, keepdim=True)).flatten())

r = torch.cat(ratios)
print(f"{len(r)} rows | effective magnitude / mean(abs(W)) : "
      f"median {r.median():.2f} | 10% {r.quantile(0.1):.2f} | 90% {r.quantile(0.9):.2f}")
