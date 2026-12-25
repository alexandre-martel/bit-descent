import json
import sys

import matplotlib.pyplot as plt

# The goal of this script is to overlay the training loss curves of several runs
window = 10

# !! ploting system AI generated !!
for run in sys.argv[1:]:
    hist = [h for h in json.load(open(f"runs/{run}/log_history.json")) if "loss" in h]
    steps = [h["step"] for h in hist]
    loss = [float(h["loss"]) for h in hist]
    smooth = [sum(loss[max(0, i - window + 1):i + 1]) / len(loss[max(0, i - window + 1):i + 1])
              for i in range(len(loss))]
    plt.plot(steps, smooth, label=run)

plt.xlabel("step")
plt.ylabel("training loss (moving average)")
plt.ylim(top=10)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("results/losses.png", dpi=150, bbox_inches="tight")
print("saved results/losses.png")