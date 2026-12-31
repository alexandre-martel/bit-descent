"""Method figures of the paper (the summary figure is made by scripts/make_figure.py).

- results/method.pdf/.png     : bit schedule 4 -> 1 and RelaxSEQ at 4, 2 and 1 bit (code of src/bitdescent/quantizers.py)
- results/alpha_init.pdf/.png : why alpha = max|W| is too large at 1 bit (simulated row of 576 weights)

Usage: uv run python scripts/make_paper_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bitdescent.quantizers import bit_schedule, quantize_seq  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "tab:blue", "tab:orange", "0.6"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"saved results/{name}.pdf and results/{name}.png")


def method_figure(steps=5500, descent_frac=0.15):
    t = np.arange(steps + 1)
    b = [bit_schedule(s, 4.0, 1.0, int(descent_frac * steps)) for s in t]

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), gridspec_kw=dict(width_ratios=[1.6, 1, 1, 1]))
    ax = axes[0]
    ax.plot(t, b, color=BLUE, lw=1.6)
    ax.axvline(descent_frac * steps, color=GREY, ls=":", lw=1)
    ax.text(descent_frac * steps + 250, 2.2, f"end of descent\n({descent_frac:.0%} of steps)", color="0.35", fontsize=7)
    ax.set_xlabel("training step")
    ax.set_ylabel("bits $b_t$")
    ax.set_ylim(0.7, 4.3)
    ax.set_title("(a) bit schedule")

    amax = 1.15
    w = torch.linspace(-amax, amax, 2001)
    for ax, bits, letter in zip(axes[1:], (4, 2, 1), "bcd"):
        wq = quantize_seq(w.unsqueeze(0), bits).squeeze(0)  # alpha = max|W| of the row
        ax.plot(w, w, color=GREY, lw=0.8, ls="--")
        ax.plot(w, wq, color=BLUE, lw=1.4)
        levels = torch.unique(wq)
        ax.set_yticks(levels.tolist() if len(levels) <= 4 else [])
        ax.yaxis.set_major_formatter(lambda y, _: f"{y / amax:+.2f}α")
        ax.set_xticks([-amax, 0, amax], ["−α", "0", "α"])
        ax.set_title(f"({letter}) RelaxSEQ, $b = {bits}$")
        ax.set_xlabel("latent weight $W$")
        ax.tick_params(labelsize=7)
    axes[1].set_ylabel("$w_q$")
    fig.tight_layout(w_pad=0.6)
    save(fig, "method")


def alpha_figure():
    rng = np.random.default_rng(0)
    w = np.abs(rng.normal(0, 1, 576))   # one row of 576 weights, like the MobileLLM projections
    mean, wmax = w.mean(), w.max()

    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.hist(w, bins=40, color="0.8", edgecolor="white")
    top = ax.get_ylim()[1]
    for x, c, ls, txt, y in ((mean, BLUE, "-", "1-bit optimum:\nmean|W|", 0.95),
                             (wmax / 2, ORANGE, "--", "RelaxQAT at $b=1$:\nα/2 = max|W|/2", 0.62),
                             (wmax, GREY, ":", "max|W|", 0.95)):
        ax.axvline(x, color=c, ls=ls, lw=1.5)
        left = x == wmax                    # put the max|W| label on the left of its line
        ax.text(x - 0.07 if left else x + 0.07, top * y, txt, color=c, fontsize=7, va="top",
                ha="right" if left else "left")
    ax.annotate("", xy=(wmax / 2, 8), xytext=(mean, 8), arrowprops=dict(arrowstyle="<->", color="0.3"))
    ax.text((mean + wmax / 2) / 2, 10, f"× {wmax / 2 / mean:.1f}", ha="center", fontsize=8)
    ax.set_xlabel("|W| over one row (simulated, arbitrary units)")
    ax.set_ylabel("number of weights")
    fig.tight_layout()
    save(fig, "alpha_init")


if __name__ == "__main__":
    method_figure()
    alpha_figure()
