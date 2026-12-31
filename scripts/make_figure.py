"""Summary figure of the paper: bits per weight vs WikiText-2 perplexity (log) and vs zero-shot average.

Reads results/results.csv (+ runs/<run>/nanoquant_info.json for the real NanoQuant bits per weight).
Writes results/summary.png and results/summary.pdf.

Usage: uv run python scripts/make_figure.py
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CHANCE = 35.4  # zero-shot average of random guessing on our 8 tasks

# QAT models keep one 16-bit alpha per output row: 5,184 rows for 3,538,944 weights per block
ALPHA_OVERHEAD = 16 * 5184 / 3538944  # = 0.023 bit per weight

# run name -> (label, group); groups set the style
RUNS = {
    "meta_2bit": ("Meta ParetoQ 2 bits (long budget)", "meta"),
    "meta_1bit": ("Meta ParetoQ 1 bit (long budget)", "meta"),
    "paretoq_2bit": ("ParetoQ 2 bits", "paretoq"),
    "paretoq_1bit": ("ParetoQ 1 bit", "paretoq"),
    "relax_2bit": ("RelaxQAT 2 bits", "ours"),
    "relax_1bit_alphainit_alphalr20": ("Final method 1 bit", "ours"),
    "nanoquant_1bit": ("NanoQuant", "nanoquant"),
    "nanoquant_0.8bit": ("NanoQuant", "nanoquant"),
    "nanoquant_0.55bit": ("NanoQuant", "nanoquant"),
    "nanoquant_1bit_wiki": ("NanoQuant, calibrated on WikiText-2 (leak)", "leak"),
}
STYLE = {
    "meta": dict(color="0.55", marker="s"),
    "paretoq": dict(color="0.25", marker="o"),
    "ours": dict(color="tab:blue", marker="*", markersize=13),
    "nanoquant": dict(color="tab:orange", marker="D"),
    "leak": dict(color="tab:orange", marker="D", markerfacecolor="none"),
}


def load_rows():
    rows = {}
    with open(ROOT / "results" / "results.csv") as f:
        for r in csv.DictReader(f):
            rows[r["run"]] = r  # last line wins if a run was evaluated twice
    return rows


def bits_per_weight(run, row):
    info = ROOT / "runs" / run / "nanoquant_info.json"
    if info.exists():
        return json.loads(info.read_text())["bpw"]
    return float(row["bits"]) + ALPHA_OVERHEAD


def main():
    rows = load_rows()
    bf16 = rows["bf16_reference"]
    points = []
    for run, (label, group) in RUNS.items():
        if run not in rows:
            print(f"missing in results.csv: {run}")
            continue
        r = rows[run]
        points.append(dict(run=run, label=label, group=group, bpw=bits_per_weight(run, r),
                           ppl=float(r["ppl_wikitext2"]), zs=100 * float(r["avg"])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key in ((ax1, "ppl"), (ax2, "zs")):
        nq = sorted((p for p in points if p["group"] == "nanoquant"), key=lambda p: p["bpw"])
        ax.plot([p["bpw"] for p in nq], [p[key] for p in nq], color="tab:orange", lw=1, alpha=0.6)
        seen = set()
        for p in points:
            label = p["label"] if p["label"] not in seen else None
            seen.add(p["label"])
            ax.plot(p["bpw"], p[key], linestyle="none", label=label, **STYLE[p["group"]])
        ax.set_xlabel("bits per weight (quantized layers, scales included)")
        ax.grid(alpha=0.3)

    ax1.axhline(float(bf16["ppl_wikitext2"]), color="0.5", ls="--", lw=1)
    ax1.text(0.45, float(bf16["ppl_wikitext2"]) * 1.08, "BF16", color="0.4")
    ax1.set_yscale("log")
    ax1.set_ylabel("WikiText-2 perplexity (log, lower is better)")
    ax1.set_title("Perplexity vs bits")

    ax2.axhline(100 * float(bf16["avg"]), color="0.5", ls="--", lw=1)
    ax2.axhline(CHANCE, color="0.5", ls=":", lw=1)
    ax2.text(0.45, CHANCE + 0.3, "chance", color="0.4")
    ax2.text(0.45, 100 * float(bf16["avg"]) + 0.3, "BF16", color="0.4")
    ax2.set_ylabel("zero-shot average, 8 tasks (%)")
    ax2.set_title("Zero-shot vs bits")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "results" / f"summary.{ext}", dpi=200)
    print("saved results/summary.png and results/summary.pdf")
    for p in sorted(points, key=lambda p: p["bpw"]):
        print(f"{p['run']:<34} {p['bpw']:.3f} bpw  ppl {p['ppl']:8.2f}  zero-shot {p['zs']:.1f}")


if __name__ == "__main__":
    main()
