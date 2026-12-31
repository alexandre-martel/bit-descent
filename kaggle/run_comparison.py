"""Compare Direct quantization, ParetoQ QAT and RelaxQAT on MobileLLM-125M, on Kaggle (or any CUDA box).

Pipeline
  1. tokenize FineWeb-Edu into data/*.npy                       (scripts/prepare_data.py)
  2. reference evals: bf16 model, Meta's ParetoQ checkpoints,
     direct (post-training) quantization at each bit-width      (scripts/eval.py)
  3. QAT runs: ParetoQ and RelaxQAT at each bit-width            (scripts/train.py)
     each followed by the eval of its export
  4. summary table + plots                                       (results/)

Jobs are spread over all visible GPUs, one process per GPU (CUDA_VISIBLE_DEVICES), so on
Kaggle "GPU T4 x2" the ParetoQ and RelaxQAT runs train in parallel.
Everything is resumable: a finished training (export present) or an eval already in
results.csv is skipped, so you can re-run the notebook after a timeout.

Usage
  python kaggle/run_comparison.py --repo /kaggle/working/bit-descent --preset smoke
  python kaggle/run_comparison.py --repo ... --preset full --bits 1 2 --methods direct paretoq relax
"""
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PRESETS = {
    #         tokens prepared, QAT steps, lm-eval --limit (None = full tasks)
    "smoke": dict(num_tokens=2_000_000, max_steps=30, limit=50),
    "short": dict(num_tokens=20_000_000, max_steps=1000, limit=None),
    "full":  dict(num_tokens=100_000_000, max_steps=5500, limit=None),   # = configs/*_1bit.yaml
}
BASE_MODEL = "facebook/MobileLLM-ParetoQ-125M-BF16"
META_MODELS = {1: "facebook/MobileLLM-ParetoQ-125M-1-bit", 2: "facebook/MobileLLM-ParetoQ-125M-2-bit"}

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True, help="path of the bit-descent checkout")
p.add_argument("--work", default=None, help="where data/, runs/, results/ go (default: <repo>/../bd_work)")
p.add_argument("--preset", choices=PRESETS, default="smoke")
p.add_argument("--bits", type=int, nargs="+", default=[1, 2])
p.add_argument("--methods", nargs="+", default=["direct", "paretoq", "relax"],
               choices=["direct", "paretoq", "relax"])
p.add_argument("--no-reference", action="store_true", help="skip the bf16 and Meta ParetoQ reference evals")
p.add_argument("--max-steps", type=int, default=None, help="override the preset's QAT steps")
p.add_argument("--limit", type=int, default=None, help="override the preset's lm-eval --limit")
p.add_argument("--no-zeroshot", action="store_true", help="perplexity only (much faster)")
p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
               help="training precision; auto = bf16 on Ampere+, fp16 on T4/P100")
p.add_argument("--batch-size", type=int, default=None,
               help="per-GPU batch; default 16 on >=24 GB GPUs, else 8 with grad-accum doubled (same 16k tokens/step)")
p.add_argument("--gpus", type=int, default=None, help="number of GPUs to use (default: all)")
p.add_argument("--dry-run", action="store_true", help="print the jobs without running them")
args = p.parse_args()

repo = Path(args.repo).resolve()
work = Path(args.work).resolve() if args.work else repo.parent / "bd_work"
for d in ("data", "runs", "results", "logs", "configs"):
    (work / d).mkdir(parents=True, exist_ok=True)
preset = dict(PRESETS[args.preset])
if args.max_steps is not None:
    preset["max_steps"] = args.max_steps
if args.limit is not None:
    preset["limit"] = args.limit
results_csv = work / "results" / "results.csv"

env = dict(os.environ)
env["PYTHONPATH"] = str(repo / "src") + os.pathsep + env.get("PYTHONPATH", "")
env["PYTHONUNBUFFERED"] = "1"
env["TQDM_DISABLE"] = "1"                 # progress bars make the interleaved logs unreadable
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


# ---------------------------------------------------------------- hardware
def gpu_info():
    code = ("import torch, json; n = torch.cuda.device_count(); print(json.dumps([dict(name=torch.cuda.get_device_name(i), "
            "cap=torch.cuda.get_device_capability(i)[0], mem=torch.cuda.get_device_properties(i).total_memory / 2**30) "
            "for i in range(n)]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])

gpus = gpu_info()
if not gpus:
    raise SystemExit("No CUDA GPU visible. On Kaggle: Settings > Accelerator > GPU T4 x2.")
if args.gpus:
    gpus = gpus[:args.gpus]
for i, g in enumerate(gpus):
    print(f"GPU {i}: {g['name']}  sm_{g['cap']}x  {g['mem']:.1f} GB")

native_bf16 = all(g["cap"] >= 8 for g in gpus)
precision = args.precision if args.precision != "auto" else ("bf16" if native_bf16 else "fp16")
eval_dtype = "bf16" if native_bf16 else "fp32"   # bf16 is only emulated on T4: eval the 125M model in fp32
batch = args.batch_size or (16 if min(g["mem"] for g in gpus) >= 23 else 8)
grad_accum = max(1, 16 // batch)
print(f"preset={args.preset} {preset} | train precision={precision} | eval dtype={eval_dtype} | "
      f"batch={batch} x grad_accum={grad_accum}")


# ---------------------------------------------------------------- repo compatibility
# scripts/train.py only knows bf16. A T4 cannot train in bf16, so make sure fp16 is wired in.
train_py = repo / "scripts" / "train.py"
src = train_py.read_text()
if 'fp16=cfg.get("fp16"' not in src:
    anchor = 'bf16=cfg.get("bf16", False),'
    if anchor not in src:
        raise SystemExit(f"Cannot add fp16 support: '{anchor}' not found in {train_py}")
    train_py.write_text(src.replace(anchor, anchor + '\n    fp16=cfg.get("fp16", False),', 1))
    print("patched scripts/train.py: fp16 mixed precision supported")


# ---------------------------------------------------------------- jobs
data_path = work / "data" / f"fineweb_edu_{preset['num_tokens'] // 1_000_000}M.npy"


def done_runs():
    if not results_csv.exists():
        return set()
    with results_csv.open() as f:
        return {r["run"] for r in csv.DictReader(f)}


def eval_cmd(run, model, bits, method, extra=()):
    cmd = [sys.executable, str(repo / "scripts" / "eval.py"), "--device", "cuda", "--run", run,
           "--model", str(model), "--bits", str(bits), "--method", method, "--dtype", eval_dtype, "--seq-len", "2048", *extra]
    if args.no_zeroshot:
        cmd.append("--no-zeroshot")
    if preset["limit"] is not None:
        cmd += ["--limit", str(preset["limit"])]
    return cmd


def train_config(method):
    """Copy of the repo config with the precision this GPU supports."""
    import yaml
    name = "paretoq_1bit.yaml" if method == "paretoq" else "relax_1bit.yaml"
    cfg = yaml.safe_load((repo / "configs" / name).read_text())
    cfg["bf16"] = precision == "bf16"
    cfg["fp16"] = precision == "fp16"
    out = work / "configs" / f"kaggle_{method}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


suffix = "" if args.preset == "full" else f"_{args.preset}"          # training runs of a preset
# eval rows are tagged with their eval setting, so a smoke eval (--limit 50) never stands in for a full one
etag = (f"_limit{preset['limit']}" if preset["limit"] is not None else "") + ("_ppl" if args.no_zeroshot else "")
already = done_runs()
pipelines = []   # each pipeline = (name, [cmd, ...]) run sequentially on one GPU

for b in args.bits:
    for method in ("paretoq", "relax"):
        if method not in args.methods:
            continue
        run = f"{method}_{b}bit{suffix}"
        export = work / "runs" / run / "export"
        cmds = []
        if not (export / "config.json").exists():
            cmds.append([sys.executable, str(train_py), "--config", str(train_config(method)), "--device", "cuda",
                         "--run-name", run, "--bits", str(b), "--max-steps", str(preset["max_steps"]),
                         "--data-path", str(data_path), "--batch-size", str(batch), "--grad-accum", str(grad_accum)])
        if run + etag not in already:
            cmds.append(eval_cmd(run + etag, f"runs/{run}/export", b, method))
        if cmds:
            pipelines.append((run, cmds))

if not args.no_reference and "bf16_reference" + etag not in already:
    pipelines.append(("bf16_reference", [eval_cmd("bf16_reference" + etag, BASE_MODEL, 16, "bf16")]))
for b in args.bits:
    if "direct" in args.methods and f"direct_{b}bit{etag}" not in already:
        pipelines.append((f"direct_{b}bit", [eval_cmd(f"direct_{b}bit{etag}", BASE_MODEL, b, "direct", ["--direct-bits", str(b)])]))
    if not args.no_reference and b in META_MODELS and f"meta_{b}bit{etag}" not in already:
        pipelines.append((f"meta_{b}bit", [eval_cmd(f"meta_{b}bit{etag}", META_MODELS[b], b, "meta")]))

needs_data = any("train.py" in c[1] for _, cmds in pipelines for c in cmds)
print(f"\n{len(pipelines)} pipeline(s) to run" + (" (+ data preparation)" if needs_data and not data_path.exists() else ""))
for name, cmds in pipelines:
    print(f"  {name}: " + " -> ".join("train" if "train.py" in c[1] else "eval" for c in cmds))
if args.dry_run:
    raise SystemExit


# ---------------------------------------------------------------- execution
def run_cmd(cmd, tag, gpu=None):
    e = dict(env)
    if gpu is not None:
        e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log = work / "logs" / f"{tag}.log"
    t0 = time.time()
    with log.open("a") as f, subprocess.Popen(cmd, cwd=work, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, bufsize=1) as proc:
        f.write(f"\n$ {' '.join(cmd)}\n")
        for line in proc.stdout:
            f.write(line)
            line = line.rstrip()
            if line:
                print(f"[{tag}{'' if gpu is None else f' gpu{gpu}'}] {line}", flush=True)
        proc.wait()
    print(f"[{tag}] finished in {(time.time() - t0) / 60:.1f} min, exit code {proc.returncode}", flush=True)
    return proc.returncode


if needs_data and not data_path.exists():
    print(f"\nTokenizing {preset['num_tokens']:,} FineWeb-Edu tokens -> {data_path}")
    if run_cmd([sys.executable, str(repo / "scripts" / "prepare_data.py"), "--num-tokens", str(preset["num_tokens"]),
                "--out", str(data_path)], "prepare_data") != 0:
        raise SystemExit("data preparation failed, see logs/prepare_data.log")

# Write the CSV header once, before parallel processes start appending to it.
if not results_csv.exists():
    subprocess.run([sys.executable, "-c", "import csv, sys; from bitdescent.evaluate import COLUMNS; "
                    "csv.writer(open(sys.argv[1], 'w', newline='')).writerow(COLUMNS)", str(results_csv)],
                   env=env, check=True)

jobs = queue.Queue()
for pl in pipelines:
    jobs.put(pl)
failures = []


def worker(gpu):
    while True:
        try:
            name, cmds = jobs.get_nowait()
        except queue.Empty:
            return
        for cmd in cmds:
            if run_cmd(cmd, name, gpu) != 0:
                failures.append(name)
                break


t0 = time.time()
threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(gpus))]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(f"\nAll jobs done in {(time.time() - t0) / 3600:.2f} h")
if failures:
    print("FAILED:", ", ".join(failures), "-> see", work / "logs")


# ---------------------------------------------------------------- summary
def summary():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(results_csv).drop_duplicates("run", keep="last")
    order = {"bf16": 0, "meta": 1, "direct": 2, "paretoq": 3, "relax": 4}
    df = df.assign(_o=df["method"].map(order)).sort_values(["bits", "_o"]).drop(columns="_o")
    cols = ["run", "method", "bits", "ppl_wikitext2"] + ([c for c in ["avg", "arc_easy", "arc_challenge", "boolq", "piqa",
            "social_iqa", "hellaswag", "openbookqa", "winogrande"] if c in df and df[c].notna().any()])
    table = df[cols]
    print("\n" + table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    table.to_csv(work / "results" / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 2 if "avg" in cols else 1, figsize=(13, 4.5), squeeze=False)
    ax = axes[0][0]
    ax.barh(table["run"], table["ppl_wikitext2"], color="#4C72B0")
    ax.set_xscale("log"); ax.set_xlabel("WikiText-2 perplexity (log, lower is better)"); ax.invert_yaxis()
    if "avg" in cols:
        ax = axes[0][1]
        ax.barh(table["run"], table["avg"], color="#55A868")
        ax.set_xlabel("zero-shot average accuracy (higher is better)"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(work / "results" / "comparison.png", dpi=120)

    logs = sorted((work / "runs").glob("*/log_history.json"))
    if logs:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for lh in logs:
            h = [r for r in json.load(lh.open()) if "loss" in r]
            ax.plot([r["step"] for r in h], [r["loss"] for r in h], label=lh.parent.name)
        ax.set_xlabel("step"); ax.set_ylabel("train loss"); ax.set_yscale("log"); ax.legend()
        fig.tight_layout(); fig.savefig(work / "results" / "losses.png", dpi=120)
    print(f"\nSaved: {work / 'results'} (results.csv, summary.csv, comparison.png, losses.png)")


summary()
sys.exit(1 if failures else 0)
