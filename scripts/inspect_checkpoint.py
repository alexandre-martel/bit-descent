import json
import sys

import torch
from huggingface_hub import hf_hub_download, list_repo_files


# The goal of the file is to inspect Meta's checkpoints
# But we do not have many info about them (bf16 ? compressed ? latent weights ? ....)
# So we should check ourselves inside :


REPO = sys.argv[1] if len(sys.argv) > 1 else "facebook/MobileLLM-ParetoQ-125M-1-bit"

files = list_repo_files(REPO)
print("Files :", files, "\n")

cfg = json.load(open(hf_hub_download(REPO, "config.json")))
print("Config :", json.dumps(cfg, indent=2), "\n")

if "model.safetensors" in files:
    from safetensors.torch import load_file
    sd = load_file(hf_hub_download(REPO, "model.safetensors"))
else:
    sd = torch.load(hf_hub_download(REPO, "pytorch_model.bin"), map_location="cpu", weights_only=True)

print(f"{len(sd)} tenseurs")
clip_keys = [k for k in sd if "clip" in k]
print(f"Keys containing 'clip' : {len(clip_keys)} examples : {clip_keys[:3]}\n")


key = next(k for k in sd if "layers.0.self_attn.q_proj.weight" in k and "clip" not in k)
W = sd[key]
print(f"{key} : {W.dtype}, forme {tuple(W.shape)}")
for i in range(3):
    u = W[i].float().unique()
    print(f"  line {i} : {u.numel()} different values, example : {u[:6].tolist()}")

#uv run python scripts/inspect_checkpoint.py facebook/MobileLLM-ParetoQ-125M-1-bit
#uv run python scripts/inspect_checkpoint.py facebook/MobileLLM-ParetoQ-125M-2-bit

# and then :

#uv run python scripts/eval.py --run meta_1bit --method meta --bits 1 --model facebook/MobileLLM-ParetoQ-125M-1-bit --seq-len 2048
#uv run python scripts/eval.py --run meta_2bit --method meta --bits 2 --model facebook/MobileLLM-ParetoQ-125M-2-bit --seq-len 2048

# to test their model trained wioth full ParetoQ