import csv
import math
import torch
import datetime
from pathlib import Path
from datasets import load_dataset

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

TASKS = ["arc_easy", "arc_challenge", "boolq", "piqa", "social_iqa","hellaswag", "openbookqa", "winogrande"]
COLUMNS = ["date", "run", "model", "dtype", "add_bos", "bits", "method", "seq_len", "ppl_wikitext2", *TASKS, "avg", *[f"{t}_acc" for t in TASKS], *[f"{t}_acc_norm" for t in TASKS]]

def zero_shot(model, tokenizer, tasks=TASKS, limit=None, batch_size=16, metric="acc_norm"):
    device = str(next(model.parameters()).device)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, device=device)
    res = simple_evaluate(model=lm, tasks=tasks, limit=limit)

    scores = {}
    main = []                                         
    for t in tasks:
        r = res["results"][t]
        acc = r.get("acc,none")
        acc_norm = r.get("acc_norm,none")             
        scores[f"{t}_acc"] = acc
        scores[f"{t}_acc_norm"] = acc_norm
        chosen = acc_norm if (metric == "acc_norm" and acc_norm is not None) else acc
        scores[t] = chosen
        main.append(chosen)

    scores["avg"] = sum(main) / len(main)             
    return scores

@torch.no_grad()
def perplexity(model, tokenizer, seq_len=2048, max_chunks=None, add_bos=False):

    device = next(model.parameters()).device
    texts = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    ids = tokenizer("\n\n".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]

    stride = seq_len - 1 if add_bos else seq_len
    n_chunks = ids.numel() // stride
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)

    bos = torch.tensor([tokenizer.bos_token_id])
    losses = []
    for i in range(n_chunks):

        body = ids[i * stride:(i + 1) * stride]

        chunk = torch.cat([bos, body]) if add_bos else body
        chunk = chunk.unsqueeze(0).to(device)          
        out = model(chunk, labels=chunk)
        losses.append(out.loss.float().item())

    return math.exp(sum(losses) / len(losses))

def save_results(row, path="results/results.csv"):

    row = {"date": datetime.datetime.now().isoformat(timespec="seconds"), **row}
    
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


