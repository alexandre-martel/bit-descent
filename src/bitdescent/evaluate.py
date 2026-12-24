import math
import torch
from datasets import load_dataset

@torch.no_grad()
def perplexity(model, tokenizer, seq_len=2048, max_chunks=None):
    device = next(model.parameters()).device
    texts = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    ids = tokenizer("\n\n".join(texts), return_tensors="pt", add_special_tokens=False).imput_ids[0]

    n_chunks = ids.numel() // seq_len       
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)

    #print(n_chunks)

    losses = []
    for i in range(n_chunks):
        chunk = ids[i * seq_len:(i + 1) * seq_len].unsqueeze(0).to(device)
        out = model(chunk, labels=chunk)      
        #print(out)  
        losses.append(out.loss.float().item())
        
    return math.exp(sum(losses) / len(losses))