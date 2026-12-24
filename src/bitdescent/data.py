import numpy as np
import torch
from datasets import load_dataset

def prepare_tokens(tokenizer, out_path, num_tokens, dataset="HuggingFaceFW/fineweb-edu", name="sample-10BT", batch_docs=256):
    """prepare and saves first tokens of a dataset"""
    
    ds = load_dataset(dataset, name=name, split="train", streaming=True) 
    
    
    buf = np.empty(num_tokens, dtype=np.uint16)
    n = 0 
    batch = []

    for doc in ds:
        #print(doc)
        #print(doc["text"])
        batch.append(doc["text"])

        if len(batch) < batch_docs:
            continue

        for ids in tokenizer(batch, add_special_tokens=False)["input_ids"]:
            ids = ids + [tokenizer.eos_token_id]       
            take = min(len(ids), num_tokens - n)
            buf[n:n + take] = ids[:take]
            #print(buf)

            n += take

            if n >= num_tokens:
                np.save(out_path, buf)
                print(f"{n:,} tokens saved at {out_path}")
                return
        
        batch = []
        print(f"\r{n / 1e6:.1f} M tokens", end="")

class PackedDataset(torch.utils.data.Dataset):

    def __init__(self, path, seq_len):
        self.tokens = np.load(path, mmap_mode="r")     
        self.seq_len = seq_len

    def __len__(self):
        return len(self.tokens) // self.seq_len

    def __getitem__(self, i):
        x = torch.from_numpy(self.tokens[i * self.seq_len:(i + 1) * self.seq_len].astype(np.int64))
        return {"input_ids": x, "labels": x}