import argparse
import json
import time

import torch
import yaml
from transformers import Trainer, TrainerCallback, TrainingArguments

from bitdescent.data import PackedDataset
from bitdescent.modeling import export_quantized, load_model_and_tokenizer, quantize_model

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--max-steps", type=int, default=None)  
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))

if args.max_steps:
    cfg["max_steps"] = args.max_steps
out = f"runs/{cfg['run_name']}"
tokens_per_step = cfg["batch_size"] * cfg["grad_accum"] * cfg["seq_len"]

# MODEL + TOKENIZER
model, tok = load_model_and_tokenizer(cfg["model"], dtype=torch.float32)
quantize_model(model, cfg["bits"])
model.config.use_cache = False

dataset = PackedDataset(cfg["data_path"], cfg["seq_len"])
print(f"{len(dataset):,} blocks of {cfg['seq_len']} tokens, with around {tokens_per_step:,} tokens by step")

# !! AI Generated code !! ------
class SpeedCallback(TrainerCallback):
    
    def on_train_begin(self, *a, **k):
        self.t, self.step = time.time(), 0
    def on_log(self, targs, state, control, logs=None, **k):
        dt = time.time() - self.t
        speed = (state.global_step - self.step) * tokens_per_step / max(dt, 1e-9)
        mem = torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else 0
        print(f"step {state.global_step} | loss {logs.get('loss', float('nan')):.3f} | "
              f"{speed:,.0f} tokens/s | GPU Memory {mem:.1f} Go")
        self.t, self.step = time.time(), state.global_step
#---------------------------------

targs = TrainingArguments(
    output_dir=out,
    max_steps=cfg["max_steps"],
    per_device_train_batch_size=cfg["batch_size"],
    gradient_accumulation_steps=cfg["grad_accum"],
    learning_rate=cfg["lr"],
    lr_scheduler_type="cosine",         
    warmup_steps=0,
    weight_decay=0.0,
    logging_steps=cfg["logging_steps"],
    save_strategy="no",                  
    report_to="none",
    dataloader_pin_memory=False,        
    seed=cfg.get("seed", 0),
)
trainer = Trainer(model=model, args=targs, train_dataset=dataset, callbacks=[SpeedCallback()])
trainer.train()

# SAVING
json.dump(trainer.state.log_history, open(f"{out}/log_history.json", "w"), indent=1)  
torch.save(model.state_dict(), f"{out}/latent_state.pt")       
export_quantized(model)

model.to(torch.bfloat16).save_pretrained(f"{out}/export")      
tok.save_pretrained(f"{out}/export")
print(f"Model save at {out}/export")