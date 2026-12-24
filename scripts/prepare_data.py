import argparse
from bitdescent.modeling import load_model_and_tokenizer
from bitdescent.data import prepare_tokens
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--num-tokens", type=int, required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

tok = AutoTokenizer.from_pretrained("facebook/MobileLLM-ParetoQ-125M-BF16", use_fast=False)
tok.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"})
prepare_tokens(tok, args.out, args.num_tokens)