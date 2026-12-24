import argparse
from bitdescent.modeling import load_model_and_tokenizer
from bitdescent.evaluate import perplexity, zero_shot, save_results

p = argparse.ArgumentParser()
p.add_argument("--model", default="facebook/MobileLLM-ParetoQ-125M-BF16")
p.add_argument("--run", required=True)                
p.add_argument("--bits", default="16")
p.add_argument("--method", default="bf16")
p.add_argument("--seq-len", type=int, default=2048)
p.add_argument("--limit", type=int, default=None)      
p.add_argument("--no-zeroshot", action="store_true")
args = p.parse_args()

model, tokenizer = load_model_and_tokenizer(args.model)

row = {"run": args.run, "model": args.model, "bits": args.bits, "method": args.method, "seq_len": args.seq_len}
row["ppl_wikitext2"] = perplexity(model, tokenizer, seq_len=args.seq_len)
\
print(f"Perplexity WikiText-2 : {row['ppl_wikitext2']:.2f}")

if not args.no_zeroshot:
    row.update(zero_shot(model, tokenizer, limit=args.limit))
    print(row)
    
save_results(row)