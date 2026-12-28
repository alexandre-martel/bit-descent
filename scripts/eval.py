import argparse
import torch
from bitdescent.modeling import load_model_and_tokenizer
from bitdescent.evaluate import perplexity, zero_shot, save_results

p = argparse.ArgumentParser()
p.add_argument("--model", default="facebook/MobileLLM-ParetoQ-125M-BF16")
p.add_argument("--device", default=None, help="device to use: cpu, mps, cuda, or cuda:N (default: mps if available, else cpu)")
p.add_argument("--run", required=True)                
p.add_argument("--bits", default="16")
p.add_argument("--method", default="bf16")
p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
p.add_argument("--seq-len", type=int, default=2048)
p.add_argument("--add-bos", action="store_true")
p.add_argument("--limit", type=int, default=None)      
p.add_argument("--no-zeroshot", action="store_true")
p.add_argument("--direct-bits", type=int, default=None)
p.add_argument("--qat-bits", type=int, default=None) 
args = p.parse_args()

dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
model, tokenizer = load_model_and_tokenizer(args.model, dtype=dtype, device=args.device)

if args.qat_bits is not None:
    from bitdescent.modeling import quantize_model
    quantize_model(model, args.qat_bits)
    
if args.direct_bits is not None:
    from bitdescent.modeling import quantize_model_direct
    quantize_model_direct(model, args.direct_bits)


row = {"run": args.run, "model": args.model, "bits": args.bits, "method": args.method, "seq_len": args.seq_len, "add_bos": args.add_bos, "dtype": args.dtype}
row["ppl_wikitext2"] = perplexity(model, tokenizer, seq_len=args.seq_len, add_bos=args.add_bos)

print(f"Perplexity WikiText-2 : {row['ppl_wikitext2']:.2f}")

if not args.no_zeroshot:
    row.update(zero_shot(model, tokenizer, limit=args.limit))
    print(row)

save_results(row)

# Execute replacing "xx", for an eval against reference : uv run python scripts/eval.py --model "model" --run "name" --method bf16 --bits 16 --dtype bf16 --seq-len 2048