import sys
from bitdescent.modeling import load_model_and_tokenizer

m, _ = load_model_and_tokenizer(sys.argv[1])
W = m.model.layers[0].self_attn.q_proj.weight
print(sys.argv[1], "| distinct values per row:", [W[i].float().unique().numel() for i in range(3)])