# bit-descent
Progressive bit-width and rank reduction for 1-bit and sub-1-bit quantization of SLMs. Reproduces ParetoQ, extends it with RelaxQAT bit schedules, and compares against NanoQuant on MobileLLM (all on Apple Silicon)


## Model : MobileLLM-125M

- Name : MobileLLM-125M (full version, 1-bit version and 2-bit version)
- num_hidden_layers : 30
- hidden_size : 576
- intermediate_size : 1536
- vocab_size : 32000
- num_attention_heads : 9 
- num_key_value_heads : 3
- params : 143.1 M

## Choices for the evaluation

- seq_len = 2048 (tested in scripts/02_check_perplexity.py)
