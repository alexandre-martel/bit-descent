
ids    : [1, 450, 7483, 310, 3444, 338]
tokens : ['<s>', '▁The', '▁capital', '▁of', '▁France', '▁is']
vocab  : 32000
Loading weights: 100%|█████████| 273/273 [00:00<00:00, 41838.83it/s]
LlamaConfig {
  "architectures": [
    "LlamaForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 1,
  "dtype": "bfloat16",
  "eos_token_id": 2,
  "head_dim": 64,
  "hidden_act": "silu",
  "hidden_size": 576,
  "initializer_range": 0.02,
  "intermediate_size": 1536,
  "max_position_embeddings": 8192,
  "mlp_bias": false,
  "model_type": "llama",
  "num_attention_heads": 9,
  "num_hidden_layers": 30,
  "num_key_value_heads": 3,
  "pad_token_id": null,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_parameters": {
    "rope_theta": 20000.0,
    "rope_type": "default"
  },
  "tie_word_embeddings": false,
  "transformers_version": "5.27.1",
  "use_cache": true,
  "vocab_size": 32000
}


Params : 143.1 M,  device : mps,  dtype : torch.bfloat16

The capital of France is the city of Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital of France is Paris.
The capital

name                                                       shape (in x out)
model.layers.0.self_attn.q_proj                                  (576, 576)
model.layers.0.self_attn.k_proj                                  (192, 576)
model.layers.0.self_attn.v_proj                                  (192, 576)
model.layers.0.self_attn.o_proj                                  (576, 576)
model.layers.0.mlp.gate_proj                                    (1536, 576)
model.layers.0.mlp.up_proj                                      (1536, 576)
model.layers.0.mlp.down_proj                                    (576, 1536)
model.layers.1.self_attn.q_proj                                  (576, 576)
model.layers.1.self_attn.k_proj                                  (192, 576)
model.layers.1.self_attn.v_proj                                  (192, 576)
model.layers.1.self_attn.o_proj                                  (576, 576)
model.layers.1.mlp.gate_proj                                    (1536, 576)
model.layers.1.mlp.up_proj                                      (1536, 576)
model.layers.1.mlp.down_proj                                    (576, 1536)
model.layers.2.self_attn.q_proj                                  (576, 576)
model.layers.2.self_attn.k_proj                                  (192, 576)
model.layers.2.self_attn.v_proj                                  (192, 576)
model.layers.2.self_attn.o_proj                                  (576, 576)
model.layers.2.mlp.gate_proj                                    (1536, 576)
model.layers.2.mlp.up_proj                                      (1536, 576)
model.layers.2.mlp.down_proj                                    (576, 1536)
model.layers.3.self_attn.q_proj                                  (576, 576)
model.layers.3.self_attn.k_proj                                  (192, 576)
model.layers.3.self_attn.v_proj                                  (192, 576)
model.layers.3.self_attn.o_proj                                  (576, 576)
model.layers.3.mlp.gate_proj                                    (1536, 576)
model.layers.3.mlp.up_proj                                      (1536, 576)
model.layers.3.mlp.down_proj                                    (576, 1536)
model.layers.4.self_attn.q_proj                                  (576, 576)
model.layers.4.self_attn.k_proj                                  (192, 576)
model.layers.4.self_attn.v_proj                                  (192, 576)
model.layers.4.self_attn.o_proj                                  (576, 576)
model.layers.4.mlp.gate_proj                                    (1536, 576)
model.layers.4.mlp.up_proj                                      (1536, 576)
model.layers.4.mlp.down_proj                                    (576, 1536)
model.layers.5.self_attn.q_proj                                  (576, 576)
model.layers.5.self_attn.k_proj                                  (192, 576)
model.layers.5.self_attn.v_proj                                  (192, 576)
model.layers.5.self_attn.o_proj                                  (576, 576)
model.layers.5.mlp.gate_proj                                    (1536, 576)
model.layers.5.mlp.up_proj                                      (1536, 576)
model.layers.5.mlp.down_proj                                    (576, 1536)
model.layers.6.self_attn.q_proj                                  (576, 576)
model.layers.6.self_attn.k_proj                                  (192, 576)
model.layers.6.self_attn.v_proj                                  (192, 576)
model.layers.6.self_attn.o_proj                                  (576, 576)
model.layers.6.mlp.gate_proj                                    (1536, 576)
model.layers.6.mlp.up_proj                                      (1536, 576)
model.layers.6.mlp.down_proj                                    (576, 1536)
model.layers.7.self_attn.q_proj                                  (576, 576)
model.layers.7.self_attn.k_proj                                  (192, 576)
model.layers.7.self_attn.v_proj                                  (192, 576)
model.layers.7.self_attn.o_proj                                  (576, 576)
model.layers.7.mlp.gate_proj                                    (1536, 576)
model.layers.7.mlp.up_proj                                      (1536, 576)
model.layers.7.mlp.down_proj                                    (576, 1536)
model.layers.8.self_attn.q_proj                                  (576, 576)
model.layers.8.self_attn.k_proj                                  (192, 576)
model.layers.8.self_attn.v_proj                                  (192, 576)
model.layers.8.self_attn.o_proj                                  (576, 576)
model.layers.8.mlp.gate_proj                                    (1536, 576)
model.layers.8.mlp.up_proj                                      (1536, 576)
model.layers.8.mlp.down_proj                                    (576, 1536)
model.layers.9.self_attn.q_proj                                  (576, 576)
model.layers.9.self_attn.k_proj                                  (192, 576)
model.layers.9.self_attn.v_proj                                  (192, 576)
model.layers.9.self_attn.o_proj                                  (576, 576)
model.layers.9.mlp.gate_proj                                    (1536, 576)
model.layers.9.mlp.up_proj                                      (1536, 576)
model.layers.9.mlp.down_proj                                    (576, 1536)
model.layers.10.self_attn.q_proj                                 (576, 576)
model.layers.10.self_attn.k_proj                                 (192, 576)
model.layers.10.self_attn.v_proj                                 (192, 576)
model.layers.10.self_attn.o_proj                                 (576, 576)
model.layers.10.mlp.gate_proj                                   (1536, 576)
model.layers.10.mlp.up_proj                                     (1536, 576)
model.layers.10.mlp.down_proj                                   (576, 1536)
model.layers.11.self_attn.q_proj                                 (576, 576)
model.layers.11.self_attn.k_proj                                 (192, 576)
model.layers.11.self_attn.v_proj                                 (192, 576)
model.layers.11.self_attn.o_proj                                 (576, 576)
model.layers.11.mlp.gate_proj                                   (1536, 576)
model.layers.11.mlp.up_proj                                     (1536, 576)
model.layers.11.mlp.down_proj                                   (576, 1536)
model.layers.12.self_attn.q_proj                                 (576, 576)
model.layers.12.self_attn.k_proj                                 (192, 576)
model.layers.12.self_attn.v_proj                                 (192, 576)
model.layers.12.self_attn.o_proj                                 (576, 576)
model.layers.12.mlp.gate_proj                                   (1536, 576)
model.layers.12.mlp.up_proj                                     (1536, 576)
model.layers.12.mlp.down_proj                                   (576, 1536)
model.layers.13.self_attn.q_proj                                 (576, 576)
model.layers.13.self_attn.k_proj                                 (192, 576)
model.layers.13.self_attn.v_proj                                 (192, 576)
model.layers.13.self_attn.o_proj                                 (576, 576)
model.layers.13.mlp.gate_proj                                   (1536, 576)
model.layers.13.mlp.up_proj                                     (1536, 576)
model.layers.13.mlp.down_proj                                   (576, 1536)
model.layers.14.self_attn.q_proj                                 (576, 576)
model.layers.14.self_attn.k_proj                                 (192, 576)
model.layers.14.self_attn.v_proj                                 (192, 576)
model.layers.14.self_attn.o_proj                                 (576, 576)
model.layers.14.mlp.gate_proj                                   (1536, 576)
model.layers.14.mlp.up_proj                                     (1536, 576)
model.layers.14.mlp.down_proj                                   (576, 1536)
model.layers.15.self_attn.q_proj                                 (576, 576)
model.layers.15.self_attn.k_proj                                 (192, 576)
model.layers.15.self_attn.v_proj                                 (192, 576)
model.layers.15.self_attn.o_proj                                 (576, 576)
model.layers.15.mlp.gate_proj                                   (1536, 576)
model.layers.15.mlp.up_proj                                     (1536, 576)
model.layers.15.mlp.down_proj                                   (576, 1536)
model.layers.16.self_attn.q_proj                                 (576, 576)
model.layers.16.self_attn.k_proj                                 (192, 576)
model.layers.16.self_attn.v_proj                                 (192, 576)
model.layers.16.self_attn.o_proj                                 (576, 576)
model.layers.16.mlp.gate_proj                                   (1536, 576)
model.layers.16.mlp.up_proj                                     (1536, 576)
model.layers.16.mlp.down_proj                                   (576, 1536)
model.layers.17.self_attn.q_proj                                 (576, 576)
model.layers.17.self_attn.k_proj                                 (192, 576)
model.layers.17.self_attn.v_proj                                 (192, 576)
model.layers.17.self_attn.o_proj                                 (576, 576)
model.layers.17.mlp.gate_proj                                   (1536, 576)
model.layers.17.mlp.up_proj                                     (1536, 576)
model.layers.17.mlp.down_proj                                   (576, 1536)
model.layers.18.self_attn.q_proj                                 (576, 576)
model.layers.18.self_attn.k_proj                                 (192, 576)
model.layers.18.self_attn.v_proj                                 (192, 576)
model.layers.18.self_attn.o_proj                                 (576, 576)
model.layers.18.mlp.gate_proj                                   (1536, 576)
model.layers.18.mlp.up_proj                                     (1536, 576)
model.layers.18.mlp.down_proj                                   (576, 1536)
model.layers.19.self_attn.q_proj                                 (576, 576)
model.layers.19.self_attn.k_proj                                 (192, 576)
model.layers.19.self_attn.v_proj                                 (192, 576)
model.layers.19.self_attn.o_proj                                 (576, 576)
model.layers.19.mlp.gate_proj                                   (1536, 576)
model.layers.19.mlp.up_proj                                     (1536, 576)
model.layers.19.mlp.down_proj                                   (576, 1536)
model.layers.20.self_attn.q_proj                                 (576, 576)
model.layers.20.self_attn.k_proj                                 (192, 576)
model.layers.20.self_attn.v_proj                                 (192, 576)
model.layers.20.self_attn.o_proj                                 (576, 576)
model.layers.20.mlp.gate_proj                                   (1536, 576)
model.layers.20.mlp.up_proj                                     (1536, 576)
model.layers.20.mlp.down_proj                                   (576, 1536)
model.layers.21.self_attn.q_proj                                 (576, 576)
model.layers.21.self_attn.k_proj                                 (192, 576)
model.layers.21.self_attn.v_proj                                 (192, 576)
model.layers.21.self_attn.o_proj                                 (576, 576)
model.layers.21.mlp.gate_proj                                   (1536, 576)
model.layers.21.mlp.up_proj                                     (1536, 576)
model.layers.21.mlp.down_proj                                   (576, 1536)
model.layers.22.self_attn.q_proj                                 (576, 576)
model.layers.22.self_attn.k_proj                                 (192, 576)
model.layers.22.self_attn.v_proj                                 (192, 576)
model.layers.22.self_attn.o_proj                                 (576, 576)
model.layers.22.mlp.gate_proj                                   (1536, 576)
model.layers.22.mlp.up_proj                                     (1536, 576)
model.layers.22.mlp.down_proj                                   (576, 1536)
model.layers.23.self_attn.q_proj                                 (576, 576)
model.layers.23.self_attn.k_proj                                 (192, 576)
model.layers.23.self_attn.v_proj                                 (192, 576)
model.layers.23.self_attn.o_proj                                 (576, 576)
model.layers.23.mlp.gate_proj                                   (1536, 576)
model.layers.23.mlp.up_proj                                     (1536, 576)
model.layers.23.mlp.down_proj                                   (576, 1536)
model.layers.24.self_attn.q_proj                                 (576, 576)
model.layers.24.self_attn.k_proj                                 (192, 576)
model.layers.24.self_attn.v_proj                                 (192, 576)
model.layers.24.self_attn.o_proj                                 (576, 576)
model.layers.24.mlp.gate_proj                                   (1536, 576)
model.layers.24.mlp.up_proj                                     (1536, 576)
model.layers.24.mlp.down_proj                                   (576, 1536)
model.layers.25.self_attn.q_proj                                 (576, 576)
model.layers.25.self_attn.k_proj                                 (192, 576)
model.layers.25.self_attn.v_proj                                 (192, 576)
model.layers.25.self_attn.o_proj                                 (576, 576)
model.layers.25.mlp.gate_proj                                   (1536, 576)
model.layers.25.mlp.up_proj                                     (1536, 576)
model.layers.25.mlp.down_proj                                   (576, 1536)
model.layers.26.self_attn.q_proj                                 (576, 576)
model.layers.26.self_attn.k_proj                                 (192, 576)
model.layers.26.self_attn.v_proj                                 (192, 576)
model.layers.26.self_attn.o_proj                                 (576, 576)
model.layers.26.mlp.gate_proj                                   (1536, 576)
model.layers.26.mlp.up_proj                                     (1536, 576)
model.layers.26.mlp.down_proj                                   (576, 1536)
model.layers.27.self_attn.q_proj                                 (576, 576)
model.layers.27.self_attn.k_proj                                 (192, 576)
model.layers.27.self_attn.v_proj                                 (192, 576)
model.layers.27.self_attn.o_proj                                 (576, 576)
model.layers.27.mlp.gate_proj                                   (1536, 576)
model.layers.27.mlp.up_proj                                     (1536, 576)
model.layers.27.mlp.down_proj                                   (576, 1536)
model.layers.28.self_attn.q_proj                                 (576, 576)
model.layers.28.self_attn.k_proj                                 (192, 576)
model.layers.28.self_attn.v_proj                                 (192, 576)
model.layers.28.self_attn.o_proj                                 (576, 576)
model.layers.28.mlp.gate_proj                                   (1536, 576)
model.layers.28.mlp.up_proj                                     (1536, 576)
model.layers.28.mlp.down_proj                                   (576, 1536)
model.layers.29.self_attn.q_proj                                 (576, 576)
model.layers.29.self_attn.k_proj                                 (192, 576)
model.layers.29.self_attn.v_proj                                 (192, 576)
model.layers.29.self_attn.o_proj                                 (576, 576)
model.layers.29.mlp.gate_proj                                   (1536, 576)
model.layers.29.mlp.up_proj                                     (1536, 576)
model.layers.29.mlp.down_proj                                   (576, 1536)
lm_head                                                        (32000, 576)

Quantizable weights (nn.Linear without lm_head) : 106.2 M
Embedding : (32000, 576) = 18.4 M
lm_head weights = embedding weights ? : False