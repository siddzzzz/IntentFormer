# IntentFormer

IntentFormer separates planning from realization by learning a compressed representation of communicative intent.

Given a prompt (context), a lightweight planner compresses the input into a small set of persistent intent tokens (4 learnable intent slots). A Transformer decoder then generates text by repeatedly consulting these intent tokens through cross-attention, enabling explicit goal-conditioned generation without trajectory forecasting or auxiliary planning losses.

The critical constraint of IntentFormer is that the decoder never has access to the planner's token-level outputs—only the 4 intent tokens survive the bottleneck. This effectively asks: Can four latent vectors summarize everything needed to continue 128 tokens of text?

## Architecture
- **Context/Target**: 128 context tokens, 128 target tokens.
- **Planner**: 2-layer Transformer encoder, $d_{model}=256$, heads=8, $d_{ff}=1024$.
- **Intent Bottleneck**: 4 learnable intent slots updated by cross-attending to the planner output, followed by one self-attention block.
- **Decoder**: 4-layer GPT-style decoder with standard cross-attention to the 4 intent tokens in every layer.
## Architecture Details & Hyperparameters

Below is the standard configuration and parameter breakdown for IntentFormer v1.0.

### Hyperparameters
| Hyperparameter | Value | Description |
| --- | --- | --- |
| `d_model` | 256 | Hidden dimension for all layers |
| `num_heads` | 8 | Number of attention heads |
| `d_ff` | 1024 | Feedforward layer dimension |
| `planner_layers` | 2 | Number of Transformer Encoder layers in the planner |
| `decoder_layers` | 4 | Number of GPT-style Decoder layers |
| `num_intents` | 4 | Number of learnable intent bottleneck slots |
| `max_seq_len` | 256 | 128 context tokens + 128 target continuation tokens |
| `vocab_size` | 50,257 | GPT-2 vocabulary size |

### Parameter Allocation
| Component | Parameters | Details |
| --- | --- | --- |
| **Token Embeddings** | 12.87M | Shared with LM head via strict weight tying (`self.lm_head.weight = self.embedding.weight`) |
| **Planner Encoder** | 1.58M | 2 layers |
| **Intent Bottleneck** | 0.53M | 4 intent slots, Cross-Attn, Self-Attn, LayerNorms |
| **Decoder** | 4.21M | 4 layers (Causal Self-Attn, Intent Cross-Attn, FFN) |
| **Total** | **19.19M** | Total trainable parameters |