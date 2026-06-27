# IntentFormer

IntentFormer separates planning from realization by learning a compressed representation of communicative intent.

Given a prompt (context), a lightweight planner compresses the input into a small set of persistent intent tokens (4 learnable intent slots). A Transformer decoder then generates text by repeatedly consulting these intent tokens through cross-attention, enabling explicit goal-conditioned generation without trajectory forecasting or auxiliary planning losses.

The critical constraint of IntentFormer is that the decoder never has access to the planner's token-level outputs—only the 4 intent tokens survive the bottleneck. This effectively asks: Can four latent vectors summarize everything needed to continue 128 tokens of text?

## Architecture
- **Context/Target**: 128 context tokens, 128 target tokens.
- **Planner**: 2-layer Transformer encoder, $d_{model}=256$, heads=8, $d_{ff}=1024$.
- **Intent Bottleneck**: 4 learnable intent slots updated by cross-attending to the planner output, followed by one self-attention block.
- **Decoder**: 4-layer GPT-style decoder with standard cross-attention to the 4 intent tokens in every layer.
- **Objective**: Standard language modeling loss (next-token prediction).