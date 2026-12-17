# ICML Retraining & Evaluation Plan for IntentFormer

Yes — **targeted retraining on GPU is required** before submitting to ICML so every architectural fix (`log_gate`, `mean_completion`/`multi_anchor`, `MDN` multimodality, depth-matched `11L` late-layer injection, trained `PooledPromptTransformer`, and `GPT-2 Medium 355M` long-horizon adaptation) has real, un-fabricated empirical tables.

Your local machine has **PyTorch CPU only** (`torch.cuda.is_available() == False`), so all GPU training runs below are organized in [`scripts/icml_train_matrix.py`](scripts/icml_train_matrix.py) for cloud GPU execution (NVIDIA L4 / A100 / Kaggle T4), while post-training evaluation can run either in the cloud or locally on your RTX 3050 CUDA setup via our sequential low-VRAM harness.

---

## Training Runs Required (Priority Order)

| Run ID | Description | Fixes Which Reviewer Critique | Priority | Est. L4 Time | Command |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`T2_intent_loggate_9l`** | 9L IntentFormer with `decay_mode="log_gate"`, `goal_target="mean_completion"`, dynamic `prompt_len` | R3 (log-gate zero), R4, AI Reviewer | **Mandatory** | ~22h | `python -m scripts.icml_train_matrix --run T2_intent_loggate_9l` |
| **`T2b_intent_late_11l`** | Depth-matched 11L IntentFormer with late-layer injection only (`goal_layers="late"`) | R2 (W3 depth match), R3, AI Reviewer | **Mandatory** | ~24h | `python -m scripts.icml_train_matrix --run T2b_intent_late_11l` |
| **`T1_depth_baseline_9l`** | Depth-matched 9L Baseline Transformer on SlimPajama 1.98B tokens | R2 (W3 depth confound), AI Reviewer | **Mandatory** | ~12h | `python -m scripts.icml_train_matrix --run T1_depth_baseline_9l` |
| **`T4_pooled_prompt_baseline`** | `PooledPromptTransformer` trained with $\alpha_{\text{goal}} = 0$ (no future supervision) | Metareview, R4 (W1) | **Mandatory** | ~13h | `python -m scripts.icml_train_matrix --run T4_pooled_prompt_baseline` |
| **`T3a_mdn_multimodal`** | Multimodal `MDNGoalPredictor` ($K=4$ modes) + `multi_anchor` targets (10k steps) | R1 (multimodal MSE & shrinkage), R4, AI Reviewer | **Mandatory (Ablation)** | ~6h | `python -m scripts.icml_train_matrix --run T3a_mdn_multimodal` |
| **`T3b_schedule_constant`** | Controlled `constant` guidance schedule ($\gamma=1.0$) under `log_gate` (10k steps) | R3, R4 (decay motivation) | **Mandatory (Ablation)** | ~6h | `python -m scripts.icml_train_matrix --run T3b_schedule_constant` |
| **`T3c_schedule_learned`** | Adaptive learned gate $\gamma(x)=\sigma(Wx+b)$ under `log_gate` (10k steps) | R4 (learned schedule) | Recommended | ~6h | `python -m scripts.icml_train_matrix --run T3c_schedule_learned` |
| **`T5_gpt2_medium_long_horizon`** | Pretrained GPT-2 Medium (355M) adapted at `seq_len=512` (384-token continuation $>H$) | R2 (scale), R4 (transfer & >128 tokens) | **Strongly Recommended** | ~3h | `python -m scripts.icml_train_matrix --run T5_gpt2_medium_long_horizon` |

---

## Evaluation Runs Required After Checkpoints Finish

1. **SlimPajama $N=500$ Unified Benchmark + Competitors (`ActAdd`, `DecodingGuidance`, `Prefix`, `Memory`, `PooledPrompt`) + Interventions (`Clamping`, `Interpolation`, `ORACLE`, `DISABLED`, `Entity Hallucination`):**
   ```bash
   python -m scripts.icml_train_matrix --run T6_eval_slimpajama_500
   ```
2. **WikiText-103 $N=500$ Full Table (resolves R2 & AI Reviewer omission):**
   ```bash
   python -m scripts.icml_train_matrix --run T6b_eval_wikitext103_500
   ```
3. **Future-Token Probing across $N=500$ Sequences (`h_last`, `h_pool`, `g`, `g*`) on New Checkpoints:**
   ```bash
   python -m diagnostics.probe_future_tokens --ckpt checkpoints/intentformer_9l_loggate_meancomp/best.pt --decay_mode log_gate --goal_target mean_completion --num_samples 500 --output_file diagnostics/results/probing_loggate_500.json
   ```
4. **Pairwise Position-Debiased LLM-as-a-Judge Evaluation ($N=100$):**
   ```bash
   python -m diagnostics.llm_judge_eval --input_file diagnostics/results/rebuttal_experiments_results.json --num_samples 100
   ```
5. **Matched Overhead Benchmark (Parameter-Matched & Depth-Matched with Pass-1 / Pass-2 Split):**
   ```bash
   python -m diagnostics.measure_overhead --load_ckpts
   ```
