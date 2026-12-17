import argparse
import shlex
import subprocess
import sys


TRAINING_JOBS = {
    "T1_depth_baseline_9l": {
        "priority": "MANDATORY",
        "addresses": "R2 (W3), R3 (Mechanism isolation), AI Reviewer (Effiency depth confound)",
        "description": "Depth-matched 9-layer Baseline Transformer trained on SlimPajama (1.98B tokens) to disentangle depth from KV goal conditioning.",
        "est_l4_hours": "~12h",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "baseline",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "30000", "--use_cosine_lr", "--warmup_steps", "2000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "baseline_9l_slimpajama",
        ],
    },
    "T2_intent_loggate_9l": {
        "priority": "MANDATORY",
        "addresses": "R3 (Q3), R4 (W4), AI Reviewer (Score schedule exact zero & monotonicity)",
        "description": "9-layer IntentFormer retrained from scratch with log-gate decay (alpha_goal=0 when gamma=0) and mean_completion target.",
        "est_l4_hours": "~22h",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "intentformer",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
            "--decay_mode", "log_gate", "--decay_schedule", "linear",
            "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
            "--goal_layers", "all",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "30000", "--use_cosine_lr", "--warmup_steps", "2000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "intentformer_9l_loggate_meancomp",
        ],
    },
    "T2b_intent_late_11l": {
        "priority": "MANDATORY",
        "addresses": "R2 (W3), R3 (Layer/Param matching), AI Reviewer (Late-layer injection)",
        "description": "Depth-matched 11-layer IntentFormer with goal injection restricted to late layers (8,9,10) for low overhead.",
        "est_l4_hours": "~24h",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "intentformer",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "11",
            "--decay_mode", "log_gate", "--decay_schedule", "linear",
            "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
            "--goal_layers", "late",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "30000", "--use_cosine_lr", "--warmup_steps", "2000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "intentformer_11l_late_loggate",
        ],
    },
    "T3a_mdn_multimodal": {
        "priority": "MANDATORY (Ablation Grid)",
        "addresses": "R1 (W2/W3), R3 (Ambiguous prompts), R4 (W2), AI Reviewer (Stochastic predictor)",
        "description": "Multimodal MDN Goal Predictor (K=4 modes) with log-gate decay to compare mode sampling vs conditional-mean averaging.",
        "est_l4_hours": "~6h (10k steps controlled)",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "intentformer",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
            "--decay_mode", "log_gate", "--decay_schedule", "linear",
            "--goal_target", "multi_anchor", "--goal_predictor_type", "mdn", "--num_goal_modes", "4",
            "--goal_layers", "late",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "10000", "--use_cosine_lr", "--warmup_steps", "1000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "ablation_mdn_multianchor_10k",
        ],
    },
    "T3b_schedule_constant": {
        "priority": "MANDATORY (Ablation Grid)",
        "addresses": "R3 (Decay schedule), R4 (Constant/increasing/learned schedules)",
        "description": "Controlled schedule comparison with constant gamma=1.0 under log_gate.",
        "est_l4_hours": "~6h (10k steps controlled)",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "intentformer",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
            "--decay_mode", "log_gate", "--decay_schedule", "constant",
            "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
            "--goal_layers", "late",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "10000", "--use_cosine_lr", "--warmup_steps", "1000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "ablation_constant_10k",
        ],
    },
    "T3c_schedule_learned": {
        "priority": "RECOMMENDED (Ablation Grid)",
        "addresses": "R4 (Adaptive / learned schedule)",
        "description": "Learned state-dependent gate gamma(x) = sigmoid(W x + b) under log_gate.",
        "est_l4_hours": "~6h (10k steps controlled)",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "intentformer",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
            "--decay_mode", "log_gate", "--decay_schedule", "learned",
            "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
            "--goal_layers", "late",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "10000", "--use_cosine_lr", "--warmup_steps", "1000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "ablation_learned_gate_10k",
        ],
    },
    "T4_pooled_prompt_baseline": {
        "priority": "MANDATORY",
        "addresses": "Metareview, R4 (W1: inject h_pool without L_goal)",
        "description": "Trained PooledPromptTransformer baseline on SlimPajama with alpha_goal=0 to isolate future supervision.",
        "est_l4_hours": "~13h",
        "cmd": [
            sys.executable, "-m", "src.train",
            "--model_type", "pooled_prompt",
            "--dataset", "slimpajama",
            "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
            "--decay_mode", "log_gate", "--decay_schedule", "linear",
            "--goal_layers", "all",
            "--batch_size", "32", "--gradient_accumulation_steps", "8",
            "--max_steps", "30000", "--use_cosine_lr", "--warmup_steps", "2000",
            "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
            "--dtype", "bfloat16", "--grad_checkpointing",
            "--run_name", "pooled_prompt_9l_slimpajama",
        ],
    },
    "T5_gpt2_medium_long_horizon": {
        "priority": "STRONGLY RECOMMENDED",
        "addresses": "R2 (Overgeneralization), R4 (Transfer to larger pretrained LMs & >128 token continuations)",
        "description": "Adaptation of pretrained GPT-2 Medium (355M) with seq_len=512 (prompt=128, continuation=384) to verify scaling & long-horizon drift beyond H=128.",
        "est_l4_hours": "~3h (frozen backbone) / ~8h (unfrozen)",
        "cmd": [
            sys.executable, "-m", "src.pretrained_intentformer",
            "--model_name", "gpt2-medium",
            "--dataset", "slimpajama",
            "--seq_len", "512", "--prompt_len", "128", "--decay_horizon", "128",
            "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
            "--freeze_backbone",
            "--batch_size", "4", "--max_steps", "5000", "--lr", "1e-4",
            "--save_dir", "checkpoints/pretrained_gpt2_medium_intent",
        ],
    },
    "T6_eval_slimpajama_500": {
        "priority": "MANDATORY (Post-Training Eval)",
        "addresses": "All reviewers: 500-sample benchmark, competitors, slope, clamping, interpolation, entity rate",
        "description": "Unified ICML evaluation suite on SlimPajama N=500.",
        "est_l4_hours": "~0.5h (RTX 3050 compatible sequential)",
        "cmd": [
            sys.executable, "-m", "diagnostics.icml_eval_suite",
            "--dataset", "slimpajama", "--num_samples", "500",
            "--output_file", "diagnostics/results/icml_eval_slimpajama_500.json",
        ],
    },
    "T6b_eval_wikitext103_500": {
        "priority": "MANDATORY (Post-Training Eval)",
        "addresses": "R2 (W2), AI Reviewer (Missing WikiText-103 table)",
        "description": "Unified ICML evaluation suite on WikiText-103 N=500.",
        "est_l4_hours": "~0.5h",
        "cmd": [
            sys.executable, "-m", "diagnostics.icml_eval_suite",
            "--dataset", "wikitext-103", "--num_samples", "500",
            "--baseline_ckpt", "checkpoints/baseline_wikitext103/best.pt",
            "--baseline_layers", "11",
            "--intentformer_ckpt", "checkpoints/intentformer_103/best.pt",
            "--intentformer_layers", "9",
            "--decay_mode", "legacy_mul",
            "--output_file", "diagnostics/results/icml_eval_wikitext103_500.json",
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(description="ICML Reproducible Training & Evaluation Matrix Launcher")
    parser.add_argument("--list", action="store_true", help="Print all configured runs and exit")
    parser.add_argument("--run", type=str, nargs="+", help="Run one or more job IDs (or 'all')")
    parser.add_argument("--dry_run", action="store_true", help="Print shell commands without executing")
    args = parser.parse_args()

    if args.list or not args.run:
        print("=== ICML Training & Evaluation Matrix ===")
        for jid, info in TRAINING_JOBS.items():
            print(f"\n[{jid}] ({info['priority']}) Est: {info['est_l4_hours']}")
            print(f"  Fixes: {info['addresses']}")
            print(f"  Desc:  {info['description']}")
            print(f"  Cmd:   {shlex.join(info['cmd'])}")
        return

    targets = list(TRAINING_JOBS.keys()) if "all" in args.run else args.run
    for jid in targets:
        if jid not in TRAINING_JOBS:
            raise ValueError(f"Unknown job ID: {jid}. Available: {list(TRAINING_JOBS.keys())}")
        info = TRAINING_JOBS[jid]
        cmd_str = shlex.join(info["cmd"])
        print(f"\n>>> [{jid}] {info['description']}\n>>> CMD: {cmd_str}")
        if not args.dry_run:
            subprocess.run(info["cmd"], check=True)


if __name__ == "__main__":
    main()
