import os
import sys
import shlex
import argparse
import subprocess


PROFILE_CONFIGS = {
    "l4": {
        "batch_size": "64",
        "grad_accum": "4",
        "dtype": "bfloat16",
        "extra_flags": ["--compile"],
        "cu_per_hr": 4.0,
        "gpt2_bs": "4",
        "gpt2_ga": "4",
        "note": "Best FLOPs/credit (~4 CU/hr, 24 GB VRAM; SDPA fits without grad checkpointing)",
    },
    "t4": {
        "batch_size": "16",
        "grad_accum": "16",
        "dtype": "float16",
        "extra_flags": ["--grad_checkpointing"],
        "cu_per_hr": 1.8,
        "gpt2_bs": "4",
        "gpt2_ga": "4",
        "note": "Ultra-budget (~1.8 CU/hr, 16 GB VRAM; best for WT-103, GPT-2 Medium & eval)",
    },
    "a100": {
        "batch_size": "128",
        "grad_accum": "2",
        "dtype": "bfloat16",
        "extra_flags": ["--compile"],
        "cu_per_hr": 12.0,
        "gpt2_bs": "8",
        "gpt2_ga": "2",
        "note": "Fastest wall-clock (~12 CU/hr, 40/80 GB VRAM)",
    },
}


def detect_gpu_profile():
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0).upper()
            if "A100" in name or "H100" in name:
                return "a100"
            if "L4" in name:
                return "l4"
            if "T4" in name or "V100" in name or "P100" in name:
                return "t4"
    except Exception:
        pass
    return "l4"


def build_training_jobs(
    profile="l4",
    checkpoint_dir="checkpoints",
    results_dir="diagnostics/results",
    data_dir="data",
    main_steps=30000,
    ablation_steps=5000,
):
    """Builds the credit-optimized ICML training & evaluation matrix."""
    if profile == "auto":
        profile = detect_gpu_profile()
    cfg = PROFILE_CONFIGS[profile]

    common_train = [
        "--data_dir", data_dir,
        "--checkpoint_dir", checkpoint_dir,
        "--batch_size", cfg["batch_size"],
        "--gradient_accumulation_steps", cfg["grad_accum"],
        "--use_cosine_lr",
        "--dtype", cfg["dtype"],
        "--checkpoint_steps", "500",
        "--keep_last_step_ckpts", "2",
        "--auto_resume",
        *cfg["extra_flags"],
    ]

    ms = str(main_steps)
    as_ = str(ablation_steps)
    ck = lambda name: os.path.join(checkpoint_dir, name, "best.pt")
    rs = lambda name: os.path.join(results_dir, name)

    return {
        # -------------------- PHASE A: CORE 30k-STEP MODELS (RECOMMENDED: L4) --------------------
        "T2_intent_loggate_9l": {
            "phase": "A",
            "rec_gpu": "L4",
            "est_time_l4": "~4.8h",
            "est_credits": "~19 CU",
            "priority": "MANDATORY",
            "addresses": "R3 (exact zero log-gate), R4, AI Reviewer (score schedule & mean_completion target)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--goal_layers", "all",
                "--max_steps", ms, "--warmup_steps", "2000",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "intentformer_9l_loggate_meancomp",
                *common_train,
            ],
        },
        "T2b_intent_late_11l": {
            "phase": "A",
            "rec_gpu": "L4",
            "est_time_l4": "~5.0h",
            "est_credits": "~20 CU",
            "priority": "MANDATORY",
            "addresses": "R2 (W3 depth-matched 11L vs 11L), R3, AI Reviewer (late-layer efficiency)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "11",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--goal_layers", "late",
                "--max_steps", ms, "--warmup_steps", "2000",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "intentformer_11l_late_loggate",
                *common_train,
            ],
        },
        "T4_pooled_prompt_9l": {
            "phase": "A",
            "rec_gpu": "L4",
            "est_time_l4": "~3.2h",
            "est_credits": "~13 CU",
            "priority": "MANDATORY",
            "addresses": "Metareview, R4 (W1: inject h_pool without L_goal)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "pooled_prompt", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_layers", "all",
                "--max_steps", ms, "--warmup_steps", "2000",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "pooled_prompt_9l_slimpajama",
                *common_train,
            ],
        },

        # -------------------- PHASE A_base: OPTIONAL BASELINES (SKIP 11L IF REUSING!) --------------------
        "T1_baseline_11l": {
            "phase": "A_base",
            "rec_gpu": "L4",
            "est_time_l4": "~2.6h",
            "est_credits": "~10 CU (skip if reusing existing 11L baseline)",
            "priority": "OPTIONAL (if reusing AAAI ckpt)",
            "addresses": "Main 11L parameter-matched causal baseline (unified cosine LR)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "baseline", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "11",
                "--max_steps", ms, "--warmup_steps", "2000",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "baseline_11l_slimpajama",
                *common_train,
            ],
        },
        "T1b_depth_baseline_9l": {
            "phase": "A_base",
            "rec_gpu": "L4",
            "est_time_l4": "~2.2h",
            "est_credits": "~9 CU",
            "priority": "MANDATORY (Depth Match)",
            "addresses": "R2 (W3 depth confound), AI Reviewer (efficiency isolation)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "baseline", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--max_steps", ms, "--warmup_steps", "2000",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "baseline_9l_slimpajama",
                *common_train,
            ],
        },

        # -------------------- PHASE B: CONTROLLED 5k-STEP ABLATIONS (RECOMMENDED: L4) --------------------
        "T3f_control_meancomp_linear": {
            "phase": "B",
            "rec_gpu": "L4",
            "est_time_l4": "~0.8h",
            "est_credits": "~3.2 CU",
            "priority": "MANDATORY (Ablation Control)",
            "addresses": "Apples-to-apples 5k-step control (mean_completion + linear + mlp + late)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--goal_layers", "late",
                "--max_steps", as_, "--warmup_steps", "500",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "ablation_control_meancomp_linear_5k",
                *common_train,
            ],
        },
        "T3a_mdn_multianchor": {
            "phase": "B",
            "rec_gpu": "L4",
            "est_time_l4": "~0.9h",
            "est_credits": "~3.6 CU",
            "priority": "MANDATORY (Ablation)",
            "addresses": "R1 (W2/W3 multimodality), R3, R4 (multi-anchor), AI Reviewer (stochastic predictor)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_target", "multi_anchor", "--goal_predictor_type", "mdn", "--num_goal_modes", "4",
                "--goal_layers", "late",
                "--max_steps", as_, "--warmup_steps", "500",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "ablation_mdn_multianchor_5k",
                *common_train,
            ],
        },
        "T3b_target_last_token": {
            "phase": "B",
            "rec_gpu": "L4",
            "est_time_l4": "~0.8h",
            "est_credits": "~3.2 CU",
            "priority": "MANDATORY (Ablation)",
            "addresses": "R1, R4, AI Reviewer (h_N vs mean_completion target ablation)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_target", "last_token", "--goal_predictor_type", "mlp",
                "--goal_layers", "late",
                "--max_steps", as_, "--warmup_steps", "500",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "ablation_last_token_5k",
                *common_train,
            ],
        },
        "T3c_schedule_constant": {
            "phase": "B",
            "rec_gpu": "L4",
            "est_time_l4": "~0.8h",
            "est_credits": "~3.2 CU",
            "priority": "MANDATORY (Ablation)",
            "addresses": "R3 & R4 (linear decay vs constant gamma=1.0 under log_gate)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "constant",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--goal_layers", "late",
                "--max_steps", as_, "--warmup_steps", "500",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "ablation_constant_5k",
                *common_train,
            ],
        },
        "T3d_schedule_learned": {
            "phase": "B",
            "rec_gpu": "L4",
            "est_time_l4": "~0.8h",
            "est_credits": "~3.2 CU",
            "priority": "RECOMMENDED (Ablation)",
            "addresses": "R4 (adaptive learned gate schedule)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "slimpajama",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "learned",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--goal_layers", "late",
                "--max_steps", as_, "--warmup_steps", "500",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "ablation_learned_gate_5k",
                *common_train,
            ],
        },
        "T3e_prefix_and_memory": {
            "phase": "B",
            "rec_gpu": "T4/L4",
            "est_time_l4": "~0.2h",
            "est_credits": "~0.5 CU",
            "priority": "MANDATORY (Baselines)",
            "addresses": "R2 & AI Reviewer (500-sample matched Prefix P=10 and Memory P=1 baselines)",
            "cmd": [
                sys.executable, "-m", "scripts.train_prefix_memory",
                "--baseline_ckpt", ck("baseline_11l_slimpajama"),
                "--dataset", "slimpajama", "--data_dir", data_dir,
                "--save_dir", os.path.join(checkpoint_dir, "prefix_memory_baselines"),
                "--n_layers", "11", "--batch_size", "32", "--steps", "3000",
                "--dtype", cfg["dtype"], "--auto_resume",
            ],
        },

        # -------------------- PHASE C: PRETRAINED 355M SCALING (>H=128, T4/L4) --------------------
        "T5_gpt2_medium_512": {
            "phase": "C",
            "rec_gpu": "T4/L4",
            "est_time_l4": "~1.0h",
            "est_credits": "~3.5 CU",
            "priority": "STRONGLY RECOMMENDED",
            "addresses": "R2 (scale), R4 (transfer to larger pretrained LMs & 384-token continuation >H)",
            "cmd": [
                sys.executable, "-m", "src.pretrained_intentformer",
                "--model_name", "gpt2-medium",
                "--dataset", "slimpajama", "--data_dir", data_dir,
                "--seq_len", "512", "--prompt_len", "128", "--decay_horizon", "128",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--freeze_backbone",
                "--batch_size", cfg["gpt2_bs"],
                "--gradient_accumulation_steps", cfg["gpt2_ga"],
                "--max_steps", "3000", "--checkpoint_steps", "500", "--keep_last_step_ckpts", "2",
                "--auto_resume", "--dtype", cfg["dtype"], "--lr", "1e-4",
                "--save_dir", os.path.join(checkpoint_dir, "pretrained_gpt2_medium_intent"),
            ],
        },
        "T5_eval_gpt2_medium_384": {
            "phase": "C",
            "rec_gpu": "T4",
            "est_time_l4": "~0.5h (T4)",
            "est_credits": "~1.0 CU",
            "priority": "STRONGLY RECOMMENDED",
            "addresses": "R2 & R4 (beyond-horizon drift slope up to 384 tokens on GPT-2 Medium)",
            "cmd": [
                sys.executable, "-m", "src.pretrained_intentformer",
                "--model_name", "gpt2-medium",
                "--dataset", "slimpajama", "--data_dir", data_dir,
                "--seq_len", "512", "--prompt_len", "128", "--max_gen_len", "384",
                "--num_eval_samples", "250", "--eval_only",
                "--save_dir", os.path.join(checkpoint_dir, "pretrained_gpt2_medium_intent"),
                "--eval_output", rs("gpt2_medium_long_horizon.json"),
            ],
        },

        # -------------------- PHASE D: WIKITEXT-103 MATCHED (T4/L4) --------------------
        "T6_wt103_baseline": {
            "phase": "D",
            "rec_gpu": "T4/L4",
            "est_time_l4": "~0.6h",
            "est_credits": "~2.0 CU",
            "priority": "MANDATORY (skip if reusing WT-103 baseline)",
            "addresses": "R2 (W2), AI Reviewer (WikiText-103 matched baseline)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "baseline", "--dataset", "wikitext-103",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "11",
                "--max_steps", "6000", "--warmup_steps", "600",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "wt103_baseline_11l",
                *common_train,
            ],
        },
        "T6b_wt103_intent_loggate": {
            "phase": "D",
            "rec_gpu": "T4/L4",
            "est_time_l4": "~1.0h",
            "est_credits": "~3.5 CU",
            "priority": "MANDATORY",
            "addresses": "R2 (W2), AI Reviewer (WikiText-103 matched log-gate IntentFormer)",
            "cmd": [
                sys.executable, "-m", "src.train",
                "--model_type", "intentformer", "--dataset", "wikitext-103",
                "--d_model", "768", "--n_heads", "12", "--n_layers", "9",
                "--decay_mode", "log_gate", "--decay_schedule", "linear",
                "--goal_target", "mean_completion", "--goal_predictor_type", "mlp",
                "--goal_layers", "all",
                "--max_steps", "6000", "--warmup_steps", "600",
                "--lr", "6e-4", "--min_lr", "6e-5", "--weight_decay", "0.1",
                "--run_name", "wt103_intentformer_9l_loggate",
                *common_train,
            ],
        },

        # -------------------- PHASE E: FULL ICML EVALUATION & TABLES (T4) --------------------
        "E1_eval_slimpajama_500": {
            "phase": "E",
            "rec_gpu": "T4",
            "est_time_l4": "~0.8h (T4)",
            "est_credits": "~1.5 CU",
            "priority": "MANDATORY",
            "addresses": "All reviewers (N=500 benchmark, competitors, MDN sample vs mean, clamping, interpolation, ORACLE, recovery, entity rate)",
            "cmd": [
                sys.executable, "-m", "diagnostics.icml_eval_suite",
                "--dataset", "slimpajama", "--data_dir", data_dir, "--num_samples", "500",
                "--baseline_ckpt", ck("baseline_11l_slimpajama"),
                "--baseline_9l_ckpt", ck("baseline_9l_slimpajama"),
                "--intentformer_ckpt", ck("intentformer_9l_loggate_meancomp"),
                "--intentformer_11l_ckpt", ck("intentformer_11l_late_loggate"),
                "--pooled_ckpt", ck("pooled_prompt_9l_slimpajama"),
                "--mdn_ckpt", ck("ablation_mdn_multianchor_5k"),
                "--memory_ckpt", os.path.join(checkpoint_dir, "prefix_memory_baselines", "memory_p1.pt"),
                "--prefix_ckpt", os.path.join(checkpoint_dir, "prefix_memory_baselines", "prefix_p10.pt"),
                "--output_file", rs("icml_eval_slimpajama_500.json"),
            ],
        },
        "E2_eval_wikitext103_500": {
            "phase": "E",
            "rec_gpu": "T4",
            "est_time_l4": "~0.4h (T4)",
            "est_credits": "~0.7 CU",
            "priority": "MANDATORY",
            "addresses": "R2 (W2), AI Reviewer (WikiText-103 N=500 table)",
            "cmd": [
                sys.executable, "-m", "diagnostics.icml_eval_suite",
                "--dataset", "wikitext-103", "--data_dir", data_dir, "--num_samples", "500",
                "--baseline_ckpt", ck("wt103_baseline_11l"),
                "--intentformer_ckpt", ck("wt103_intentformer_9l_loggate"),
                "--output_file", rs("icml_eval_wikitext103_500.json"),
            ],
        },
        "E3_probe_500": {
            "phase": "E",
            "rec_gpu": "T4",
            "est_time_l4": "~0.05h",
            "est_credits": "~0.1 CU",
            "priority": "MANDATORY",
            "addresses": "R4 (LM-head future-token probing on new mean_completion + log_gate checkpoint)",
            "cmd": [
                sys.executable, "-m", "diagnostics.probe_future_tokens",
                "--ckpt", ck("intentformer_9l_loggate_meancomp"),
                "--decay_mode", "log_gate", "--goal_target", "mean_completion",
                "--num_samples", "500",
                "--output_file", rs("probing_loggate_500.json"),
            ],
        },
        "E4_overhead_gpu": {
            "phase": "E",
            "rec_gpu": "L4/T4",
            "est_time_l4": "~0.05h",
            "est_credits": "~0.2 CU",
            "priority": "MANDATORY",
            "addresses": "R2 (W3) & AI Reviewer (depth-matched vs param-matched overhead with Pass-1/Pass-2 split)",
            "cmd": [sys.executable, "-m", "diagnostics.measure_overhead", "--steps", "100"],
        },
        "E5_summarize_tables": {
            "phase": "E",
            "rec_gpu": "CPU/T4",
            "est_time_l4": "<1 min",
            "est_credits": "~0 CU",
            "priority": "MANDATORY",
            "addresses": "Generates paste-ready LaTeX rows for paper_icml.tex",
            "cmd": [
                sys.executable, "-m", "scripts.summarize_icml_results",
                "--results_dir", results_dir,
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Credit-Optimized ICML Training & Evaluation Matrix")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "t4", "l4", "a100"])
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="diagnostics/results")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--main_steps", type=int, default=30000)
    parser.add_argument("--ablation_steps", type=int, default=5000)
    parser.add_argument("--list", action="store_true", help="Print all configured runs and exit")
    parser.add_argument("--phase", type=str, choices=["A", "A_base", "B", "C", "D", "E"], help="Run all jobs in a phase")
    parser.add_argument("--run", type=str, nargs="+", help="Run one or more job IDs (or 'all')")
    parser.add_argument("--dry_run", action="store_true", help="Print shell commands without executing")
    args = parser.parse_args()

    resolved_profile = detect_gpu_profile() if args.profile == "auto" else args.profile
    jobs = build_training_jobs(
        profile=resolved_profile,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        data_dir=args.data_dir,
        main_steps=args.main_steps,
        ablation_steps=args.ablation_steps,
    )

    if args.list or (not args.run and not args.phase):
        print(f"=== ICML Credit-Optimized Matrix (profile={resolved_profile}: {PROFILE_CONFIGS[resolved_profile]['note']}) ===")
        for jid, info in jobs.items():
            print(f"\n[{jid}] Phase {info['phase']} | Rec GPU: {info['rec_gpu']} | Est: {info['est_time_l4']} ({info['est_credits']})")
            print(f"  Priority: {info['priority']} | Fixes: {info['addresses']}")
            print(f"  Cmd:      {shlex.join(info['cmd'])}")
        return

    if args.phase:
        targets = [jid for jid, info in jobs.items() if info["phase"] == args.phase]
    elif "all" in args.run:
        targets = list(jobs.keys())
    else:
        targets = args.run

    for jid in targets:
        if jid not in jobs:
            raise ValueError(f"Unknown job ID: {jid}. Available: {list(jobs.keys())}")
        info = jobs[jid]
        cmd_str = shlex.join(info["cmd"])
        print(f"\n>>> [{jid}] (Phase {info['phase']}, rec {info['rec_gpu']}, est {info['est_credits']})\n>>> CMD: {cmd_str}", flush=True)
        if not args.dry_run:
            subprocess.run(info["cmd"], check=True)


if __name__ == "__main__":
    main()
