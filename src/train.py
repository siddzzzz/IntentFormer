import os
import math
import glob
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.data import get_dataloaders
from src.model import BaselineTransformer, IntentFormer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, path):
    """Writes checkpoint to a temp file and atomically replaces target to prevent Drive corruption."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_json_save(obj, path):
    """Atomically writes JSON metrics history so disconnects never leave truncated JSON."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def clean_old_step_checkpoints(run_dir, keep_last=2):
    """Retains only the most recent ``keep_last`` checkpoint_step_*.pt files."""
    if keep_last is None or keep_last < 0:
        return
    pattern = os.path.join(run_dir, "checkpoint_step_*.pt")
    entries = []
    for ckpt in glob.glob(pattern):
        name = os.path.basename(ckpt)
        m_step = name.replace("checkpoint_step_", "").replace(".pt", "")
        try:
            entries.append((int(m_step), ckpt))
        except ValueError:
            continue
    entries.sort(key=lambda x: x[0])
    for _, old_path in entries[:-keep_last] if keep_last > 0 else entries:
        try:
            os.remove(old_path)
            print(f"Removed old step checkpoint: {old_path}")
        except OSError as exc:
            print(f"Warning: could not remove {old_path}: {exc}")


def estimate_step_flops(model, batch_size, seq_len, two_pass=False):
    """Analytical forward+backward FLOPs estimate (PaLM/Kaplan 6*N*T convention)."""
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    vocab_params = raw_model.wte.weight.numel() + raw_model.wpe.weight.numel()
    non_emb_params = sum(p.numel() for p in raw_model.parameters()) - vocab_params
    tokens = batch_size * seq_len
    single_pass = 6.0 * non_emb_params * tokens
    return single_pass * (2.0 if two_pass else 1.0)


def get_cosine_lr(step, total_steps, max_lr, min_lr, warmup_steps):
    if total_steps <= 0:
        return max_lr
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def evaluate(model, dataloader, device, model_type, prompt_len, model_dtype="float16", kl_weight=0.1):
    model.eval()
    total_loss_lm = 0.0
    total_loss_goal = 0.0
    total_mse = 0.0
    total_cos_sim = 0.0
    total_batches = 0

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    max_eval_batches = 100
    amp_dtype = torch.bfloat16 if model_dtype == "bfloat16" else torch.float16

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            for batch in dataloader:
                if total_batches >= max_eval_batches:
                    break
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                if model_type in ("intentformer", "pooled_prompt"):
                    if model_type == "intentformer":
                        logits, aux_outputs = model(input_ids, kl_weight=kl_weight, goal_mode="mean")
                    else:
                        logits, aux_outputs = model(input_ids)

                    loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    if aux_outputs is not None and "predicted_goal" in aux_outputs:
                        pred_goal = aux_outputs["predicted_goal"]
                        tgt_goal = aux_outputs["target_goal"]
                        loss_goal = aux_outputs.get("goal_loss", F.mse_loss(pred_goal, tgt_goal))
                        mse = aux_outputs.get("goal_mse", F.mse_loss(pred_goal, tgt_goal))
                        cos_sim = F.cosine_similarity(pred_goal, tgt_goal).mean().item()
                        total_loss_goal += float(loss_goal.item())
                        total_mse += float(mse.item())
                        total_cos_sim += cos_sim
                else:
                    logits, _ = model(input_ids)
                    loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))

                total_loss_lm += loss_lm.item()
                total_batches += 1

    avg_loss_lm = total_loss_lm / max(1, total_batches)
    perplexity = math.exp(min(avg_loss_lm, 100))

    metrics = {
        "loss_lm": avg_loss_lm,
        "perplexity": perplexity,
    }

    if model_type == "intentformer":
        metrics["loss_goal"] = total_loss_goal / max(1, total_batches)
        metrics["mse_goal"] = total_mse / max(1, total_batches)
        metrics["goal_cos_sim"] = total_cos_sim / max(1, total_batches)

    return metrics


def clean_old_checkpoints(run_dir, current_epoch):
    """Keep only the last 2 epoch checkpoints, deleting older ones."""
    pattern = os.path.join(run_dir, "epoch_*.pt")
    for ckpt in glob.glob(pattern):
        try:
            filename = os.path.basename(ckpt)
            parts = filename.split("_")
            epoch_num = int(parts[-1].split(".")[0])
            if epoch_num < current_epoch - 1:
                os.remove(ckpt)
                print(f"Deleted old checkpoint: {ckpt}")
        except ValueError:
            pass


def build_checkpoint_state(epoch, global_step, args, model, optimizer, scaler, best_val_loss):
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    # Strip torch.compile wrapper prefix cleanly
    if hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "config": vars(args),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    return state


def main():
    parser = argparse.ArgumentParser(description="Train Baseline, PooledPrompt, or IntentFormer")
    parser.add_argument(
        "--model_type", type=str, default="intentformer", choices=["baseline", "intentformer", "pooled_prompt"]
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=0, help="Stop after max optimizer steps if > 0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--use_cosine_lr", action="store_true")
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--decay_horizon", type=int, default=128)
    parser.add_argument("--decay_mode", type=str, default="log_gate", choices=["log_gate", "legacy_mul"])
    parser.add_argument(
        "--decay_schedule",
        type=str,
        default="linear",
        choices=["linear", "constant", "cosine", "increasing", "learned", "none"],
    )
    parser.add_argument(
        "--goal_target",
        type=str,
        default="mean_completion",
        choices=["last_token", "mean_completion", "multi_anchor"],
    )
    parser.add_argument("--goal_predictor_type", type=str, default="mlp", choices=["mlp", "mdn", "cvae"])
    parser.add_argument("--num_goal_modes", type=int, default=4)
    parser.add_argument("--num_anchors", type=int, default=4)
    parser.add_argument("--goal_layers", type=str, default="all", choices=["all", "late"])
    parser.add_argument("--lambda_goal", type=float, default=1.0)
    parser.add_argument("--kl_beta", type=float, default=0.1)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument(
        "--dataset",
        type=str,
        default="wikitext-103",
        choices=["wikitext-2", "wikitext-103", "slimpajama", "writingprompts"],
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--auto_resume", action="store_true", help="Auto-resume from run_dir/latest.pt if present")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")

    # Model scaling arguments
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--checkpoint_steps", type=int, default=500)
    parser.add_argument("--keep_last_step_ckpts", type=int, default=2)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])

    args = parser.parse_args()
    args.amp = not args.no_amp

    if args.run_name is None:
        args.run_name = args.model_type

    run_dir = os.path.join(args.checkpoint_dir, args.run_name)
    set_seed(args.seed)
    os.makedirs(run_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"Using device: {device} | run_dir: {run_dir}")

    # Auto-resume support for Google Colab reconnects
    latest_candidate = os.path.join(run_dir, "latest.pt")
    if args.auto_resume and not args.resume and os.path.isfile(latest_candidate):
        args.resume = latest_candidate

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    checkpoint = None

    metrics_path = os.path.join(run_dir, "metrics.json")
    if args.resume and os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics_history = json.load(f)
            print(f"Loaded existing metrics history from {metrics_path}")
        except Exception as e:
            print(f"Failed to load metrics history: {e}. Starting fresh history.")
            metrics_history = []
    else:
        metrics_history = []

    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Resuming training from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
            start_epoch = checkpoint["epoch"]
            global_step = checkpoint.get("global_step", 0)
            best_val_loss = checkpoint.get("best_val_loss", float("inf"))
            print(f"Loaded checkpoint successfully. Resuming at epoch {start_epoch}, step {global_step}")
            if args.max_steps > 0 and global_step >= args.max_steps:
                print(
                    f"Checkpoint already reached max_steps={args.max_steps} (global_step={global_step}). "
                    "Skipping cleanly."
                )
                return
        else:
            print(f"No checkpoint found at {args.resume}. Starting from scratch.")

    print("Preparing dataloaders...")
    dataloaders, vocab_size = get_dataloaders(
        data_dir=args.data_dir,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        prompt_len=args.prompt_len,
        start_step=global_step,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )

    if args.model_type == "baseline":
        print("Building Baseline Transformer...")
        model = BaselineTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            n_layers=args.n_layers,
            dropout=0.1,
        )
    elif args.model_type == "pooled_prompt":
        from src.baselines import PooledPromptTransformer

        print("Building Pooled-Prompt KV Transformer (no future goal loss)...")
        model = PooledPromptTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            prompt_len=args.prompt_len,
            decay_horizon=args.decay_horizon,
            n_layers=args.n_layers,
            dropout=0.1,
            decay_mode=args.decay_mode,
            decay_schedule=args.decay_schedule,
            goal_layers=args.goal_layers,
        )
    else:
        print(
            f"Building IntentFormer (decay_mode={args.decay_mode}, schedule={args.decay_schedule}, "
            f"target={args.goal_target}, predictor={args.goal_predictor_type}, goal_layers={args.goal_layers})..."
        )
        model = IntentFormer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            prompt_len=args.prompt_len,
            decay_horizon=args.decay_horizon,
            n_layers=args.n_layers,
            dropout=0.1,
            decay_mode=args.decay_mode,
            decay_schedule=args.decay_schedule,
            goal_target=args.goal_target,
            goal_predictor_type=args.goal_predictor_type,
            num_goal_modes=args.num_goal_modes,
            goal_layers=args.goal_layers,
            num_anchors=args.num_anchors,
        )

    if checkpoint is not None:
        def clean_state_dict(state_dict):
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("_orig_mod."):
                    k = k[len("_orig_mod."):]
                if k.startswith("module."):
                    k = k[len("module."):]
                new_state_dict[k] = v
            return new_state_dict

        model.load_state_dict(clean_state_dict(checkpoint["model_state_dict"]))

    if args.grad_checkpointing:
        print("Enabling gradient checkpointing...")
        model.gradient_checkpointing_enable()

    model = model.to(device)
    two_pass = args.model_type == "intentformer"
    est_flops_per_step = estimate_step_flops(
        model, args.batch_size * args.gradient_accumulation_steps, args.seq_len, two_pass=two_pass
    )
    print(f"Estimated compute per optimizer step: {est_flops_per_step / 1e12:.3f} TFLOPs (two_pass={two_pass})")

    if args.compile:
        print("Compiling model using torch.compile...")
        model = torch.compile(model)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with nn.DataParallel!")
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    if checkpoint is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("Loaded optimizer state dict.")

    use_scaler = device.type == "cuda" and args.amp and args.dtype == "float16"
    scaler = torch.amp.GradScaler(enabled=use_scaler)
    if checkpoint is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        print("Loaded GradScaler state dict.")

    if checkpoint is not None:
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"].cpu())
        if "cuda_rng_state" in checkpoint and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng_state"]])

    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    accum_steps = args.gradient_accumulation_steps
    total_sched_steps = args.max_steps if args.max_steps > 0 else (
        args.epochs * max(1, len(dataloaders["train"]) // accum_steps)
    )

    def _run_periodic_save(epoch, step_times_ms):
        nonlocal best_val_loss
        print(f"\n--- Step {global_step}: Periodic validation & atomic Drive checkpoint ---", flush=True)
        model.eval()
        val_metrics = evaluate(
            model, dataloaders["val"], device, args.model_type, args.prompt_len, args.dtype, args.kl_beta
        )
        val_loss_lm = val_metrics["loss_lm"]
        val_ppl = val_metrics["perplexity"]
        avg_ms_step = float(np.mean(step_times_ms[-100:])) if step_times_ms else 0.0

        log_str = (
            f"Step {global_step} Validation | LM Loss: {val_loss_lm:.4f} | "
            f"PPL: {val_ppl:.2f} | ms/step: {avg_ms_step:.1f}"
        )
        if args.model_type == "intentformer":
            log_str += f" | Goal Loss: {val_metrics['loss_goal']:.4f} | CosSim: {val_metrics['goal_cos_sim']:.4f}"
        print(log_str, flush=True)

        checkpoint_state = build_checkpoint_state(
            epoch, global_step, args, model, optimizer, scaler, best_val_loss
        )
        step_ckpt_path = os.path.join(run_dir, f"checkpoint_step_{global_step}.pt")
        atomic_torch_save(checkpoint_state, step_ckpt_path)
        atomic_torch_save(checkpoint_state, os.path.join(run_dir, "latest.pt"))

        if val_loss_lm < best_val_loss:
            best_val_loss = val_loss_lm
            checkpoint_state["best_val_loss"] = best_val_loss
            atomic_torch_save(checkpoint_state, os.path.join(run_dir, "best.pt"))
            print(f"New best val loss ({best_val_loss:.4f}) -> saved best.pt", flush=True)

        clean_old_step_checkpoints(run_dir, keep_last=args.keep_last_step_ckpts)

        step_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "val_loss_lm": val_loss_lm,
            "val_perplexity": val_ppl,
            "avg_ms_per_step": avg_ms_step,
            "est_tflops_per_step": est_flops_per_step / 1e12,
        }
        if args.model_type == "intentformer":
            step_metrics["val_loss_goal"] = val_metrics["loss_goal"]
            step_metrics["val_mse_goal"] = val_metrics["mse_goal"]
            step_metrics["val_goal_cos_sim"] = val_metrics["goal_cos_sim"]

        metrics_history.append(step_metrics)
        atomic_json_save(metrics_history, metrics_path)
        model.train()

    stop_requested = False
    last_saved_step = global_step
    for epoch in range(start_epoch, args.epochs + 1):
        if stop_requested:
            break
        model.train()
        epoch_loss_lm = 0.0
        epoch_loss_goal = 0.0
        epoch_batches = 0
        step_t0 = time.perf_counter()
        step_times_ms = []

        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(dataloaders["train"]):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and args.amp)):
                if args.model_type == "intentformer":
                    logits, aux_outputs = model(input_ids, kl_weight=args.kl_beta, goal_mode="sample")
                    loss_lm_goal = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    logits_causal = aux_outputs["logits_causal"]
                    loss_lm_causal = criterion(logits_causal.view(-1, logits_causal.size(-1)), labels.view(-1))
                    loss_lm = loss_lm_goal + 0.5 * loss_lm_causal
                    loss_goal = aux_outputs["goal_loss"]
                    loss = (loss_lm + args.lambda_goal * loss_goal) / accum_steps
                    epoch_loss_goal += loss_goal.item()
                else:
                    logits, _ = model(input_ids)
                    loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    loss = loss_lm / accum_steps

            scaler.scale(loss).backward()

            epoch_loss_lm += loss_lm_goal.item() if args.model_type == "intentformer" else loss_lm.item()
            epoch_batches += 1

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloaders["train"]):
                if args.use_cosine_lr or args.max_steps > 0:
                    lr_now = get_cosine_lr(global_step, total_sched_steps, args.lr, args.min_lr, args.warmup_steps)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

                scaler.unscale_(optimizer)
                model_to_clip = model.module if isinstance(model, nn.DataParallel) else model
                torch.nn.utils.clip_grad_norm_(model_to_clip.parameters(), 1.0)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                global_step += 1
                step_dt_ms = (time.perf_counter() - step_t0) * 1000.0
                step_times_ms.append(step_dt_ms)
                step_t0 = time.perf_counter()

                if args.checkpoint_steps > 0 and global_step % args.checkpoint_steps == 0:
                    _run_periodic_save(epoch, step_times_ms)
                    last_saved_step = global_step

                if args.max_steps > 0 and global_step >= args.max_steps:
                    if last_saved_step != global_step:
                        _run_periodic_save(epoch, step_times_ms)
                        last_saved_step = global_step
                    print(f"Reached max_steps={args.max_steps}. Saved final checkpoint and exiting cleanly.")
                    stop_requested = True
                    break

            if batch_idx % 100 == 0:
                unscaled_loss_val = loss.item() * accum_steps
                log_str = f"Batch {batch_idx}/{len(dataloaders['train'])} | Step {global_step} | LM Loss: {loss_lm.item():.4f}"
                if args.model_type == "intentformer":
                    log_str += f" | Goal Loss: {loss_goal.item():.4f} | Total: {unscaled_loss_val:.4f}"
                print(log_str, flush=True)

        if hasattr(dataloaders["train"].dataset, "start_sample_offset"):
            dataloaders["train"].dataset.start_sample_offset = 0

        if stop_requested:
            break

        avg_train_loss_lm = epoch_loss_lm / max(1, epoch_batches)
        train_ppl = math.exp(min(avg_train_loss_lm, 100))
        val_metrics = evaluate(
            model, dataloaders["val"], device, args.model_type, args.prompt_len, args.dtype, args.kl_beta
        )
        val_loss_lm = val_metrics["loss_lm"]
        val_ppl = val_metrics["perplexity"]
        avg_ms_step = float(np.mean(step_times_ms)) if step_times_ms else 0.0

        epoch_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss_lm": avg_train_loss_lm,
            "train_perplexity": train_ppl,
            "val_loss_lm": val_loss_lm,
            "val_perplexity": val_ppl,
            "avg_ms_per_step": avg_ms_step,
            "est_tflops_per_step": est_flops_per_step / 1e12,
        }
        if args.model_type == "intentformer":
            epoch_metrics["train_loss_goal"] = epoch_loss_goal / max(1, epoch_batches)
            epoch_metrics["val_loss_goal"] = val_metrics["loss_goal"]
            epoch_metrics["val_mse_goal"] = val_metrics["mse_goal"]
            epoch_metrics["val_goal_cos_sim"] = val_metrics["goal_cos_sim"]

        metrics_history.append(epoch_metrics)
        atomic_json_save(metrics_history, metrics_path)

        checkpoint_state = build_checkpoint_state(
            epoch, global_step, args, model, optimizer, scaler, best_val_loss
        )
        atomic_torch_save(checkpoint_state, os.path.join(run_dir, "latest.pt"))
        atomic_torch_save(checkpoint_state, os.path.join(run_dir, f"epoch_{epoch}.pt"))
        clean_old_checkpoints(run_dir, epoch)

        if val_loss_lm < best_val_loss:
            best_val_loss = val_loss_lm
            checkpoint_state["best_val_loss"] = best_val_loss
            atomic_torch_save(checkpoint_state, os.path.join(run_dir, "best.pt"))
            print(f"New best validation loss ({best_val_loss:.4f})! Saved best.pt")


if __name__ == "__main__":
    main()
