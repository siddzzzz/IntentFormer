import os
import math
import glob
import json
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

def evaluate(model, dataloader, device, model_type, prompt_len, model_dtype="float16"):
    model.eval()
    total_loss_lm = 0.0
    total_loss_goal = 0.0
    total_cos_sim = 0.0
    total_batches = 0
    
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    # Run evaluation on at most 100 validation batches to keep checkpointing fast
    max_eval_batches = 100
    
    amp_dtype = torch.bfloat16 if model_dtype == "bfloat16" else torch.float16
    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            for batch in dataloader:
                if total_batches >= max_eval_batches:
                    break
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                
                if model_type == "intentformer":
                    logits, aux_outputs = model(input_ids)
                    
                    # Language modeling loss on response tokens
                    loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    
                    # Goal prediction loss
                    pred_goal = aux_outputs["predicted_goal"]
                    tgt_goal = aux_outputs["target_goal"]
                    loss_goal = F.mse_loss(pred_goal, tgt_goal)
                    
                    # Goal cosine similarity
                    cos_sim = F.cosine_similarity(pred_goal, tgt_goal).mean().item()
                    
                    total_loss_goal += loss_goal.item()
                    total_cos_sim += cos_sim
                else:
                    logits, _ = model(input_ids)
                    loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    
                total_loss_lm += loss_lm.item()
                total_batches += 1
            
    avg_loss_lm = total_loss_lm / total_batches
    perplexity = math.exp(min(avg_loss_lm, 100)) # Avoid overflow
    
    metrics = {
        "loss_lm": avg_loss_lm,
        "perplexity": perplexity
    }
    
    if model_type == "intentformer":
        metrics["loss_goal"] = total_loss_goal / total_batches
        metrics["goal_cos_sim"] = total_cos_sim / total_batches
        
    return metrics

def clean_old_checkpoints(run_dir, current_epoch):
    """
    Keep only the last 2 epoch checkpoints, deleting older ones.
    Best and latest checkpoints are managed separately.
    """
    pattern = os.path.join(run_dir, "epoch_*.pt")
    checkpoints = glob.glob(pattern)
    
    for ckpt in checkpoints:
        try:
            filename = os.path.basename(ckpt)
            parts = filename.split('_')
            epoch_num = int(parts[-1].split('.')[0])
            
            if epoch_num < current_epoch - 1:
                os.remove(ckpt)
                print(f"Deleted old checkpoint: {ckpt}")
        except ValueError:
            pass

def main():
    parser = argparse.ArgumentParser(description="Train Baseline Transformer vs IntentFormer")
    parser.add_argument("--model_type", type=str, default="intentformer", choices=["baseline", "intentformer"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--decay_horizon", type=int, default=128)
    parser.add_argument("--lambda_goal", type=float, default=1.0)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="wikitext-103", choices=["wikitext-2", "wikitext-103", "slimpajama"])
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision (AMP) training")
    
    # Model scaling arguments
    parser.add_argument("--d_model", type=int, default=256, help="Embedding dimension")
    parser.add_argument("--n_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--n_layers", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--grad_checkpointing", action="store_true", help="Enable gradient checkpointing (saves massive activation VRAM)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of gradient accumulation steps")
    parser.add_argument("--checkpoint_steps", type=int, default=7500, help="Save checkpoins and run validation evaluation every N steps")
    parser.add_argument("--compile", action="store_true", help="Compile model using torch.compile (PyTorch 2.0+ speedup)")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"], help="AMP data type (float16 or bfloat16)")
    
    args = parser.parse_args()
    args.amp = not args.no_amp
    
    if args.run_name is None:
        args.run_name = args.model_type
        
    run_dir = os.path.join(args.checkpoint_dir, args.run_name)
    set_seed(args.seed)
    os.makedirs(run_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Resume training state pre-load
    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    checkpoint = None
    
    # Initialize metrics history
    metrics_path = os.path.join(run_dir, "metrics.json")
    if args.resume and os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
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
        else:
            print(f"No checkpoint found at {args.resume}. Starting from scratch.")
            
    # Load dataloaders (with starting step offset to prevent duplicating dataset examples)
    print("Preparing dataloaders...")
    dataloaders, vocab_size = get_dataloaders(
        dataset_name=args.dataset,
        batch_size=args.batch_size, 
        seq_len=args.seq_len, 
        prompt_len=args.prompt_len,
        start_step=global_step,
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )
    
    # Build model
    if args.model_type == "baseline":
        print("Building Baseline Transformer...")
        model = BaselineTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            n_layers=args.n_layers,
            dropout=0.1
        )
    else:
        print("Building IntentFormer...")
        model = IntentFormer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            prompt_len=args.prompt_len,
            decay_horizon=args.decay_horizon,
            n_layers=args.n_layers,
            dropout=0.1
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
    
    if args.compile:
        print("Compiling model using torch.compile...")
        model = torch.compile(model)
        
    # Wrap model in nn.DataParallel for Multi-GPU training
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with nn.DataParallel!")
        model = nn.DataParallel(model)
        
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if checkpoint is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("Loaded optimizer state dict.")
        
    # Initialize GradScaler (only enabled for float16, bfloat16 doesn't need scale-factor updates)
    use_scaler = (device.type == "cuda" and args.amp and args.dtype == "float16")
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
    
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss_lm = 0.0
        epoch_loss_goal = 0.0
        epoch_batches = 0
        
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(dataloaders["train"]):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            # Wrap forward pass in autocast with correct dtype
            amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and args.amp)):
                if args.model_type == "intentformer":
                    logits, aux_outputs = model(input_ids)
                    
                    # Language modeling loss on response tokens (goal-guided path)
                    loss_lm_goal = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    
                    # Language modeling loss on causal path (standard causal LM training)
                    logits_causal = aux_outputs["logits_causal"]
                    loss_lm_causal = criterion(logits_causal.view(-1, logits_causal.size(-1)), labels.view(-1))
                    
                    # Joint LM loss
                    loss_lm = loss_lm_goal + 0.5 * loss_lm_causal
                    
                    # Goal prediction loss
                    pred_goal = aux_outputs["predicted_goal"]
                    tgt_goal = aux_outputs["target_goal"]
                    loss_goal = F.mse_loss(pred_goal, tgt_goal)
                    
                    # Joint loss (scaled by accumulation steps)
                    loss = (loss_lm + args.lambda_goal * loss_goal) / accum_steps
                    
                    epoch_loss_goal += loss_goal.item()
                else:
                    logits, _ = model(input_ids)
                    loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    loss = loss_lm / accum_steps
            
            # Scaled backward pass
            scaler.scale(loss).backward()
            
            # Record batch losses before optimizer step
            epoch_loss_lm += loss_lm_goal.item() if args.model_type == "intentformer" else loss_lm.item()
            epoch_batches += 1
            
            # Step optimizer every gradient_accumulation_steps
            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloaders["train"]):
                scaler.unscale_(optimizer)
                model_to_clip = model.module if isinstance(model, nn.DataParallel) else model
                torch.nn.utils.clip_grad_norm_(model_to_clip.parameters(), 1.0)
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                global_step += 1
                
                # Step-based Checkpointing and Evaluation
                if args.checkpoint_steps > 0 and global_step % args.checkpoint_steps == 0:
                    print(f"\n--- Step {global_step}: Running periodic evaluation and saving checkpoint ---")
                    model.eval()
                    val_metrics = evaluate(model, dataloaders["val"], device, args.model_type, args.prompt_len, args.dtype)
                    val_loss_lm = val_metrics["loss_lm"]
                    val_ppl = val_metrics["perplexity"]
                    
                    log_str = f"Step {global_step} Validation Results | LM Loss: {val_loss_lm:.4f} | Perplexity: {val_ppl:.2f}"
                    if args.model_type == "intentformer":
                        log_str += f" | Goal Loss: {val_metrics['loss_goal']:.4f} | Goal CosSim: {val_metrics['goal_cos_sim']:.4f}"
                    print(log_str)
                    
                    # Save checkpoint
                    checkpoint_state = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "model_state_dict": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "best_val_loss": best_val_loss,
                        "rng_state": torch.get_rng_state(),
                    }
                    if torch.cuda.is_available():
                        checkpoint_state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
                        
                    step_ckpt_path = os.path.join(run_dir, f"checkpoint_step_{global_step}.pt")
                    torch.save(checkpoint_state, step_ckpt_path)
                    print(f"Saved checkpoint: {step_ckpt_path}")
                    
                    # Save best if validation loss improved
                    if val_loss_lm < best_val_loss:
                        best_val_loss = val_loss_lm
                        checkpoint_state["best_val_loss"] = best_val_loss
                        best_path = os.path.join(run_dir, "best.pt")
                        torch.save(checkpoint_state, best_path)
                        print(f"New best validation loss! Saved best checkpoint to {best_path}")
                        
                    # Save metrics history
                    step_metrics = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_loss_lm": val_loss_lm,
                        "val_perplexity": val_ppl
                    }
                    if args.model_type == "intentformer":
                        step_metrics["val_loss_goal"] = val_metrics["loss_goal"]
                        step_metrics["val_goal_cos_sim"] = val_metrics["goal_cos_sim"]
                    
                    try:
                        if os.path.exists(metrics_path):
                            with open(metrics_path, "r") as f:
                                hist = json.load(f)
                        else:
                            hist = []
                        hist.append(step_metrics)
                        with open(metrics_path, "w") as f:
                            json.dump(hist, f, indent=4)
                    except Exception as e:
                        print(f"Failed to save metrics history: {e}")
                        
                    model.train()
            
            # Print training status every 100 steps
            if batch_idx % 100 == 0:
                unscaled_loss_val = loss.item() * accum_steps
                log_str = f"Batch {batch_idx}/{len(dataloaders['train'])} | LM Loss: {loss_lm.item():.4f}"
                if args.model_type == "intentformer":
                    log_str += f" | Goal Loss: {loss_goal.item():.4f} | Total Loss: {unscaled_loss_val:.4f}"
                print(log_str)
                
        # Reset dataset offset to 0 after the first resumed epoch completes
        if hasattr(dataloaders["train"].dataset, "start_sample_offset"):
            dataloaders["train"].dataset.start_sample_offset = 0
            print("Completed resumed epoch. Dataset starting offset reset to 0 for subsequent epochs.")
            
        # Epoch metrics
        avg_train_loss_lm = epoch_loss_lm / epoch_batches
        train_ppl = math.exp(min(avg_train_loss_lm, 100))
        
        print(f"Training Epoch {epoch} finished. Average LM Loss: {avg_train_loss_lm:.4f} | Perplexity: {train_ppl:.2f}")
        if args.model_type == "intentformer":
            print(f"Average Train Goal Loss: {epoch_loss_goal / epoch_batches:.4f}")
            
        # Validation evaluation at end of epoch
        print("Evaluating on validation split...")
        val_metrics = evaluate(model, dataloaders["val"], device, args.model_type, args.prompt_len, args.dtype)
        
        val_loss_lm = val_metrics["loss_lm"]
        val_ppl = val_metrics["perplexity"]
        
        log_str = f"Validation Results | LM Loss: {val_loss_lm:.4f} | Perplexity: {val_ppl:.2f}"
        if args.model_type == "intentformer":
            log_str += f" | Goal Loss: {val_metrics['loss_goal']:.4f} | Goal CosSim: {val_metrics['goal_cos_sim']:.4f}"
        print(log_str)
        
        # Save epoch metrics in history
        epoch_metrics = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss_lm": avg_train_loss_lm,
            "train_perplexity": train_ppl,
            "val_loss_lm": val_loss_lm,
            "val_perplexity": val_ppl
        }
        if args.model_type == "intentformer":
            epoch_metrics["train_loss_goal"] = epoch_loss_goal / epoch_batches
            epoch_metrics["val_loss_goal"] = val_metrics["loss_goal"]
            epoch_metrics["val_goal_cos_sim"] = val_metrics["goal_cos_sim"]
            
        metrics_history.append(epoch_metrics)
        
        with open(metrics_path, "w") as f:
            json.dump(metrics_history, f, indent=4)
        print(f"Saved metrics history to {metrics_path}")
        
        # Epoch Checkpointing
        checkpoint_state = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            checkpoint_state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            
        # Save latest
        latest_path = os.path.join(run_dir, "latest.pt")
        torch.save(checkpoint_state, latest_path)
        
        # Save epoch checkpoint
        epoch_path = os.path.join(run_dir, f"epoch_{epoch}.pt")
        torch.save(checkpoint_state, epoch_path)
        print(f"Saved checkpoint: {epoch_path}")
        
        # Clean up older epoch checkpoints
        clean_old_checkpoints(run_dir, epoch)
        
        # Save best if validation loss improved
        if val_loss_lm < best_val_loss:
            best_val_loss = val_loss_lm
            checkpoint_state["best_val_loss"] = best_val_loss
            best_path = os.path.join(run_dir, "best.pt")
            torch.save(checkpoint_state, best_path)
            print(f"New best validation loss! Saved best checkpoint to {best_path}")

if __name__ == "__main__":
    main()
