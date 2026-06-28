import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import os
import json
from tqdm import tqdm
from dataset import get_dataloader
from models.v2_intent_former import IntentFormerV2

import argparse

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--planner_layers", type=int, default=2)
    parser.add_argument("--decoder_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--log_interval", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    batch_size = args.batch_size
    d_model = args.d_model
    num_heads = args.num_heads
    planner_layers = args.planner_layers
    decoder_layers = args.decoder_layers
    d_ff = args.d_ff
    learning_rate = args.learning_rate
    epochs = args.epochs
    
    train_loader, vocab_size = get_dataloader(split="train", batch_size=batch_size, target_type="semantic")
    val_loader, _ = get_dataloader(split="validation", batch_size=batch_size, target_type="semantic")
    
    model = IntentFormerV2(
        vocab_size=vocab_size,
        d_model=d_model,
        num_intents=4,
        planner_layers=planner_layers,
        decoder_layers=decoder_layers,
        num_heads=num_heads,
        d_ff=d_ff
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")
    
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
        
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    def get_lr_scheduler(optimizer, warmup_steps, total_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.05)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps)
    
    run_dir = "kaggle_run/IntentFormerV2"
    os.makedirs(run_dir, exist_ok=True)
    metrics_file = os.path.join(run_dir, "metrics.json")
    
    best_val_loss = float('inf')
    metrics_history = []
    
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        total_lm_loss = 0
        total_cos_loss = 0
        total_mse_loss = 0
        
        # Lambda Schedule
        if epoch < 2:  # Epochs 1-2
            lambda_intent = 0.05
        elif epoch < 5:  # Epochs 3-5
            lambda_intent = 0.1
        else:          # Epochs 6+
            lambda_intent = 0.2
            
        print(f"\n--- Epoch {epoch+1}/{epochs} | Lambda_Intent = {lambda_intent} ---")
        
        import time
        step_start_time = time.time()
        
        for batch_idx, batch in enumerate(train_loader):
            context = batch['context'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            labels = batch['labels'].to(device)
            semantic_targets = batch['semantic_targets'].to(device) # [batch, 4, 256]
            
            optimizer.zero_grad()
            
            logits, _, pred_futures, _ = model(context, decoder_input)
            
            # LM Loss
            logits_flat = logits.view(-1, vocab_size)
            labels_flat = labels.view(-1)
            lm_loss = F.cross_entropy(logits_flat, labels_flat)
            
            # Intent Loss (Per-slot Cosine + 0.1 * MSE)
            # pred_futures is [batch, 4, 256]
            
            # We don't average across slots, we sum across slots to allow individual weighting later
            # L = L_LM + lambda * sum_k (L_k)
            batch_cos_loss = 0
            batch_mse_loss = 0
            
            for k in range(4):
                pred_k = pred_futures[:, k, :]
                targ_k = semantic_targets[:, k, :]
                
                c_loss = 1.0 - F.cosine_similarity(pred_k, targ_k, dim=-1).mean()
                m_loss = F.mse_loss(pred_k, targ_k)
                
                batch_cos_loss += c_loss
                batch_mse_loss += m_loss
            
            # intent_loss is already a sum across the 4 slots
            intent_loss = batch_cos_loss + 0.1 * batch_mse_loss
            
            loss = lm_loss + lambda_intent * intent_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            total_lm_loss += lm_loss.item()
            total_cos_loss += batch_cos_loss.item()
            total_mse_loss += batch_mse_loss.item()
            
            if batch_idx > 0 and batch_idx % args.log_interval == 0:
                step_time = time.time() - step_start_time
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | LM Loss: {lm_loss.item():.4f} | Cos Loss: {batch_cos_loss.item():.4f} | Time for {args.log_interval} steps: {step_time:.2f}s")
                step_start_time = time.time()
            
        # Validation
        model.eval()
        total_val_lm_loss = 0
        total_val_cos_loss = 0
        total_val_mse_loss = 0
        
        # Track per-slot similarities
        val_slot_cosines = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        val_slot_losses = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                context = batch['context'].to(device)
                decoder_input = batch['decoder_input'].to(device)
                labels = batch['labels'].to(device)
                semantic_targets = batch['semantic_targets'].to(device)
                
                logits, _, pred_futures, _ = model(context, decoder_input)
                
                logits_flat = logits.view(-1, vocab_size)
                labels_flat = labels.view(-1)
                
                lm_loss = F.cross_entropy(logits_flat, labels_flat)
                total_val_lm_loss += lm_loss.item()
                
                b_cos = 0
                b_mse = 0
                
                for k in range(4):
                    pred_k = pred_futures[:, k, :]
                    targ_k = semantic_targets[:, k, :]
                    
                    # Compute raw cosine similarity (not loss) for tracking prediction quality
                    cos_sim = F.cosine_similarity(pred_k, targ_k, dim=-1).mean().item()
                    val_slot_cosines[k] += cos_sim
                    
                    c_loss = 1.0 - cos_sim
                    m_loss = F.mse_loss(pred_k, targ_k).item()
                    
                    b_cos += c_loss
                    b_mse += m_loss
                    
                    val_slot_losses[k] += (c_loss + 0.1 * m_loss)
                    
                total_val_cos_loss += b_cos
                total_val_mse_loss += b_mse
                
        num_val_batches = len(val_loader)
        avg_val_lm_loss = total_val_lm_loss / num_val_batches
        avg_val_cos_loss = total_val_cos_loss / num_val_batches
        avg_val_mse_loss = total_val_mse_loss / num_val_batches
        
        for k in range(4):
            val_slot_cosines[k] /= num_val_batches
            val_slot_losses[k] /= num_val_batches
            
        val_perplexity = math.exp(avg_val_lm_loss)
        
        print(f"Val LM Loss: {avg_val_lm_loss:.4f} | Val PPL: {val_perplexity:.2f}")
        print(f"Val Total Cos Loss: {avg_val_cos_loss:.4f} | Total MSE Loss: {avg_val_mse_loss:.4f}")
        print("--- Slot Prediction Quality (Avg Cosine Similarity) ---")
        for k in range(4):
            print(f"  Slot {k} Similarity: {val_slot_cosines[k]:.4f}  |  Loss: {val_slot_losses[k]:.4f}")
        
        metrics = {
            "epoch": epoch + 1,
            "train_lm_loss": total_lm_loss / len(train_loader),
            "val_lm_loss": avg_val_lm_loss,
            "val_perplexity": val_perplexity,
            "val_cos_loss": avg_val_cos_loss,
            "val_mse_loss": avg_val_mse_loss,
            "lambda_intent": lambda_intent,
            "slot_similarities": val_slot_cosines,
            "slot_losses": val_slot_losses
        }
        
        metrics_history.append(metrics)
        
        with open(metrics_file, "w") as f:
            json.dump(metrics_history, f, indent=4)
            
        # Save epoch checkpoint (save unwrapped model state)
        model_to_save = model.module if hasattr(model, 'module') else model
        epoch_ckpt_path = os.path.join(run_dir, f"model_epoch_{epoch+1}.pt")
        torch.save(model_to_save.state_dict(), epoch_ckpt_path)
        print(f"Saved epoch checkpoint to {epoch_ckpt_path}")
            
        if avg_val_lm_loss < best_val_loss:
            best_val_loss = avg_val_lm_loss
            best_model_path = os.path.join(run_dir, "best_model.pt")
            torch.save(model_to_save.state_dict(), best_model_path)
            print(f"Saved new best model to {best_model_path}!")
            
    print("Training complete!")

if __name__ == "__main__":
    train()
