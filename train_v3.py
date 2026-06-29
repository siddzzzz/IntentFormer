import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import os
import json
import time
import argparse
from tqdm import tqdm
from dataset import get_dataloader
from models.v3_intent_former import IntentFormerV3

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
    parser.add_argument("--num_intents", type=int, default=4)
    parser.add_argument("--lambda_div", type=float, default=0.1, help="Weight for slot diversity loss")
    parser.add_argument("--lambda_ent", type=float, default=0.1, help="Weight for attention entropy loss")
    parser.add_argument("--dataset_prefix", type=str, default="tokenized", help="Prefix for dataset (e.g. tokenized, shakespeare)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    train_loader, vocab_size = get_dataloader(split="train", batch_size=args.batch_size, target_type=None, prefix=args.dataset_prefix)
    val_loader, _ = get_dataloader(split="validation", batch_size=args.batch_size, target_type=None, prefix=args.dataset_prefix)
    
    model = IntentFormerV3(
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_intents=args.num_intents,
        planner_layers=args.planner_layers,
        decoder_layers=args.decoder_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")
    
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
        
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    def get_lr_scheduler(optimizer, warmup_steps, total_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.05)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps)
    
    run_dir = "checkpoints/IntentFormerV3"
    os.makedirs(run_dir, exist_ok=True)
    metrics_file = os.path.join(run_dir, "metrics.json")
    
    best_val_loss = float('inf')
    metrics_history = []
    
    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0
        total_lm_loss = 0
        total_div_loss = 0
        total_ent_loss = 0
        
        # Ramp up regularizers over first 3 epochs to let LM stabilize
        if epoch < 1:
            l_div, l_ent = 0.0, 0.0
        elif epoch < 2:
            l_div, l_ent = args.lambda_div * 0.5, args.lambda_ent * 0.5
        else:
            l_div, l_ent = args.lambda_div, args.lambda_ent
            
        print(f"\n--- Epoch {epoch+1}/{args.epochs} | lambda_div = {l_div:.2f}, lambda_ent = {l_ent:.2f} ---")
        
        step_start_time = time.time()
        
        for batch_idx, batch in enumerate(train_loader):
            context = batch['context'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            # V3 returns logits, intents, all_cross_attn_weights
            logits, intents, attn_weights_list = model(context, decoder_input)
            
            # 1. LM Loss
            logits_flat = logits.view(-1, vocab_size)
            labels_flat = labels.view(-1)
            lm_loss = F.cross_entropy(logits_flat, labels_flat)
            
            # 2. Slot Diversity Loss (Penalize cosine similarity > 0.3)
            # intents shape: [batch, num_intents, d_model]
            div_loss = 0.0
            pairs = 0
            for i in range(args.num_intents):
                for j in range(i + 1, args.num_intents):
                    sim = F.cosine_similarity(intents[:, i, :], intents[:, j, :], dim=-1)
                    # We penalize similarity that exceeds the margin
                    div_loss += torch.relu(sim - 0.3).mean()
                    pairs += 1
            div_loss = div_loss / max(1, pairs)
            
            # 3. Attention Entropy Loss
            # We want to maximize entropy -> minimize negative entropy
            # attn_weights_list contains [batch, target_len, num_intents] for each layer
            ent_loss = 0.0
            if len(attn_weights_list) > 0:
                # We care most about the final layers, but let's average over all
                avg_attn = torch.stack(attn_weights_list).mean(dim=0) # [batch, target_len, num_intents]
                
                # Fix: We want the *sequence-level average* to be uniform (use all slots over time)
                # but we want *per-token* attention to be sharp!
                # Average attention over the sequence length (dim=1)
                seq_avg_attn = avg_attn.mean(dim=1) # [batch, num_intents]
                
                # Calculate entropy of the sequence-averaged attention
                eps = 1e-8
                entropy = -torch.sum(seq_avg_attn * torch.log(seq_avg_attn + eps), dim=-1) # [batch]
                
                max_entropy = math.log(args.num_intents)
                ent_loss = (max_entropy - entropy).mean()
            
            # Total Loss
            loss = lm_loss + (l_div * div_loss) + (l_ent * ent_loss)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            total_lm_loss += lm_loss.item()
            if isinstance(div_loss, torch.Tensor): total_div_loss += div_loss.item()
            if isinstance(ent_loss, torch.Tensor): total_ent_loss += ent_loss.item()
            
            if batch_idx > 0 and batch_idx % args.log_interval == 0:
                step_time = time.time() - step_start_time
                d_val = div_loss.item() if isinstance(div_loss, torch.Tensor) else 0.0
                e_val = ent_loss.item() if isinstance(ent_loss, torch.Tensor) else 0.0
                print(f"E{epoch+1} | B{batch_idx}/{len(train_loader)} | LM: {lm_loss.item():.4f} | Div: {d_val:.4f} | Ent: {e_val:.4f} | Time: {step_time:.2f}s")
                step_start_time = time.time()
            
        # Validation
        model.eval()
        val_lm = 0
        val_div = 0
        val_ent = 0
        
        # Also track the raw slot cosine similarities for monitoring
        val_sims = {}
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                context = batch['context'].to(device)
                decoder_input = batch['decoder_input'].to(device)
                labels = batch['labels'].to(device)
                
                logits, intents, attn_weights_list = model(context, decoder_input)
                
                lm = F.cross_entropy(logits.view(-1, vocab_size), labels.view(-1))
                val_lm += lm.item()
                
                pairs = 0
                d_loss = 0
                for i in range(args.num_intents):
                    for j in range(i + 1, args.num_intents):
                        sim = F.cosine_similarity(intents[:, i, :], intents[:, j, :], dim=-1).mean()
                        key = f"cos(Z{i},Z{j})"
                        val_sims[key] = val_sims.get(key, 0.0) + sim.item()
                        d_loss += torch.relu(sim - 0.3).item()
                        pairs += 1
                val_div += (d_loss / pairs)
                
                if len(attn_weights_list) > 0:
                    avg_attn = torch.stack(attn_weights_list).mean(dim=0)
                    seq_avg_attn = avg_attn.mean(dim=1) # [batch, num_intents]
                    entropy = -torch.sum(seq_avg_attn * torch.log(seq_avg_attn + 1e-8), dim=-1)
                    val_ent += (math.log(args.num_intents) - entropy.mean().item())
                
        num_val = len(val_loader)
        val_lm /= num_val
        val_div /= num_val
        val_ent /= num_val
        for k in val_sims: val_sims[k] /= num_val
        
        val_ppl = math.exp(val_lm)
        
        print(f"Val LM: {val_lm:.4f} | Val PPL: {val_ppl:.2f}")
        print(f"Val Div Loss: {val_div:.4f} | Val Ent Loss: {val_ent:.4f}")
        print("--- Slot Similarities ---")
        for k, v in val_sims.items():
            print(f"  {k} = {v:.4f}")
            
        metrics = {
            "epoch": epoch + 1,
            "train_lm_loss": total_lm_loss / len(train_loader),
            "val_lm_loss": val_lm,
            "val_perplexity": val_ppl,
            "val_div_loss": val_div,
            "val_ent_loss": val_ent,
            "slot_similarities": val_sims
        }
        metrics_history.append(metrics)
        with open(metrics_file, "w") as f:
            json.dump(metrics_history, f, indent=4)
            
        model_to_save = model.module if hasattr(model, 'module') else model
        epoch_ckpt_path = os.path.join(run_dir, f"model_epoch_{epoch+1}.pt")
        torch.save(model_to_save.state_dict(), epoch_ckpt_path)
        print(f"Saved epoch checkpoint to {epoch_ckpt_path}")
            
        if val_lm < best_val_loss:
            best_val_loss = val_lm
            best_model_path = os.path.join(run_dir, "best_model.pt")
            torch.save(model_to_save.state_dict(), best_model_path)
            print(f"Saved new best model to {best_model_path}!")
            
    print("Training complete!")

if __name__ == "__main__":
    train()
