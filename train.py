import torch
import torch.nn as nn
from torch.optim import AdamW
from models.intent_former import IntentFormer
from dataset import get_dataloader
import math
import time
import os
import json
import argparse

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from (e.g. ./checkpoints/best_model.pt)")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs to train")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--log_interval", type=int, default=10, help="Log interval in steps")
    parser.add_argument("--d_model", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--planner_layers", type=int, default=2, help="Number of planner layers")
    parser.add_argument("--decoder_layers", type=int, default=4, help="Number of decoder layers")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--d_ff", type=int, default=1024, help="Feedforward dimension")
    parser.add_argument("--num_intents", type=int, default=4, help="Number of intent tokens")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    batch_size = args.batch_size
    context_len = 128
    target_len = 128
    epochs = args.epochs
    
    # Relative paths for Kaggle compatibility
    checkpoint_dir = "./checkpoints"
    data_dir = "./data"
    metrics_file = "./metrics.json"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Load dataset
    train_loader, vocab_size = get_dataloader(split="train", batch_size=batch_size, 
                                              context_len=context_len, target_len=target_len, 
                                              data_dir=data_dir)
    val_loader, _ = get_dataloader(split="validation", batch_size=batch_size, 
                                   context_len=context_len, target_len=target_len, 
                                   data_dir=data_dir)
    
    # Initialize model
    model = IntentFormer(
        vocab_size=vocab_size, 
        d_model=args.d_model, 
        num_intents=args.num_intents, 
        planner_layers=args.planner_layers, 
        decoder_layers=args.decoder_layers, 
        num_heads=args.num_heads, 
        d_ff=args.d_ff,
        tie_weights=True
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")
    
    optimizer = AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    start_epoch = 0
    best_val_loss = float('inf')
    metrics_history = []

    # Resume logic
    if args.resume:
        if os.path.exists(args.resume):
            print(f"Resuming training from {args.resume}...")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"Resumed at epoch {start_epoch} with best val loss {best_val_loss:.4f}")
            
            # Load existing metrics if available
            if os.path.exists(metrics_file):
                with open(metrics_file, 'r') as f:
                    metrics_history = json.load(f)
        else:
            print(f"WARNING: Checkpoint {args.resume} not found. Starting from scratch.")
            
    # Wrap model in DataParallel for multi-GPU training
    if torch.cuda.device_count() > 1:
        print(f"Automatically detected and utilizing {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
    
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0
        start_time = time.time()
        
        step_start_time = time.time()
        
        for batch_idx, batch in enumerate(train_loader):
            context = batch['context'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits, intents, _ = model(context, decoder_input)
            
            # Reshape for loss
            logits = logits.view(-1, vocab_size)
            labels = labels.view(-1)
            
            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx > 0 and batch_idx % args.log_interval == 0:
                step_time = time.time() - step_start_time
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | Time for {args.log_interval} steps: {step_time:.2f}s")
                step_start_time = time.time()
                
        avg_train_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                context = batch['context'].to(device)
                decoder_input = batch['decoder_input'].to(device)
                labels = batch['labels'].to(device)
                
                logits, _, _ = model(context, decoder_input)
                loss = criterion(logits.view(-1, vocab_size), labels.view(-1))
                total_val_loss += loss.item()
                
        avg_val_loss = total_val_loss / len(val_loader)
        val_ppl = math.exp(avg_val_loss)
        
        print(f"Epoch {epoch+1} completed in {time.time() - start_time:.2f}s")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Perplexity: {val_ppl:.2f}")
        
        # Save metrics
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_perplexity": val_ppl
        }
        metrics_history.append(epoch_metrics)
        with open(metrics_file, 'w') as f:
            json.dump(metrics_history, f, indent=4)
        
        # Save epoch checkpoint (save unwrapped model state)
        model_to_save = model.module if hasattr(model, 'module') else model
        checkpoint_state = {
            'epoch': epoch + 1,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss
        }
        epoch_ckpt_path = os.path.join(checkpoint_dir, f"intent_former_epoch_{epoch+1}.pt")
        torch.save(checkpoint_state, epoch_ckpt_path)
        print(f"Saved checkpoint to {epoch_ckpt_path}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_state['best_val_loss'] = best_val_loss
            best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save(checkpoint_state, best_model_path)
            print(f"New best model saved to {best_model_path}")
            
    print("Training complete!")

if __name__ == "__main__":
    train()
