import torch
import torch.nn as nn
from models.intent_former import IntentFormer
from dataset import get_dataloader
import math
import argparse

def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    batch_size = 32
    context_len = 128
    target_len = 128
    
    val_loader, vocab_size = get_dataloader(split="validation", batch_size=batch_size, 
                                            context_len=context_len, target_len=target_len)
    
    model = IntentFormer(
        vocab_size=vocab_size, 
        d_model=256, 
        num_intents=4, 
        planner_layers=2, 
        decoder_layers=4, 
        num_heads=8, 
        d_ff=1024
    ).to(device)
    
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint from {args.checkpoint}")
        
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for evaluation!")
        model = nn.DataParallel(model)
    
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    # Trackers
    total_normal_loss = 0
    total_shuffled_loss = 0
    total_ablated_loss = 0
    
    intent_tensors = []
    total_attn_weights = None
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            context = batch['context'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            labels = batch['labels'].to(device)
            
            # 1. Normal Forward Pass
            logits, intents, attn_weights = model(context, decoder_input)
            normal_loss = criterion(logits.view(-1, vocab_size), labels.view(-1))
            total_normal_loss += normal_loss.item()
            
            # Store intents to check variance
            intent_tensors.append(intents.cpu())
            
            # Aggregate attention weights (attn_weights is list of [batch, target_len, num_intents])
            avg_weights = torch.stack([w.mean(dim=(0, 1)).cpu() for w in attn_weights])
            if total_attn_weights is None:
                total_attn_weights = avg_weights
            else:
                total_attn_weights += avg_weights
            
            # 2. Sequence-Level Shuffle Test
            # Shuffle the intents across the batch to test if they are sequence-specific
            shuffled_intents = intents[torch.randperm(intents.size(0)), :, :]
            logits_shuffled, _, _ = model(context, decoder_input, override_intents=shuffled_intents)
            shuffled_loss = criterion(logits_shuffled.view(-1, vocab_size), labels.view(-1))
            total_shuffled_loss += shuffled_loss.item()
            
            # 3. Ablation Test
            # Zero out the intents
            zero_intents = torch.zeros_like(intents)
            logits_ablated, _, _ = model(context, decoder_input, override_intents=zero_intents)
            ablated_loss = criterion(logits_ablated.view(-1, vocab_size), labels.view(-1))
            total_ablated_loss += ablated_loss.item()
            
    num_batches = len(val_loader)
    avg_normal_loss = total_normal_loss / num_batches
    avg_shuffled_loss = total_shuffled_loss / num_batches
    avg_ablated_loss = total_ablated_loss / num_batches
    
    print("\n=== Evaluation Results ===")
    print(f"Normal Perplexity:   {math.exp(avg_normal_loss):.2f}")
    print(f"Shuffled Perplexity: {math.exp(avg_shuffled_loss):.2f}")
    print(f"Ablated Perplexity:  {math.exp(avg_ablated_loss):.2f}")
    
    # Check intent variance
    all_intents = torch.cat(intent_tensors, dim=0) # [num_batches * batch_size, 4, 256]
    variance = torch.var(all_intents, dim=0).mean().item()
    print(f"\nIntent Token Variance (mean across batch): {variance:.4f}")
    if variance < 1e-4:
        print("WARNING: Intent tokens have very low variance, indicating they might be ignoring the context.")
    else:
        print("SUCCESS: Intent tokens vary depending on the context.")
        
    # Check shuffle success criteria
    if avg_shuffled_loss > avg_normal_loss * 1.05: # At least 5% increase in loss
        print("\nSUCCESS: Shuffling intents significantly hurts perplexity!")
    else:
        print("\nFAILURE: Shuffling intents does not significantly hurt perplexity. The decoder might not be using sequence-specific intent information.")
        
    print("\nDecoder Cross-Attention to Intents (Average per Layer):")
    total_attn_weights /= num_batches
    for i in range(total_attn_weights.size(0)):
        weights = total_attn_weights[i].tolist()
        weights_str = ", ".join([f"Intent {j}: {w:.4f}" for j, w in enumerate(weights)])
        print(f"Layer {i+1}: {weights_str}")


if __name__ == "__main__":
    evaluate()
