import os
import argparse
import math
import torch
import torch.nn.functional as F
import numpy as np

from src.data import get_dataloaders
from src.model import IntentFormer

def clean_state_dict(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k.startswith("module."):
            k = k[len("module."):]
        new_state_dict[k] = v
    return new_state_dict

def calculate_semantic_alignment(model, gen_tokens, gt_tokens, device):
    if not gen_tokens or not gt_tokens:
        return 0.0
    model.eval()
    with torch.no_grad():
        gen_t = torch.tensor([gen_tokens], dtype=torch.long, device=device)
        gt_t = torch.tensor([gt_tokens], dtype=torch.long, device=device)
        emb_gen = model.wte(gen_t).mean(dim=1)
        emb_gt = model.wte(gt_t).mean(dim=1)
        sim = F.cosine_similarity(emb_gen, emb_gt, dim=-1).item()
    return sim

def sample_next_token(logits, temperature=0.7, top_k=50):
    if temperature > 0:
        logits = logits / temperature
    else:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k > 0:
        v, indices = torch.topk(logits, min(top_k, logits.size(-1)))
        logits_fill = torch.full_like(logits, float('-inf'))
        logits_fill.scatter_(-1, indices, v)
        logits = logits_fill
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

def generate_text_variable_prompt(model, prompt_ids, max_len=128, device="cpu"):
    model.eval()
    input_ids = prompt_ids.clone()
    response_tokens = []
    
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            # Predict the goal from the variable-length prompt
            predicted_goal = model.forward_prompt_only(prompt_ids)
            
            for step in range(max_len):
                if input_ids.size(1) >= model.seq_len:
                    break
                logits, _ = model(input_ids, goal=predicted_goal)
                next_token_logits = logits[:, -1, :].clone().detach()
                del logits
                next_token = sample_next_token(next_token_logits, temperature=0.7, top_k=50)
                del next_token_logits
                input_ids = torch.cat([input_ids, next_token], dim=1)
                response_tokens.append(next_token.item())
            
    return response_tokens

def main():
    parser = argparse.ArgumentParser(description="Evaluate IntentFormer Sensitivity to Prompt Lengths")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="slimpajama", choices=["wikitext-2", "wikitext-103", "slimpajama"])
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--n_layers", type=int, default=9)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(args.ckpt):
        print(f"Error: Checkpoint not found at {args.ckpt}")
        return
        
    print(f"Loading IntentFormer model from {args.ckpt}...")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state_dict = clean_state_dict(ckpt["model_state_dict"])
    vocab_size = state_dict["wte.weight"].shape[0]
    
    model = IntentFormer(
        vocab_size=vocab_size, d_model=args.d_model, n_heads=args.n_heads, 
        seq_len=256, prompt_len=128, decay_horizon=128, n_layers=args.n_layers
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    print(f"Preparing validation dataloader for {args.dataset}...")
    dataloaders, _ = get_dataloaders(dataset_name=args.dataset, batch_size=args.batch_size, splits=["val"])
    val_loader = dataloaders["val"]
    
    prompt_lengths = [16, 32, 64, 128]
    results = {}
    
    batches = []
    for b in val_loader:
        if len(batches) * args.batch_size >= args.num_samples:
            break
        batches.append(b)
        
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    
    for p_len in prompt_lengths:
        print(f"\nEvaluating prompt length: {p_len}...")
        total_loss = 0.0
        total_tokens = 0
        total_sim = []
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                # 1. Evaluate perplexity on the response region
                for batch in batches:
                    input_ids = batch["input_ids"].to(device)
                    # Create custom labels matching this prompt length
                    # Everything up to p_len is masked (labels = -100), response tokens are active
                    labels = input_ids.clone()
                    labels[:, :p_len] = -100
                    
                    # Forward pass
                    logits, _ = model(input_ids, prompt_len=p_len)
                    
                    loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    total_loss += loss.item() * (labels != -100).sum().item()
                    total_tokens += (labels != -100).sum().item()
                    
                    del logits, input_ids, labels
                    
                avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
                ppl = math.exp(min(avg_loss, 100))
                
                # 2. Evaluate Semantic Alignment
                processed = 0
                for batch in batches:
                    input_ids = batch["input_ids"].to(device)
                    B = input_ids.size(0)
                    for i in range(B):
                        if processed >= args.num_samples:
                            break
                        
                        prompt_ids = input_ids[i:i+1, :p_len]
                        gt_tokens = input_ids[i, p_len:].cpu().numpy().tolist()
                        
                        if len(gt_tokens) <= 5:
                            continue
                            
                        gen_tokens = generate_text_variable_prompt(
                            model, prompt_ids, max_len=len(gt_tokens), device=device
                        )
                        
                        sim = calculate_semantic_alignment(model, gen_tokens, gt_tokens, device)
                        total_sim.append(sim)
                        processed += 1
                        
        results[p_len] = {
            "loss": avg_loss,
            "perplexity": ppl,
            "semantic_sim": np.mean(total_sim) if total_sim else 0.0
        }
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
    print("\n" + "=" * 80)
    print(f"{'Prompt Length':<15} | {'Response Loss':<15} | {'Response PPL':<15} | {'Semantic Sim':<15}")
    print("-" * 80)
    for p_len in prompt_lengths:
        r = results[p_len]
        print(f"{p_len:<15} | {r['loss']:.4f}          | {r['perplexity']:.2f}          | {r['semantic_sim']:.4f}")
    print("=" * 80)

if __name__ == "__main__":
    main()
