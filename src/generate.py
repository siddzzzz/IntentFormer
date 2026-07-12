import os
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken
from src.model import BaselineTransformer, IntentFormer

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sample_next_token(logits, temperature=0.7, top_k=50):
    """
    Applies temperature and top-k filtering to logits, and samples the next token.
    """
    # Scale logits by temperature
    if temperature > 0:
        logits = logits / temperature
    else:
        # Greedy decoding
        return torch.argmax(logits, dim=-1, keepdim=True)
        
    # Top-k filtering
    if top_k > 0:
        v, indices = torch.topk(logits, min(top_k, logits.size(-1)))
        # Fill all values not in top-k with -inf
        logits_fill = torch.full_like(logits, float('-inf'))
        logits_fill.scatter_(-1, indices, v)
        logits = logits_fill
        
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token

def apply_repetition_penalty(logits, generated_tokens, penalty=1.2):
    """
    Applies a robust subtractive repetition penalty to the logits of already generated tokens.
    """
    if penalty == 1.0 or not generated_tokens:
        return logits
        
    # Subtract a penalty proportional to the count of the token to suppress loops
    from collections import Counter
    counts = Counter(generated_tokens)
    
    for token, count in counts.items():
        logits[0, token] -= (penalty - 1.0) * 5.0 * count
            
    return logits

def generate_baseline(model, prompt_ids, max_gen_len, temperature, top_k, repetition_penalty, device):
    model.eval()
    generated = list(prompt_ids[0].cpu().numpy())
    input_ids = prompt_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_gen_len):
            # Baseline only supports seq_len size
            if input_ids.size(1) >= model.seq_len:
                break
                
            logits, _ = model(input_ids)
            next_token_logits = logits[:, -1, :] # Last token logits: (1, vocab_size)
            
            # Apply repetition penalty
            next_token_logits = apply_repetition_penalty(next_token_logits, generated, repetition_penalty)
            
            # Sample next token
            next_token = sample_next_token(next_token_logits, temperature, top_k)
            
            # Append next token
            input_ids = torch.cat([input_ids, next_token], dim=1)
            generated.append(next_token.item())
            
    return generated

def generate_intentformer(model, prompt_ids, max_gen_len, temperature, top_k, repetition_penalty, device):
    model.eval()
    orig_prompt_tokens = list(prompt_ids[0].cpu().numpy())
    
    # 1. Forward prompt only to get the predicted goal
    with torch.no_grad():
        # Ensure prompt is within prompt_len bounds
        if prompt_ids.size(1) > model.prompt_len:
            prompt_ids = prompt_ids[:, :model.prompt_len]
            orig_prompt_tokens = list(prompt_ids[0].cpu().numpy())
            predicted_goal = model.forward_prompt_only(prompt_ids)
        elif prompt_ids.size(1) < model.prompt_len:
            # Predict goal on unpadded prompt to avoid poisoning
            predicted_goal = model.forward_prompt_only(prompt_ids)
            # Left-pad with 50256 (end-of-text) up to prompt_len
            pad_len = model.prompt_len - prompt_ids.size(1)
            padding = torch.full((1, pad_len), 50256, dtype=torch.long, device=device)
            prompt_ids = torch.cat([padding, prompt_ids], dim=1)
        else:
            predicted_goal = model.forward_prompt_only(prompt_ids)
        
    input_ids = prompt_ids.clone()
    response_tokens = []
    
    with torch.no_grad():
        for step in range(max_gen_len):
            if input_ids.size(1) >= model.seq_len:
                break
                
            logits, _ = model(input_ids, goal=predicted_goal)
            next_token_logits = logits[:, -1, :]
            next_token_logits = apply_repetition_penalty(next_token_logits, response_tokens, repetition_penalty)
            next_token = sample_next_token(next_token_logits, temperature, top_k)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            response_tokens.append(next_token.item())
            
    return orig_prompt_tokens + response_tokens

def main():
    parser = argparse.ArgumentParser(description="Generate text using Baseline vs IntentFormer")
    parser.add_argument("--prompt", type=str, default="The future of artificial intelligence in scientific research is")
    parser.add_argument("--baseline_ckpt", type=str, default=None)
    parser.add_argument("--intentformer_ckpt", type=str, default=None)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    # Shape arguments
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--baseline_n_layers", type=int, default=None)
    parser.add_argument("--intentformer_n_layers", type=int, default=None)
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    def clean_state_dict(state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
            if k.startswith("module."):
                k = k[len("module."):]
            new_state_dict[k] = v
        return new_state_dict
        
    def safe_print(text):
        import sys
        try:
            print(text)
        except UnicodeEncodeError:
            encoding = sys.stdout.encoding or 'utf-8'
            print(text.encode(encoding, errors='replace').decode(encoding))
            
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    enc = tiktoken.get_encoding("gpt2")
    
    # Tokenize prompt
    prompt_tokens = enc.encode(args.prompt)
    print(f"Prompt: '{args.prompt}' (Length: {len(prompt_tokens)} tokens)")
    
    prompt_tensor = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    
    baseline_layers = args.baseline_n_layers if args.baseline_n_layers is not None else args.n_layers
    intentformer_layers = args.intentformer_n_layers if args.intentformer_n_layers is not None else args.n_layers

    # Load and generate Baseline
    if args.baseline_ckpt and os.path.exists(args.baseline_ckpt):
        print(f"\nLoading Baseline model from {args.baseline_ckpt}...")
        ckpt = torch.load(args.baseline_ckpt, map_location=device, weights_only=False)
        state_dict = clean_state_dict(ckpt["model_state_dict"])
        # Infer vocab size from embedding weights
        vocab_size = state_dict["wte.weight"].shape[0]
        
        baseline = BaselineTransformer(vocab_size=vocab_size, d_model=args.d_model, n_heads=args.n_heads, seq_len=256, n_layers=baseline_layers)
        baseline.load_state_dict(state_dict)
        baseline = baseline.to(device)
        
        print("Generating with Baseline Transformer...")
        baseline_tokens = generate_baseline(
            baseline, prompt_tensor, args.max_len, 
            args.temperature, args.top_k, args.repetition_penalty, device
        )
        baseline_text = enc.decode(baseline_tokens)
        print("-" * 50)
        print("BASELINE GENERATED TEXT:")
        safe_print(baseline_text)
        print("-" * 50)
    elif args.baseline_ckpt:
        print(f"Baseline checkpoint not found at {args.baseline_ckpt}, skipping baseline generation.")
        
    # Load and generate IntentFormer
    if args.intentformer_ckpt and os.path.exists(args.intentformer_ckpt):
        print(f"\nLoading IntentFormer model from {args.intentformer_ckpt}...")
        ckpt = torch.load(args.intentformer_ckpt, map_location=device, weights_only=False)
        state_dict = clean_state_dict(ckpt["model_state_dict"])
        vocab_size = state_dict["wte.weight"].shape[0]
        
        intentformer = IntentFormer(
            vocab_size=vocab_size, d_model=args.d_model, n_heads=args.n_heads, 
            seq_len=256, prompt_len=128, decay_horizon=128, n_layers=intentformer_layers
        )
        intentformer.load_state_dict(state_dict)
        intentformer = intentformer.to(device)
        
        print("Generating with IntentFormer...")
        intentformer_tokens = generate_intentformer(
            intentformer, prompt_tensor, args.max_len, 
            args.temperature, args.top_k, args.repetition_penalty, device
        )
        intentformer_text = enc.decode(intentformer_tokens)
        print("-" * 50)
        print("INTENTFORMER GENERATED TEXT:")
        safe_print(intentformer_text)
        print("-" * 50)
    elif args.intentformer_ckpt:
        print(f"IntentFormer checkpoint not found at {args.intentformer_ckpt}, skipping intentformer generation.")

if __name__ == "__main__":
    main()
