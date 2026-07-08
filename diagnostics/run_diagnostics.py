import os
import json
import math
import argparse
from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
import tiktoken
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from src.data import get_dataloaders
from src.model import IntentFormer
from diagnostics.ablation import run_ablation_generation

def calculate_distinct_n(tokens, n=2):
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)

def calculate_entropy(tokens):
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = len(tokens)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy

def calculate_self_bleu(tokens, enc, n=2):
    """
    Computes Self-BLEU-2 by treating sentences in the generated text as candidate/references.
    Higher Self-BLEU indicates more repetition across sentences.
    """
    text = enc.decode(tokens)
    # Split into sentences based on common punctuation
    sentences_raw = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]
    
    if len(sentences_raw) < 2:
        return 0.0
        
    sentences_tokenized = [enc.encode(s) for s in sentences_raw]
    # Filter out very short sentences
    sentences_tokenized = [s for s in sentences_tokenized if len(s) >= 3]
    
    if len(sentences_tokenized) < 2:
        return 0.0
        
    weights = (0.5, 0.5) if n == 2 else (0.33, 0.33, 0.33)
    chencherry = SmoothingFunction()
    
    bleu_scores = []
    for i, candidate in enumerate(sentences_tokenized):
        references = [s for j, s in enumerate(sentences_tokenized) if j != i]
        score = sentence_bleu(references, candidate, weights=weights, smoothing_function=chencherry.method1)
        bleu_scores.append(score)
        
    return np.mean(bleu_scores)

def calculate_semantic_alignment(model, gen_tokens, gt_tokens, device):
    """
    Computes cosine similarity between mean-pooled embeddings of generated and ground-truth tokens.
    """
    if not gen_tokens or not gt_tokens:
        return 0.0
    model.eval()
    with torch.no_grad():
        gen_t = torch.tensor([gen_tokens], dtype=torch.long, device=device)
        gt_t = torch.tensor([gt_tokens], dtype=torch.long, device=device)
        
        # Extract embeddings
        emb_gen = model.wte(gen_t).mean(dim=1) # (1, d_model)
        emb_gt = model.wte(gt_t).mean(dim=1)   # (1, d_model)
        
        sim = F.cosine_similarity(emb_gen, emb_gt, dim=-1).item()
    return sim

def evaluate_perplexity_ablation(model, dataloader, device, num_batches=32):
    """
    Evaluates loss and perplexity on validation batches under all 5 ablation settings.
    """
    model.eval()
    conditions = ["normal", "zero", "random", "shuffled", "noisy"]
    total_loss = {cond: 0.0 for cond in conditions}
    total_batches = 0
    
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    
    with torch.no_grad():
        for batch in dataloader:
            if total_batches >= num_batches:
                break
                
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            B = input_ids.size(0)
            
            # Predict normal goals
            prompt_ids = input_ids[:, :model.prompt_len]
            g_normal = model.forward_prompt_only(prompt_ids)
            
            # 2. Zero Goal
            g_zero = torch.zeros_like(g_normal)
            
            # 3. Random Goal (scaled to matching norm)
            v_rand = torch.randn_like(g_normal)
            g_rand = torch.zeros_like(g_normal)
            for i in range(B):
                g_rand[i] = (v_rand[i] / torch.norm(v_rand[i], p=2)) * torch.norm(g_normal[i], p=2)
                
            # 4. Shuffled Goal (cyclically shift batch goals)
            g_shuffled = torch.roll(g_normal, shifts=1, dims=0)
            
            # 5. Noisy Goal (Normal + 10% L2 perturbation)
            g_noisy = torch.zeros_like(g_normal)
            for i in range(B):
                noise = torch.randn_like(g_normal[i])
                noise = (noise / torch.norm(noise, p=2)) * (0.1 * torch.norm(g_normal[i], p=2).item())
                g_noisy[i] = g_normal[i] + noise
                
            # Forward and compute loss for each condition
            for cond, g in zip(conditions, [g_normal, g_zero, g_rand, g_shuffled, g_noisy]):
                logits, _ = model.forward_with_goal(input_ids, g)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                total_loss[cond] += loss.item()
                
            total_batches += 1
            
    results = {}
    for cond in conditions:
        avg_loss = total_loss[cond] / total_batches
        results[cond] = {
            "loss": avg_loss,
            "perplexity": math.exp(min(avg_loss, 100))
        }
    return results

def aggregate_ablation_diagnostics(model, dataloader, enc, num_samples=32, max_gen_len=128, device="cpu"):
    """
    Runs the ablation study over multiple samples and aggregates diagnostic metrics.
    """
    print(f"Running diagnostics on {num_samples} validation samples (max_gen_len={max_gen_len})...")
    
    conditions = ["normal", "zero", "random", "shuffled", "noisy"]
    metrics_summary = {
        cond: {
            "distinct_1": [],
            "distinct_2": [],
            "distinct_3": [],
            "entropy": [],
            "self_bleu": [],
            "semantic_alignment": [],
            "goal_attn_mean": [],
            "goal_attn_last_layer_mean": []
        } for cond in conditions
    }
    
    total_processed = 0
    
    # We gather batches to extract cross-prompt goals
    all_batches_prompts = []
    all_batches_gts = []
    all_batches_goals = []
    
    # Pass 1: Extract all normal predicted goals from a set of batches to prepare shuffling
    with torch.no_grad():
        for batch in dataloader:
            if total_processed >= num_samples:
                break
                
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            B = input_ids.size(0)
            
            # Predict normal goals for this batch
            prompt_ids = input_ids[:, :model.prompt_len]
            g_normals = model.forward_prompt_only(prompt_ids) # (B, d_model)
            
            for i in range(B):
                if total_processed >= num_samples:
                    break
                # Extract ground-truth response tokens (where labels are not -100)
                lbls = labels[i].cpu().numpy()
                gt_tokens = list(lbls[lbls != -100])
                
                # Check if ground truth response is non-empty
                if len(gt_tokens) > 5:
                    all_batches_prompts.append(input_ids[i:i+1, :model.prompt_len])
                    all_batches_gts.append(gt_tokens)
                    all_batches_goals.append(g_normals[i:i+1])
                    total_processed += 1
                
    # We now have a list of prompts, ground truths, and predicted goals.
    # Let's evaluate each prompt under all 5 conditions.
    for i in range(total_processed):
        prompt_ids = all_batches_prompts[i]
        gt_tokens = all_batches_gts[i]
        
        # Get shuffled goal (from cyclic shift)
        other_goal = all_batches_goals[(i + 1) % total_processed]
        
        # Run generation
        results, g_normal = run_ablation_generation(
            model=model,
            prompt_ids=prompt_ids,
            other_goal=other_goal,
            max_gen_len=max_gen_len,
            temperature=0.7,
            top_k=50,
            repetition_penalty=1.2,
            device=device
        )
        
        # Compute metrics for each condition
        for cond in conditions:
            gen_tokens, attn_stats = results[cond] # attn_stats: step -> layer_weights
            
            # Distinct-N
            metrics_summary[cond]["distinct_1"].append(calculate_distinct_n(gen_tokens, n=1))
            metrics_summary[cond]["distinct_2"].append(calculate_distinct_n(gen_tokens, n=2))
            metrics_summary[cond]["distinct_3"].append(calculate_distinct_n(gen_tokens, n=3))
            
            # Entropy
            metrics_summary[cond]["entropy"].append(calculate_entropy(gen_tokens))
            
            # Self-BLEU
            metrics_summary[cond]["self_bleu"].append(calculate_self_bleu(gen_tokens, enc, n=2))
            
            # Semantic Alignment
            metrics_summary[cond]["semantic_alignment"].append(
                calculate_semantic_alignment(model, gen_tokens, gt_tokens, device)
            )
            
            # Goal Attention Allocation
            if attn_stats:
                # attn_stats is a list (length max_gen_len) of lists (length n_layers)
                avg_attn = np.mean(attn_stats) # overall mean
                # last layer mean
                last_layer_attn = np.mean([step_layer[-1] for step_layer in attn_stats])
                metrics_summary[cond]["goal_attn_mean"].append(avg_attn)
                metrics_summary[cond]["goal_attn_last_layer_mean"].append(last_layer_attn)
            else:
                metrics_summary[cond]["goal_attn_mean"].append(0.0)
                metrics_summary[cond]["goal_attn_last_layer_mean"].append(0.0)
                
        if (i + 1) % 5 == 0 or (i + 1) == total_processed:
            print(f"Processed {i + 1}/{total_processed} samples...")
            
    # Compute mean for each metric
    aggregated_results = {}
    for cond in conditions:
        aggregated_results[cond] = {}
        for metric_name, values in metrics_summary[cond].items():
            aggregated_results[cond][metric_name] = float(np.mean(values))
            
    return aggregated_results

def main():
    parser = argparse.ArgumentParser(description="Run Diagnostics & Ablation Study on IntentFormer")
    parser.add_argument("--ckpt", type=str, default="checkpoints/intentformer/best.pt")
    parser.add_argument("--dataset", type=str, default="wikitext-103", choices=["wikitext-2", "wikitext-103", "slimpajama"])
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--max_gen_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_file", type=str, default="checkpoints/diagnostics_ablation_results.json")
    # Shape arguments
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(args.ckpt):
        print(f"Error: Trained checkpoint not found at {args.ckpt}. Please train a model first.")
        return
        
    def clean_state_dict(state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
            if k.startswith("module."):
                k = k[len("module."):]
            new_state_dict[k] = v
        return new_state_dict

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
    
    enc = tiktoken.get_encoding("gpt2")
    
    print(f"Preparing validation dataloader for {args.dataset}...")
    dataloaders, _ = get_dataloaders(dataset_name=args.dataset, batch_size=args.batch_size, splits=["val"])
    val_loader = dataloaders["val"]
    
    # Run evaluations inside autocast context to prevent local GPU VRAM Out Of Memory
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            # Run ablation metrics aggregation
            results = aggregate_ablation_diagnostics(
                model=model, 
                dataloader=val_loader, 
                enc=enc, 
                num_samples=args.num_samples, 
                max_gen_len=args.max_gen_len,
                device=device
            )
            
            # Run perplexity diagnostics
            print("Evaluating perplexity under different goal configurations...")
            ppl_results = evaluate_perplexity_ablation(model, val_loader, device)
            
    # Merge perplexity metrics into results
    for cond in ["normal", "zero", "random", "shuffled", "noisy"]:
        results[cond]["val_loss_lm"] = ppl_results[cond]["loss"]
        results[cond]["val_perplexity"] = ppl_results[cond]["perplexity"]
        
    # Save results to JSON file
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved detailed diagnostics results to {args.output_file}")
    
    # Print a beautiful comparison table
    print("\n" + "=" * 120)
    print(f"{'Goal Configuration':<18} | {'Distinct-2':<10} | {'Self-BLEU':<9} | {'Entropy':<7} | {'Semantic Sim':<12} | {'Goal Attn':<9} | {'Val Loss':<8} | {'Val PPL':<8}")
    print("-" * 120)
    for cond in ["normal", "zero", "random", "shuffled", "noisy"]:
        r = results[cond]
        print(f"{cond.upper():<18} | {r['distinct_2']:.4f}     | {r['self_bleu']:.4f}   | {r['entropy']:.3f}   | {r['semantic_alignment']:.4f}       | {r['goal_attn_mean']:.4f}    | {r['val_loss_lm']:.4f}   | {r['val_perplexity']:.2f}")
    print("=" * 120)

if __name__ == "__main__":
    main()
