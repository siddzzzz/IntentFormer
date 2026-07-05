import os
import json
import math
import argparse
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import tiktoken
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

from src.data import get_dataloaders
from src.model import BaselineTransformer, IntentFormer
from src.generate import generate_baseline, generate_intentformer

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
    text = enc.decode(tokens)
    sentences_raw = [s.strip() for s in text.replace('!', '.').replace('?', '.').split('.') if s.strip()]
    if len(sentences_raw) < 2:
        return 0.0
    sentences_tokenized = [enc.encode(s) for s in sentences_raw]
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
    if not gen_tokens or not gt_tokens:
        return 0.0
    model.eval()
    with torch.no_grad():
        wte = getattr(model, "wte", None)
        if wte is None:
            return 0.0
        gen_t = torch.tensor([gen_tokens], dtype=torch.long, device=device)
        gt_t = torch.tensor([gt_tokens], dtype=torch.long, device=device)
        emb_gen = wte(gen_t).mean(dim=1)
        emb_gt = wte(gt_t).mean(dim=1)
        sim = F.cosine_similarity(emb_gen, emb_gt, dim=-1).item()
    return sim

def evaluate_val_perplexity(model, dataloader, model_type, device, num_batches=32):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    with torch.no_grad():
        for batch in dataloader:
            if total_batches >= num_batches:
                break
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            if model_type == "intentformer":
                logits, _ = model(input_ids)
            else:
                logits, _ = model(input_ids)
                
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += loss.item()
            total_batches += 1
            
    avg_loss = total_loss / total_batches
    perplexity = math.exp(min(avg_loss, 100))
    return avg_loss, perplexity

def evaluate_model(model, dataloader, enc, args, model_type, device, prompts_tensors, gts_tokens, sbert_model, scorer):
    print(f"\n--- Evaluating {model_type.upper()} ---")
    print("Evaluating validation perplexities (over 32 batches)...")
    loss, ppl = evaluate_val_perplexity(model, dataloader, model_type, device, num_batches=32)
    
    print(f"Running generation checks on {len(prompts_tensors)} validation samples...")
    metrics = {
        "distinct_2": [], "self_bleu": [], "entropy": [], 
        "semantic_alignment_wte": [], "sbert_similarity": [], "rouge_l": []
    }
    
    for i in range(len(prompts_tensors)):
        prompt_tensor = prompts_tensors[i]
        gt_tokens = gts_tokens[i]
        
        if model_type == "intentformer":
            gen = generate_intentformer(
                model, prompt_tensor, args.max_gen_len, 
                temperature=0.7, top_k=50, repetition_penalty=1.2, device=device
            )
        else:
            gen = generate_baseline(
                model, prompt_tensor, args.max_gen_len, 
                temperature=0.7, top_k=50, repetition_penalty=1.2, device=device
            )
            
        gen_response = gen[prompt_tensor.size(1):]
        
        metrics["distinct_2"].append(calculate_distinct_n(gen_response, n=2))
        metrics["self_bleu"].append(calculate_self_bleu(gen_response, enc, n=2))
        metrics["entropy"].append(calculate_entropy(gen_response))
        metrics["semantic_alignment_wte"].append(
            calculate_semantic_alignment(model, gen_response, gt_tokens, device)
        )
        
        # New Advanced Metrics
        gen_text = enc.decode(gen_response).strip()
        gt_text = enc.decode(gt_tokens).strip()
        
        if gen_text and gt_text:
            rouge_score = scorer.score(gt_text, gen_text)['rougeL'].fmeasure
            metrics["rouge_l"].append(rouge_score)
            
            with torch.no_grad():
                # run on CPU to avoid VRAM overload
                emb_gen = sbert_model.encode(gen_text, convert_to_tensor=True, device='cpu', show_progress_bar=False)
                emb_gt = sbert_model.encode(gt_text, convert_to_tensor=True, device='cpu', show_progress_bar=False)
                sbert_sim = F.cosine_similarity(emb_gen.unsqueeze(0), emb_gt.unsqueeze(0)).item()
                metrics["sbert_similarity"].append(sbert_sim)
        else:
            metrics["rouge_l"].append(0.0)
            metrics["sbert_similarity"].append(0.0)
            
        if (i + 1) % 5 == 0 or (i + 1) == len(prompts_tensors):
            print(f"Processed {i + 1}/{len(prompts_tensors)} samples...")
            
    return {
        "val_loss": loss,
        "val_perplexity": ppl,
        "distinct_2": float(np.mean(metrics["distinct_2"])),
        "self_bleu": float(np.mean(metrics["self_bleu"])),
        "entropy": float(np.mean(metrics["entropy"])),
        "semantic_alignment_wte": float(np.mean(metrics["semantic_alignment_wte"])),
        "sbert_similarity": float(np.mean(metrics["sbert_similarity"])),
        "rouge_l": float(np.mean(metrics["rouge_l"]))
    }

def main():
    parser = argparse.ArgumentParser(description="Evaluate Baseline Transformer vs IntentFormer")
    parser.add_argument("--baseline_ckpt", type=str, default="checkpoints/baseline_/best.pt")
    parser.add_argument("--intentformer_ckpt", type=str, default="checkpoints/intentformer/best.pt")
    parser.add_argument("--dataset", type=str, default="wikitext-103", choices=["wikitext-2", "wikitext-103"])
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--max_gen_len", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_file", type=str, default="checkpoints/baseline_vs_intentformer.json")
    
    # Model scaling arguments to match trained checkpoints
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--project_goal_once", action="store_true")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading external evaluation models (SBERT and ROUGE)...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    enc = tiktoken.get_encoding("gpt2")
    
    # Load Dataloader
    print(f"Preparing validation dataloader for {args.dataset}...")
    dataloaders, _ = get_dataloaders(dataset_name=args.dataset, batch_size=args.batch_size, splits=["val"])
    val_loader = dataloaders["val"]
    
    if not os.path.exists(args.baseline_ckpt) or not os.path.exists(args.intentformer_ckpt):
        print(f"Error: Make sure both {args.baseline_ckpt} and {args.intentformer_ckpt} checkpoints exist.")
        return
        
    # Gather prompts first so both models evaluate on exactly the same data
    prompts_tensors = []
    gts_tokens = []
    total_collected = 0
    prompt_len = 128
    
    with torch.no_grad():
        for batch in val_loader:
            if total_collected >= args.num_samples:
                break
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            B = input_ids.size(0)
            
            for i in range(B):
                lbls = labels[i].cpu().numpy()
                gt_tokens = list(lbls[lbls != -100])
                if len(gt_tokens) > 5:
                    prompts_tensors.append(input_ids[i:i+1, :prompt_len])
                    gts_tokens.append(gt_tokens)
                    total_collected += 1
                if total_collected >= args.num_samples:
                    break
                    
    # ================== BASELINE EVALUATION ==================
    print("Loading Baseline model...")
    ckpt_b = torch.load(args.baseline_ckpt, map_location=device, weights_only=False)
    vocab_size_b = ckpt_b["model_state_dict"]["wte.weight"].shape[0]
    baseline = BaselineTransformer(
        vocab_size=vocab_size_b, d_model=args.d_model, n_heads=args.n_heads, 
        seq_len=256, n_layers=args.n_layers
    ).to(device)
    baseline.load_state_dict(ckpt_b["model_state_dict"])
    
    summary = {}
    summary["baseline"] = evaluate_model(baseline, val_loader, enc, args, "baseline", device, prompts_tensors, gts_tokens, sbert_model, scorer)
    
    # Delete Baseline to free VRAM completely
    del baseline
    del ckpt_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # ================== INTENTFORMER EVALUATION ==================
    print("\nLoading IntentFormer model...")
    ckpt_i = torch.load(args.intentformer_ckpt, map_location=device, weights_only=False)
    vocab_size_i = ckpt_i["model_state_dict"]["wte.weight"].shape[0]
    intentformer = IntentFormer(
        vocab_size=vocab_size_i, d_model=args.d_model, n_heads=args.n_heads, 
        seq_len=256, prompt_len=128, decay_horizon=128, n_layers=args.n_layers,
        project_goal_once=args.project_goal_once
    ).to(device)
    intentformer.load_state_dict(ckpt_i["model_state_dict"])
    
    summary["intentformer"] = evaluate_model(intentformer, val_loader, enc, args, "intentformer", device, prompts_tensors, gts_tokens, sbert_model, scorer)
    
    # Clean up
    del intentformer
    del ckpt_i
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save and Print Results
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\nSaved detailed comparison to {args.output_file}")
    
    print("\n" + "=" * 90)
    print(f"{'Metric':<28} | {'Baseline Model':<25} | {'IntentFormer Model':<25}")
    print("-" * 90)
    print(f"{'Val Loss (Response)':<28} | {summary['baseline']['val_loss']:<25.4f} | {summary['intentformer']['val_loss']:<25.4f}")
    print(f"{'Val Perplexity (PPL)':<28} | {summary['baseline']['val_perplexity']:<25.2f} | {summary['intentformer']['val_perplexity']:<25.2f}")
    print(f"{'Distinct-2 (Diversity)':<28} | {summary['baseline']['distinct_2']:<25.4f} | {summary['intentformer']['distinct_2']:<25.4f}")
    print(f"{'Self-BLEU-2 (Repetition)':<28} | {summary['baseline']['self_bleu']:<25.4f} | {summary['intentformer']['self_bleu']:<25.4f}")
    print(f"{'Shannon Entropy':<28} | {summary['baseline']['entropy']:<25.3f} | {summary['intentformer']['entropy']:<25.3f}")
    print(f"{'Naive WTE Semantic Sim':<28} | {summary['baseline']['semantic_alignment_wte']:<25.4f} | {summary['intentformer']['semantic_alignment_wte']:<25.4f}")
    print(f"{'SBERT Semantic Sim':<28} | {summary['baseline']['sbert_similarity']:<25.4f} | {summary['intentformer']['sbert_similarity']:<25.4f}")
    print(f"{'ROUGE-L Score (Overlap)':<28} | {summary['baseline']['rouge_l']:<25.4f} | {summary['intentformer']['rouge_l']:<25.4f}")
    print("=" * 90)

if __name__ == "__main__":
    main()
