import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import tiktoken

from src.data import get_dataloaders
from src.model import IntentFormer
from diagnostics.ablation import generate_with_goal

def clean_state_dict(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k.startswith("module."):
            k = k[len("module."):]
        new_state_dict[k] = v
    return new_state_dict

def main():
    parser = argparse.ArgumentParser(description="Visualize Step-wise Goal Attention Decay Curves across Layers")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the trained IntentFormer checkpoint")
    parser.add_argument("--dataset", type=str, default="slimpajama", choices=["wikitext-2", "wikitext-103", "slimpajama"])
    parser.add_argument("--num_samples", type=int, default=32, help="Number of samples to average decay curves over")
    parser.add_argument("--max_gen_len", type=int, default=128, help="Generation sequence length")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--n_layers", type=int, default=9)
    parser.add_argument("--output_file", type=str, default="checkpoints/goal_attention_decay.png", help="Path to save the plot image")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(args.ckpt):
        print(f"Error: Checkpoint not found at {args.ckpt}")
        return
        
    # Load model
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
    
    # Load Dataloader
    print(f"Preparing validation dataloader for {args.dataset}...")
    dataloaders, _ = get_dataloaders(dataset_name=args.dataset, batch_size=1, splits=["val"])
    val_loader = dataloaders["val"]
    
    enc = tiktoken.get_encoding("gpt2")
    
    # Collect goal attention profiles
    # Shape: (num_samples, max_gen_len, n_layers)
    all_profiles = []
    total_processed = 0
    
    print(f"Running generation and tracking attention for {args.num_samples} samples...")
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            for batch in val_loader:
                if total_processed >= args.num_samples:
                    break
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                
                # Verify valid labels
                lbls = labels[0].cpu().numpy()
                gt_tokens = list(lbls[lbls != -100])
                if len(gt_tokens) <= 5:
                    continue
                
                prompt_ids = input_ids[:, :model.prompt_len]
                
                # Predict goal
                predicted_goal = model.forward_prompt_only(prompt_ids)
                
                # Run generation with tracking
                _, goal_attentions = generate_with_goal(
                    model=model,
                    prompt_ids=prompt_ids,
                    goal=predicted_goal,
                    max_gen_len=args.max_gen_len,
                    device=device
                )
                
                # goal_attentions shape: (actual_gen_len, n_layers)
                actual_len = len(goal_attentions)
                if actual_len < args.max_gen_len:
                    # Pad profile with zeros if it ended early
                    padding = [[0.0] * args.n_layers] * (args.max_gen_len - actual_len)
                    goal_attentions.extend(padding)
                elif actual_len > args.max_gen_len:
                    goal_attentions = goal_attentions[:args.max_gen_len]
                    
                all_profiles.append(goal_attentions)
                total_processed += 1
                if total_processed % 5 == 0 or total_processed == args.num_samples:
                    print(f"Processed {total_processed}/{args.num_samples} samples...")
                
    # Convert to numpy array of shape (N, max_gen_len, n_layers)
    profiles = np.array(all_profiles)
    # Average across samples: shape (max_gen_len, n_layers)
    mean_profile = profiles.mean(axis=0)
    
    # Plotting
    plt.figure(figsize=(10, 6), dpi=300)
    steps = np.arange(args.max_gen_len)
    
    # Use a distinct colormap for layers
    cmap = plt.get_cmap("viridis")
    
    for layer in range(args.n_layers):
        plt.plot(
            steps, mean_profile[:, layer],
            color=cmap(layer / (args.n_layers - 1)),
            label=f"Layer {layer+1}",
            linewidth=2,
            alpha=0.8
        )
        
    if not args.output_file.endswith(".pdf"):
        plt.title("Step-wise Goal Attention Allocation across Layers", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Generation Step (t)", fontsize=11)
    plt.ylabel("Mean Goal Attention Weight (alpha_goal)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", ncol=2, fontsize=9)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    plt.savefig(args.output_file, bbox_inches="tight")
    print(f"Plot saved successfully to {args.output_file}!")

if __name__ == "__main__":
    main()
