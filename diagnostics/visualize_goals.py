import os
import argparse
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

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

def main():
    parser = argparse.ArgumentParser(description="Visualize Latent Goal Space using PCA or t-SNE")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the trained IntentFormer checkpoint")
    parser.add_argument("--dataset", type=str, default="slimpajama", choices=["wikitext-2", "wikitext-103", "slimpajama"])
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples to visualize")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--n_layers", type=int, default=9)
    parser.add_argument("--method", type=str, default="pca", choices=["pca", "tsne"], help="Dimension reduction method")
    parser.add_argument("--n_clusters", type=int, default=5, help="Number of clusters to show semantic grouping")
    parser.add_argument("--output_file", type=str, default="checkpoints/goal_space_visualization.png", help="Path to save the plot image")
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
    dataloaders, _ = get_dataloaders(dataset_name=args.dataset, batch_size=args.batch_size, splits=["val"])
    val_loader = dataloaders["val"]
    
    # Extract goals
    predicted_goals_list = []
    target_goals_list = []
    total_extracted = 0
    
    print(f"Extracting goals for {args.num_samples} samples...")
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            for batch in val_loader:
                if total_extracted >= args.num_samples:
                    break
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                
                # Standard two-pass forward to get predicted_goal and target_goal
                logits, aux_outputs = model(input_ids)
                
                pred_g = aux_outputs["predicted_goal"] # (B, d_model)
                tgt_g = aux_outputs["target_goal"]     # (B, d_model)
                
                # Check for empty sequences or padding
                B = input_ids.size(0)
                for i in range(B):
                    if total_extracted >= args.num_samples:
                        break
                    
                    lbls = labels[i].cpu().numpy()
                    gt_tokens = list(lbls[lbls != -100])
                    # Only collect valid completion samples
                    if len(gt_tokens) > 5:
                        predicted_goals_list.append(pred_g[i].cpu().numpy())
                        target_goals_list.append(tgt_g[i].cpu().numpy())
                        total_extracted += 1
                        
    predicted_goals = np.array(predicted_goals_list) # (N, d_model)
    target_goals = np.array(target_goals_list)       # (N, d_model)
    
    print(f"Successfully extracted {total_extracted} samples.")
    
    # Fit clustering on targets to discover topics
    print(f"Clustering target goals into {args.n_clusters} clusters...")
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(target_goals)
    
    # Concatenate for joint dimension reduction (ensures they are projected to the same space fairly)
    combined = np.concatenate([target_goals, predicted_goals], axis=0) # (2*N, d_model)
    
    print(f"Running dimension reduction using {args.method.upper()}...")
    if args.method.lower() == "pca":
        reducer = PCA(n_components=2, random_state=42)
    else:
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, total_extracted // 3))
        
    combined_2d = reducer.fit_transform(combined)
    
    # Split back
    target_2d = combined_2d[:total_extracted]
    pred_2d = combined_2d[total_extracted:]
    
    # Plotting
    plt.figure(figsize=(10, 8), dpi=300)
    cmap = plt.get_cmap("tab10")
    
    # Draw connecting lines for each sample (showing target-prediction distance)
    for i in range(total_extracted):
        plt.plot(
            [target_2d[i, 0], pred_2d[i, 0]],
            [target_2d[i, 1], pred_2d[i, 1]],
            color="gray", linestyle="--", alpha=0.3, linewidth=0.8
        )
        
    # Draw scatter plots
    for c in range(args.n_clusters):
        idx = (cluster_labels == c)
        color = cmap(c)
        
        # Target dots
        plt.scatter(
            target_2d[idx, 0], target_2d[idx, 1],
            color=color, marker="o", s=60, alpha=0.8,
            label=f"Topic {c+1} (Target)" if i == 0 else ""
        )
        
        # Predicted stars
        plt.scatter(
            pred_2d[idx, 0], pred_2d[idx, 1],
            color=color, marker="*", s=100, alpha=0.8, edgecolors="black", linewidths=0.5,
            label=f"Topic {c+1} (Predicted)" if i == 0 else ""
        )
        
    # Create custom legend handles to avoid clutter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    
    legend_elements = [
        Line2D([0], [0], marker='o', color='gray', label='Target Goal (Completion)', markerfacecolor='gray', markersize=8, linestyle='None'),
        Line2D([0], [0], marker='*', color='black', label='Predicted Goal (Prompt)', markerfacecolor='gray', markersize=10, linestyle='None'),
        Line2D([0], [0], color='gray', linestyle='--', label='Projection Mapping Error', linewidth=1)
    ]
    
    # Add colored patches for clusters
    for c in range(args.n_clusters):
        legend_elements.append(Patch(facecolor=cmap(c), label=f"Semantic Topic Cluster {c+1}"))
        
    plt.legend(handles=legend_elements, loc="best", fontsize=14, framealpha=0.9)
    
    plt.title(f"IntentFormer Goal Space Alignment ({args.method.upper()})", fontsize=20, fontweight="bold", pad=15)
    plt.xlabel(f"{args.method.upper()} Dimension 1", fontsize=18)
    plt.ylabel(f"{args.method.upper()} Dimension 2", fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    plt.savefig(args.output_file, bbox_inches="tight")
    print(f"Plot saved successfully to {args.output_file}!")

if __name__ == "__main__":
    main()
