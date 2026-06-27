import torch
import torch.nn.functional as F
import os
import json
from tqdm import tqdm
from transformers import AutoTokenizer
from models.v2_intent_former import PlannerTargetEncoder

def precompute_targets(split="train", chunk_size=256, target_len=128, num_intents=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # CRITICAL: Seed for deterministic random encoder
    torch.manual_seed(42)
    
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # Load dataset
    data_dir = "./data"
    cache_path = os.path.join(data_dir, f"tokenized_{split}_tensor.pt")
    
    if not os.path.exists(cache_path):
        print(f"Error: {cache_path} does not exist. Please run train.py first to tokenize data.")
        return
        
    print(f"Loading {split} dataset...")
    encodings_tensor = torch.load(cache_path)
    
    num_chunks = len(encodings_tensor) // chunk_size
    print(f"Total chunks: {num_chunks}")
    
    # Initialize Target Encoder (same architecture as planner)
    encoder = PlannerTargetEncoder(vocab_size=tokenizer.vocab_size, d_model=256).to(device)
    encoder.eval()
    
    # Precompute targets
    horizon_size = target_len // num_intents
    
    # Pre-allocate large tensor for targets on CPU
    targets_tensor = torch.zeros((num_chunks, num_intents, 256), dtype=torch.float32)
    
    batch_size = 512
    
    print(f"Precomputing targets for {split}...")
    for start_idx in tqdm(range(0, num_chunks, batch_size)):
        end_idx = min(start_idx + batch_size, num_chunks)
        current_bs = end_idx - start_idx
        
        # Build batch of targets
        batch_targets = torch.zeros((current_bs, target_len), dtype=torch.long, device=device)
        for i, chunk_idx in enumerate(range(start_idx, end_idx)):
            idx_in_data = chunk_idx * chunk_size
            batch_targets[i] = encodings_tensor[idx_in_data + (chunk_size - target_len) : idx_in_data + chunk_size]
            
        # Extract horizons
        with torch.no_grad():
            batch_horizon_targets = []
            for k in range(num_intents):
                h_start = k * horizon_size
                h_end = (k + 1) * horizon_size
                
                horizon_tokens = batch_targets[:, h_start:h_end]
                semantic_target = encoder(horizon_tokens) # [batch, 256]
                
                # NORMALIZATION: L2 normalize the target so cosine loss behaves correctly
                semantic_target = F.layer_norm(semantic_target, semantic_target.shape[1:])
                semantic_target = F.normalize(semantic_target, p=2, dim=-1)
                
                batch_horizon_targets.append(semantic_target.unsqueeze(1))
                
            batch_horizon_targets = torch.cat(batch_horizon_targets, dim=1) # [batch, 4, 256]
            targets_tensor[start_idx:end_idx] = batch_horizon_targets.cpu()
            
    # Save
    out_path = os.path.join(data_dir, f"tokenized_{split}_targets.pt")
    print(f"Saving precomputed semantic targets to {out_path}")
    torch.save(targets_tensor, out_path)
    
    # Save metadata config
    config = {
        "seed": 42,
        "d_model": 256,
        "encoder_type": "PlannerTargetEncoder",
        "pooling": "mean_pool",
        "normalized": True,
        "chunk_size": chunk_size,
        "target_len": target_len,
        "num_intents": num_intents
    }
    config_path = os.path.join(data_dir, f"tokenized_{split}_targets_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

if __name__ == "__main__":
    precompute_targets("validation")
    precompute_targets("train")
