import os
import argparse
import numpy as np
import tiktoken
from datasets import load_dataset

def prepare_split(dataset_name, split, output_path, target_tokens, enc):
    print(f"\n--- Preparing {split} split (Target: {target_tokens:,} tokens) ---")
    
    # Load streaming dataset
    # Some datasets map validation to 'validation' and some to 'val'. HF is usually 'validation'
    hf_split = "validation" if split == "val" else split
    try:
        dataset = load_dataset(dataset_name, split=hf_split, streaming=True)
    except Exception as e:
        print(f"Failed to load split '{hf_split}' from '{dataset_name}': {e}")
        # Try fallback names
        fallback_split = "val" if split == "val" else split
        print(f"Trying fallback split '{fallback_split}'...")
        dataset = load_dataset(dataset_name, split=fallback_split, streaming=True)

    # Determine chunk size to write to disk iteratively (e.g. 1M tokens)
    chunk_size = 1000000
    token_accumulator = []
    total_written = 0
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # We will open the file in append binary mode
    with open(output_path, "wb") as f:
        for idx, item in enumerate(dataset):
            if total_written >= target_tokens:
                break
                
            text = item.get("text", "")
            if not text:
                continue
                
            tokens = enc.encode(text + "\n")
            token_accumulator.extend(tokens)
            
            # Write chunk to disk if full
            while len(token_accumulator) >= chunk_size:
                chunk = token_accumulator[:chunk_size]
                token_accumulator = token_accumulator[chunk_size:]
                
                # Write as uint16 (values up to 65535, fits GPT-2 vocab 50257 perfectly)
                arr = np.array(chunk, dtype=np.uint16)
                f.write(arr.tobytes())
                
                total_written += chunk_size
                if total_written % 10000000 == 0:
                    print(f"Written {total_written:,} tokens so far...")
                    
            if idx % 10000 == 0 and idx > 0:
                print(f"Processed {idx} examples...")
                
        # Write any remaining tokens in accumulator
        if token_accumulator and total_written < target_tokens:
            remaining_len = min(len(token_accumulator), target_tokens - total_written)
            chunk = token_accumulator[:remaining_len]
            arr = np.array(chunk, dtype=np.uint16)
            f.write(arr.tobytes())
            total_written += remaining_len
            
    print(f"Completed! Total tokens saved to {output_path}: {total_written:,}")

def main():
    parser = argparse.ArgumentParser(description="Prepare SlimPajama Dataset using memory-mapped .bin files")
    parser.add_argument("--dataset", type=str, default="DKYoon/SlimPajama-6B", help="Hugging Face dataset name")
    parser.add_argument("--data_dir", type=str, default="data/slimpajama", help="Output directory")
    parser.add_argument("--train_tokens", type=int, default=1750000000, help="Number of training tokens to save (default 1.75 Billion)")
    parser.add_argument("--val_tokens", type=int, default=50000000, help="Number of validation tokens to save (default 50 Million)")
    args = parser.parse_args()
    
    enc = tiktoken.get_encoding("gpt2")
    
    train_out = os.path.join(args.data_dir, "train.bin")
    val_out = os.path.join(args.data_dir, "val.bin")
    
    # Prepare val first as it's smaller and good to verify first
    if args.val_tokens > 0:
        prepare_split(args.dataset, "val", val_out, args.val_tokens, enc)
        
    # Prepare train
    if args.train_tokens > 0:
        prepare_split(args.dataset, "train", train_out, args.train_tokens, enc)

if __name__ == "__main__":
    main()
