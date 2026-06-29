import torch
import os
import requests
from transformers import AutoTokenizer

def download_and_prepare_shakespeare(data_dir="./data"):
    os.makedirs(data_dir, exist_ok=True)
    
    # Download tiny shakespeare
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    filepath = os.path.join(data_dir, "shakespeare.txt")
    
    if not os.path.exists(filepath):
        print(f"Downloading TinyShakespeare from {url}...")
        response = requests.get(url)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(response.text)
            
    print("Tokenizing...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
        
    # TinyShakespeare is small enough to tokenize entirely into RAM
    tokens = tokenizer(text)["input_ids"]
    
    # Split 90/10 for train/val
    split_idx = int(len(tokens) * 0.9)
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:]
    
    train_tensor = torch.tensor(train_tokens, dtype=torch.int32)
    val_tensor = torch.tensor(val_tokens, dtype=torch.int32)
    
    train_path = os.path.join(data_dir, "shakespeare_train_tensor.pt")
    val_path = os.path.join(data_dir, "shakespeare_validation_tensor.pt")
    
    torch.save(train_tensor, train_path)
    torch.save(val_tensor, val_path)
    
    print(f"Saved {len(train_tokens)} train tokens to {train_path}")
    print(f"Saved {len(val_tokens)} val tokens to {val_path}")
    print("Done!")

if __name__ == "__main__":
    download_and_prepare_shakespeare()
