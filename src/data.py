import os
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

class WikiText2Dataset(Dataset):
    def __init__(self, token_ids, seq_len=256, prompt_len=128):
        """
        Args:
            token_ids: torch.Tensor of shape (total_tokens,)
            seq_len: total sequence length (N)
            prompt_len: length of the prompt (Np)
        """
        super().__init__()
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.prompt_len = prompt_len
        
        # We need seq_len + 1 tokens to construct input and target for autoregressive LM
        # Input: tokens[i : i + seq_len]
        # Target: tokens[i + 1 : i + seq_len + 1]
        self.num_samples = (len(token_ids) - seq_len - 1) // seq_len
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        start_idx = idx * self.seq_len
        end_idx = start_idx + self.seq_len
        
        # input_ids: shape (seq_len,)
        input_ids = self.token_ids[start_idx:end_idx].clone()
        # targets: shape (seq_len,)
        targets = self.token_ids[start_idx + 1:end_idx + 1].clone()
        
        # Create attention mask
        # 1 for active tokens (all since we don't pad on cached wikitext chunks)
        attention_mask = torch.ones(self.seq_len, dtype=torch.long)
        
        # Labels for CrossEntropyLoss:
        # We only want to compute LM loss on the response tokens (indices >= prompt_len - 1 in the target)
        # For prompt tokens (indices < prompt_len - 1 in the target), set labels to -100 to ignore in loss
        labels = targets.clone()
        labels[:self.prompt_len - 1] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

def download_file(url, dest_path):
    print(f"Downloading {url} to {dest_path}...")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    # Custom headers to avoid basic bot blocking
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response, open(dest_path, 'wb') as out_file:
        out_file.write(response.read())
    print("Download completed.")

def get_or_prepare_data(data_dir="data", seq_len=256, prompt_len=128):
    raw_dir = os.path.join(data_dir, "raw")
    cached_dir = os.path.join(data_dir, "cached")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(cached_dir, exist_ok=True)
    
    urls = {
        "train": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
        "val": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
        "test": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"
    }
    
    splits = ["train", "val", "test"]
    tokenized_data = {}
    
    # Initialize tiktoken GPT-2 encoder
    enc = tiktoken.get_encoding("gpt2")
    
    for split in splits:
        raw_path = os.path.join(raw_dir, f"{split}.txt")
        cached_path = os.path.join(cached_dir, f"{split}.pt")
        
        if not os.path.exists(cached_path):
            if not os.path.exists(raw_path):
                download_file(urls[split], raw_path)
            
            print(f"Tokenizing {split} split...")
            with open(raw_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Encode text
            ids = enc.encode(text)
            ids_tensor = torch.tensor(ids, dtype=torch.long)
            
            # Save token ids
            torch.save(ids_tensor, cached_path)
            print(f"Saved cached tokens to {cached_path} (Total tokens: {len(ids_tensor)})")
            tokenized_data[split] = ids_tensor
        else:
            print(f"Loading cached tokens for {split} split...")
            tokenized_data[split] = torch.load(cached_path, weights_only=True)
            
    # Create datasets
    datasets = {
        split: WikiText2Dataset(tokenized_data[split], seq_len=seq_len, prompt_len=prompt_len)
        for split in splits
    }
    
    return datasets, enc.n_vocab

def get_dataloaders(data_dir="data", batch_size=16, seq_len=256, prompt_len=128):
    datasets, vocab_size = get_or_prepare_data(data_dir, seq_len, prompt_len)
    
    dataloaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, drop_last=True),
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False, drop_last=False),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, drop_last=False)
    }
    
    return dataloaders, vocab_size

if __name__ == "__main__":
    # Test data preparation
    dataloaders, vocab_size = get_dataloaders(batch_size=4)
    print(f"Vocab size: {vocab_size}")
    for k, v in dataloaders.items():
        batch = next(iter(v))
        print(f"{k} split batch shapes:")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  attention_mask: {batch['attention_mask'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        print(f"  Sample prompt labels (should be -100): {batch['labels'][0, :10]}")
        print(f"  Sample response labels (should be token ids): {batch['labels'][0, 128:138]}")
        break
