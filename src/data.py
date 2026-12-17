import os
import urllib.request
import zipfile
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import tiktoken

class WikiTextDataset(Dataset):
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
        self.start_sample_offset = 0
        
        # We need seq_len + 1 tokens to construct input and target for autoregressive LM
        self.num_samples = (len(token_ids) - seq_len - 1) // seq_len
        
    def __len__(self):
        remaining = self.num_samples - self.start_sample_offset
        return max(0, remaining)
        
    def __getitem__(self, idx):
        actual_idx = idx + self.start_sample_offset
        start_idx = actual_idx * self.seq_len
        end_idx = start_idx + self.seq_len
        
        # input_ids: shape (seq_len,)
        input_ids = self.token_ids[start_idx:end_idx].clone()
        # targets: shape (seq_len,)
        targets = self.token_ids[start_idx + 1:end_idx + 1].clone()
        
        # Create attention mask
        attention_mask = torch.ones(self.seq_len, dtype=torch.long)
        
        # Labels for CrossEntropyLoss:
        labels = targets.clone()
        labels[:self.prompt_len - 1] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


class SlimPajamaDataset(Dataset):
    def __init__(self, bin_path, seq_len=256, prompt_len=128):
        super().__init__()
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.prompt_len = prompt_len
        self.start_sample_offset = 0
        
        if not os.path.exists(bin_path):
            raise FileNotFoundError(
                f"Binary file not found at {bin_path}. "
                "Please run `python src/prepare_slimpajama.py` first to generate it."
            )
            
        file_size = os.path.getsize(bin_path)
        # uint16 is 2 bytes per token
        self.total_tokens = file_size // 2
        self.num_samples = (self.total_tokens - seq_len - 1) // seq_len
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode='r')
        
    def __len__(self):
        remaining = self.num_samples - self.start_sample_offset
        return max(0, remaining)
        
    def __getitem__(self, idx):
        actual_idx = idx + self.start_sample_offset
        start_idx = actual_idx * self.seq_len
        end_idx = start_idx + self.seq_len
        
        chunk = self.tokens[start_idx : end_idx + 1]
        
        input_ids = torch.from_numpy(chunk[:self.seq_len].astype(np.int64))
        targets = torch.from_numpy(chunk[1:self.seq_len + 1].astype(np.int64))
        
        attention_mask = torch.ones(self.seq_len, dtype=torch.long)
        
        labels = targets.clone()
        labels[:self.prompt_len - 1] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


def download_file(url, dest_path):
    import ssl
    print(f"Downloading {url} to {dest_path}...")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    # Custom headers to avoid basic bot blocking
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(req, context=context) as response, open(dest_path, 'wb') as out_file:
        out_file.write(response.read())
    print("Download completed.")


def get_or_prepare_data(data_dir="data", dataset_name="wikitext-103", seq_len=256, prompt_len=128, splits=["train", "val", "test"]):
    raw_dir = os.path.join(data_dir, "raw")
    cached_dir = os.path.join(data_dir, "cached", dataset_name)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(cached_dir, exist_ok=True)
    
    tokenized_data = {}
    
    # Initialize tiktoken GPT-2 encoder
    enc = tiktoken.get_encoding("gpt2")
    
    if dataset_name == "wikitext-2":
        urls = {
            "train": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
            "val": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
            "test": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"
        }
        for split in splits:
            raw_path = os.path.join(raw_dir, f"wikitext-2-{split}.txt")
            cached_path = os.path.join(cached_dir, f"{split}.pt")
            
            if not os.path.exists(cached_path):
                if not os.path.exists(raw_path):
                    download_file(urls[split], raw_path)
                
                print(f"Tokenizing {split} split for wikitext-2...")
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
                
    elif dataset_name == "wikitext-103":
        from datasets import load_dataset
        
        hf_split_mapping = {
            "train": "train",
            "val": "validation",
            "test": "test"
        }
        
        for split in splits:
            cached_path = os.path.join(cached_dir, f"{split}.pt")
            
            if not os.path.exists(cached_path):
                print(f"Loading and tokenizing {split} split for wikitext-103 using HF Datasets...")
                hf_split = hf_split_mapping[split]
                dataset = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split=hf_split)
                
                # Encode text line by line to prevent massive RAM spikes
                print(f"Streaming and encoding {split} split... (This may take a few minutes)")
                ids = []
                for item in dataset:
                    line = item["text"]
                    if line:
                        ids.extend(enc.encode(line + "\n"))
                ids_tensor = torch.tensor(ids, dtype=torch.long)
                
                # Save token ids
                torch.save(ids_tensor, cached_path)
                print(f"Saved cached tokens to {cached_path} (Total tokens: {len(ids_tensor)})")
                tokenized_data[split] = ids_tensor
            else:
                print(f"Loading cached tokens for {split} split...")
                tokenized_data[split] = torch.load(cached_path, weights_only=True)
                
    elif dataset_name == "slimpajama":
        # Expect binary files in the data directory
        train_bin = os.path.join(data_dir, "slimpajama", "train.bin")
        val_bin = os.path.join(data_dir, "slimpajama", "val.bin")
        
        datasets = {}
        if "train" in splits:
            datasets["train"] = SlimPajamaDataset(train_bin, seq_len=seq_len, prompt_len=prompt_len)
        if "val" in splits:
            datasets["val"] = SlimPajamaDataset(val_bin if os.path.exists(val_bin) else train_bin, seq_len=seq_len, prompt_len=prompt_len)
        if "test" in splits:
            datasets["test"] = SlimPajamaDataset(val_bin if os.path.exists(val_bin) else train_bin, seq_len=seq_len, prompt_len=prompt_len)
        return datasets, enc.n_vocab

    elif dataset_name == "writingprompts":
        from datasets import load_dataset
        hf_split_mapping = {"train": "train", "val": "validation", "test": "test"}
        for split in splits:
            cached_path = os.path.join(cached_dir, f"{split}.pt")
            if not os.path.exists(cached_path):
                hf_split = hf_split_mapping[split]
                dataset = load_dataset("euclaise/writingprompts", split=hf_split)
                ids = []
                for item in dataset:
                    prompt_txt = item.get("prompt", "")
                    story_txt = item.get("story", "")
                    if prompt_txt and story_txt:
                        ids.extend(enc.encode(f"{prompt_txt}\n{story_txt}\n"))
                ids_tensor = torch.tensor(ids, dtype=torch.long)
                torch.save(ids_tensor, cached_path)
                tokenized_data[split] = ids_tensor
            else:
                tokenized_data[split] = torch.load(cached_path, weights_only=True)
        
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")
        
    # Create datasets
    datasets = {
        split: WikiTextDataset(tokenized_data[split], seq_len=seq_len, prompt_len=prompt_len)
        for split in splits
    }
    
    return datasets, enc.n_vocab


def get_dataloaders(data_dir="data", dataset_name="wikitext-103", batch_size=16, seq_len=256, prompt_len=128, start_step=0, gradient_accumulation_steps=1, splits=["train", "val", "test"]):
    datasets, vocab_size = get_or_prepare_data(data_dir, dataset_name, seq_len, prompt_len, splits=splits)
    
    # If resuming, set the dataset offset to avoid repeating samples
    if start_step > 0 and "train" in splits:
        start_sample_offset = start_step * batch_size * gradient_accumulation_steps
        if hasattr(datasets["train"], "start_sample_offset"):
            datasets["train"].start_sample_offset = start_sample_offset
            print(f"Resuming dataset: set starting offset to {start_sample_offset:,} samples.")
    
    # Optimize dataloading performance for GPUs (Kaggle T4)
    import platform
    use_cuda = torch.cuda.is_available()
    # Windows 'spawn' duplicates RAM, but Linux 'fork' (Kaggle) handles workers efficiently
    is_windows = platform.system() == 'Windows'
    num_workers = 0 if is_windows else (2 if use_cuda else 0)
    pin_memory = True if use_cuda else False
    
    # Don't shuffle SlimPajama to ensure exact resuming and non-repetition of samples
    shuffle_train = (dataset_name != "slimpajama")
    
    dataloaders = {}
    if "train" in splits:
        dataloaders["train"] = DataLoader(datasets["train"], batch_size=batch_size, shuffle=shuffle_train, drop_last=True, num_workers=num_workers, pin_memory=pin_memory)
    if "val" in splits:
        dataloaders["val"] = DataLoader(datasets["val"], batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers, pin_memory=pin_memory)
    if "test" in splits:
        dataloaders["test"] = DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers, pin_memory=pin_memory)
    
    
    return dataloaders, vocab_size


if __name__ == "__main__":
    # Test data preparation with wikitext-2 for quick run
    dataloaders, vocab_size = get_dataloaders(dataset_name="wikitext-2", batch_size=4)
    print(f"Vocab size: {vocab_size}")
    for k, v in dataloaders.items():
        batch = next(iter(v))
        print(f"{k} split batch shapes:")
        print(f"  input_ids: {batch['input_ids'].shape}")
        print(f"  attention_mask: {batch['attention_mask'].shape}")
        print(f"  labels: {batch['labels'].shape}")
        break
