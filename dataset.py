import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import os

class WikiTextChunkDataset(Dataset):
    def __init__(self, encodings_tensor, context_len=128, target_len=128):
        self.encodings = encodings_tensor
        self.context_len = context_len
        self.target_len = target_len
        self.chunk_size = context_len + target_len
        
        # Calculate how many full chunks we can get
        self.num_chunks = len(self.encodings) // self.chunk_size

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx):
        start_idx = idx * self.chunk_size
        
        context = self.encodings[start_idx : start_idx + self.context_len]
        
        decoder_input = self.encodings[start_idx + self.context_len - 1 : start_idx + self.context_len + self.target_len - 1]
        labels = self.encodings[start_idx + self.context_len : start_idx + self.context_len + self.target_len]
        
        return {
            'context': context.clone().detach().long(),
            'decoder_input': decoder_input.clone().detach().long(),
            'labels': labels.clone().detach().long()
        }

def get_dataloader(split="train", batch_size=32, context_len=128, target_len=128, num_workers=0, data_dir="./data"):
    print(f"Loading {split} dataset...")
    
    os.makedirs(data_dir, exist_ok=True)
    cache_path = os.path.join(data_dir, f"tokenized_{split}_tensor.pt")
    
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    if os.path.exists(cache_path):
        print(f"Loading cached tokenized dataset from {cache_path}...")
        encodings_tensor = torch.load(cache_path)
    else:
        print(f"Downloading and tokenizing {split} dataset...")
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
        
        def tokenize_function(examples):
            return tokenizer(examples["text"])
        
        tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
        
        all_input_ids = []
        for ids in tokenized_datasets['input_ids']:
            all_input_ids.extend(ids)
            
        # Convert to a PyTorch tensor (int32 is enough for gpt2 vocab, and MUCH faster/smaller to load than a list)
        encodings_tensor = torch.tensor(all_input_ids, dtype=torch.int32)
        
        print(f"Saving tokenized dataset to {cache_path}...")
        torch.save(encodings_tensor, cache_path)
    
    pytorch_dataset = WikiTextChunkDataset(encodings_tensor, context_len, target_len)
    
    return DataLoader(pytorch_dataset, batch_size=batch_size, shuffle=(split=="train"), num_workers=num_workers), tokenizer.vocab_size
