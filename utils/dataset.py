"""
TinyShakespeare Dataset Loader

Automatically downloads and prepares TinyShakespeare dataset for training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import os
import urllib.request
from typing import Tuple


class TinyShakespeareDataset(Dataset):
    """
    TinyShakespeare dataset for character-level language modeling.
    
    Automatically downloads the dataset if not present.
    """
    
    URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    
    def __init__(
        self,
        data_dir: str = "./data",
        seq_length: int = 256,
        split: str = "train",
        train_split: float = 0.9
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory to store data
            seq_length: Length of sequences
            split: 'train' or 'val'
            train_split: Fraction of data for training
        """
        self.data_dir = data_dir
        self.seq_length = seq_length
        self.split = split
        
        # Create data directory
        os.makedirs(data_dir, exist_ok=True)
        
        # Download if needed
        self.data_path = os.path.join(data_dir, "tinyshakespeare.txt")
        if not os.path.exists(self.data_path):
            self.download()
        
        # Load and prepare data
        self.data = self.load_data(train_split)
    
    def download(self):
        """Download TinyShakespeare dataset."""
        print(f"Downloading TinyShakespeare from {self.URL}...")
        urllib.request.urlretrieve(self.URL, self.data_path)
        print(f"Downloaded to {self.data_path}")
    
    def load_data(self, train_split: float) -> torch.Tensor:
        """
        Load and split data.
        
        Args:
            train_split: Fraction for training
            
        Returns:
            Data tensor
        """
        # Read text
        with open(self.data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"Loaded {len(text):,} characters")
        
        # Get unique characters
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        
        print(f"Vocabulary size: {self.vocab_size}")
        
        # Encode text
        data = torch.tensor([self.char_to_idx[ch] for ch in text], dtype=torch.long)
        
        # Split data
        n = int(train_split * len(data))
        if self.split == "train":
            data = data[:n]
        else:
            data = data[n:]
        
        print(f"{self.split.capitalize()} set: {len(data):,} characters")
        
        return data
    
    def __len__(self):
        """Return number of sequences."""
        return len(self.data) - self.seq_length
    
    def __getitem__(self, idx):
        """
        Get a sequence.
        
        Returns:
            input_seq: Input sequence
            target_seq: Target sequence (shifted by 1)
        """
        # Get sequence
        input_seq = self.data[idx:idx + self.seq_length]
        target_seq = self.data[idx + 1:idx + self.seq_length + 1]
        
        return input_seq, target_seq


def get_dataloaders(
    data_dir: str = "./data",
    seq_length: int = 256,
    batch_size: int = 32,
    train_split: float = 0.9,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Get train and validation dataloaders.
    
    Args:
        data_dir: Directory for data
        seq_length: Sequence length
        batch_size: Batch size
        train_split: Train/val split ratio
        num_workers: Number of workers for dataloader
        
    Returns:
        train_loader: Training dataloader
        val_loader: Validation dataloader
        vocab_size: Vocabulary size
    """
    # Create datasets
    train_dataset = TinyShakespeareDataset(
        data_dir=data_dir,
        seq_length=seq_length,
        split="train",
        train_split=train_split
    )
    
    val_dataset = TinyShakespeareDataset(
        data_dir=data_dir,
        seq_length=seq_length,
        split="val",
        train_split=train_split
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False  # CPU training
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    vocab_size = train_dataset.vocab_size
    
    print(f"\nDataloaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Vocabulary size: {vocab_size}")
    
    return train_loader, val_loader, vocab_size


if __name__ == "__main__":
    # Test dataset
    print("Testing TinyShakespeare dataset...")
    
    train_loader, val_loader, vocab_size = get_dataloaders(
        seq_length=128,
        batch_size=4
    )
    
    # Get a batch
    inputs, targets = next(iter(train_loader))
    print(f"\nBatch shapes:")
    print(f"  Inputs: {inputs.shape}")
    print(f"  Targets: {targets.shape}")
    
    # Decode first sequence
    dataset = train_loader.dataset
    text = ''.join([dataset.idx_to_char[idx.item()] for idx in inputs[0][:50]])
    print(f"\nFirst 50 characters of first sequence:")
    print(f"  {text}")
    
    print("\n✅ Dataset test passed!")
