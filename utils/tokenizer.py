"""
Character-Level Tokenizer for TinyShakespeare

Simple and efficient tokenizer for character-level language modeling.
"""

import torch
from typing import List, Dict


class CharTokenizer:
    """
    Character-level tokenizer.
    
    Maps characters to integers and vice versa.
    Optimized for small datasets like TinyShakespeare.
    """
    
    def __init__(self, text: str = None):
        """
        Initialize tokenizer.
        
        Args:
            text: Optional text to build vocabulary from
        """
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        
        if text is not None:
            self.build_vocab(text)
    
    def build_vocab(self, text: str):
        """
        Build vocabulary from text.
        
        Args:
            text: Text to extract characters from
        """
        # Get unique characters
        chars = sorted(list(set(text)))
        
        # Create mappings
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        
        print(f"Vocabulary built: {self.vocab_size} unique characters")
        print(f"Characters: {''.join(chars[:50])}{'...' if len(chars) > 50 else ''}")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to list of integers.
        
        Args:
            text: Text to encode
            
        Returns:
            List of integer token IDs
        """
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]
    
    def decode(self, tokens: List[int]) -> str:
        """
        Decode list of integers to text.
        
        Args:
            tokens: List of token IDs
            
        Returns:
            Decoded text
        """
        return ''.join([self.idx_to_char[idx] for idx in tokens if idx in self.idx_to_char])
    
    def encode_batch(self, texts: List[str]) -> torch.Tensor:
        """
        Encode batch of texts to tensor.
        
        Args:
            texts: List of texts
            
        Returns:
            Tensor of shape (batch_size, max_length)
        """
        encoded = [self.encode(text) for text in texts]
        max_len = max(len(e) for e in encoded)
        
        # Pad sequences
        padded = torch.zeros(len(encoded), max_len, dtype=torch.long)
        for i, enc in enumerate(encoded):
            padded[i, :len(enc)] = torch.tensor(enc)
        
        return padded
    
    def save(self, path: str):
        """
        Save tokenizer to file.
        
        Args:
            path: Path to save tokenizer
        """
        import json
        
        data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()},
            'vocab_size': self.vocab_size
        }
        
        with open(path, 'w') as f:
            json.dump(data, f)
        
        print(f"Tokenizer saved to {path}")
    
    @classmethod
    def load(cls, path: str):
        """
        Load tokenizer from file.
        
        Args:
            path: Path to load tokenizer from
            
        Returns:
            Loaded tokenizer
        """
        import json
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        tokenizer = cls()
        tokenizer.char_to_idx = data['char_to_idx']
        tokenizer.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        tokenizer.vocab_size = data['vocab_size']
        
        print(f"Tokenizer loaded from {path}")
        return tokenizer
    
    def __len__(self):
        """Return vocabulary size."""
        return self.vocab_size
    
    def __repr__(self):
        """String representation."""
        return f"CharTokenizer(vocab_size={self.vocab_size})"


if __name__ == "__main__":
    # Test tokenizer
    text = "Hello, World! This is a test."
    
    tokenizer = CharTokenizer(text)
    print(f"\nTokenizer: {tokenizer}")
    
    # Test encoding
    encoded = tokenizer.encode(text)
    print(f"\nOriginal: {text}")
    print(f"Encoded: {encoded}")
    
    # Test decoding
    decoded = tokenizer.decode(encoded)
    print(f"Decoded: {decoded}")
    
    # Test batch encoding
    texts = ["Hello", "World"]
    batch = tokenizer.encode_batch(texts)
    print(f"\nBatch shape: {batch.shape}")
    print(f"Batch:\n{batch}")
    
    print("\n✅ Tokenizer test passed!")
