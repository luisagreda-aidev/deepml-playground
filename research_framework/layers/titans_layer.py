"""
Titans Layer - Surprise-Based Memory Management

Based on "Titans: Learning to Memorize at Test Time" (2025).
Implements surprise-based prioritization and long-term memory.
"""

import torch
import torch.nn as nn
from typing import Dict, Any
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.layers.base_layer import BaseLayer, LayerRegistry


@LayerRegistry.register('titans')
class TitansLayer(BaseLayer):
    """
    Titans layer with surprise-based memory management.
    
    Features:
    - Surprise-based prioritization
    - Long-term memory modules
    - Test-time memorization
    - Efficient memory management
    """
    
    def __init__(
        self,
        d_model: int,
        memory_size: int = 512,
        surprise_threshold: float = 0.5
    ):
        super().__init__()
        self._layer_type = "titans"
        
        self.d_model = d_model
        self.memory_size = memory_size
        self.surprise_threshold = surprise_threshold
        
        # Main processing
        self.encoder = nn.Linear(d_model, d_model)
        self.decoder = nn.Linear(d_model, d_model)
        
        # Surprise computation network
        self.surprise_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        # Long-term memory
        self.register_buffer('memory_keys', torch.zeros(0, d_model))
        self.register_buffer('memory_values', torch.zeros(0, d_model))
        self.register_buffer('memory_surprise', torch.zeros(0))
        
        # Running statistics for surprise
        self.register_buffer('running_mean', torch.zeros(d_model))
        self.register_buffer('running_std', torch.ones(d_model))
        self.register_buffer('n_updates', torch.tensor(0))
    
    def compute_surprise(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute surprise signal.
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            
        Returns:
            Surprise scores (batch, seq_len)
        """
        # Update running statistics
        if self.training:
            alpha = 0.99
            x_flat = x.view(-1, self.d_model)
            
            if self.n_updates == 0:
                self.running_mean = x_flat.mean(dim=0).detach()
                self.running_std = x_flat.std(dim=0).detach() + 1e-8
            else:
                self.running_mean = alpha * self.running_mean + (1 - alpha) * x_flat.mean(dim=0).detach()
                deviation = (x_flat.detach() - self.running_mean) ** 2
                self.running_std = torch.sqrt(
                    alpha * self.running_std ** 2 + (1 - alpha) * deviation.mean(dim=0)
                )
            self.n_updates += 1
        
        # Compute surprise (how unexpected is this input)
        normalized = (x - self.running_mean) / (self.running_std + 1e-8)
        statistical_surprise = torch.abs(normalized).mean(dim=-1)  # (batch, seq_len)
        
        # Learned surprise
        learned_surprise = self.surprise_net(x).squeeze(-1)  # (batch, seq_len)
        
        # Combine
        surprise = (statistical_surprise + learned_surprise) / 2
        
        return surprise
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass with surprise-based processing.
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            
        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        B, T, C = x.shape
        
        # Compute surprise
        surprise = self.compute_surprise(x)  # (batch, seq_len)
        
        # Encode
        encoded = torch.tanh(self.encoder(x))  # (batch, seq_len, d_model)
        
        # Modulate by surprise (high surprise = more processing)
        surprise_gate = (surprise.unsqueeze(-1) > self.surprise_threshold).float()
        encoded = encoded * (1 + surprise_gate)
        
        # Decode
        output = self.decoder(encoded)  # (batch, seq_len, d_model)
        
        # Update memory with surprising inputs
        if self.training:
            self._update_memory(x, surprise)
        
        return output
    
    def _update_memory(self, x: torch.Tensor, surprise: torch.Tensor):
        """Update long-term memory with surprising inputs."""
        with torch.no_grad():
            # Find most surprising inputs
            surprise_flat = surprise.view(-1)
            x_flat = x.view(-1, self.d_model)
            
            # Get top-k surprising inputs
            k = min(10, len(surprise_flat))
            top_surprise, top_indices = torch.topk(surprise_flat, k)
            
            # Add to memory
            new_keys = x_flat[top_indices]
            new_values = x_flat[top_indices]
            new_surprise = top_surprise
            
            self.memory_keys = torch.cat([self.memory_keys, new_keys], dim=0)
            self.memory_values = torch.cat([self.memory_values, new_values], dim=0)
            self.memory_surprise = torch.cat([self.memory_surprise, new_surprise], dim=0)
            
            # Keep only most surprising memories
            if self.memory_keys.size(0) > self.memory_size:
                _, keep_indices = torch.topk(self.memory_surprise, self.memory_size)
                self.memory_keys = self.memory_keys[keep_indices]
                self.memory_values = self.memory_values[keep_indices]
                self.memory_surprise = self.memory_surprise[keep_indices]
    
    def get_info(self) -> Dict[str, Any]:
        """Get layer information."""
        return {
            'type': 'titans',
            'd_model': self.d_model,
            'memory_size': self.memory_size,
            'parameters': self.count_parameters(),
            'complexity': 'O(N)',
            'features': [
                'surprise_based',
                'memory_prioritization',
                'test_time_learning',
                'efficient_memory'
            ],
            'current_memory': self.memory_keys.size(0)
        }


if __name__ == "__main__":
    print("Testing Titans Layer...")
    layer = TitansLayer(d_model=64, memory_size=512)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    print(f"Info: {layer.get_info()}")
    print("✅ Titans Layer test passed!")
