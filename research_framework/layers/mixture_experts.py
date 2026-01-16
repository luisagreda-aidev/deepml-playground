"""
Mixture of Experts Layer

Implements sparse mixture of experts with learned routing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.layers.base_layer import BaseLayer, LayerRegistry


@LayerRegistry.register('moe')
class MixtureOfExpertsLayer(BaseLayer):
    """
    Mixture of Experts (MoE) layer.
    
    Features:
    - Multiple expert networks
    - Learned routing
    - Sparse activation
    - Load balancing
    """
    
    def __init__(
        self,
        d_model: int,
        num_experts: int = 8,
        expert_capacity: int = 2,
        hidden_dim: int = None
    ):
        super().__init__()
        self._layer_type = "moe"
        
        self.d_model = d_model
        self.num_experts = num_experts
        self.expert_capacity = expert_capacity
        self.hidden_dim = hidden_dim or d_model * 4
        
        # Router network
        self.router = nn.Linear(d_model, num_experts)
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, d_model)
            )
            for _ in range(num_experts)
        ])
        
        # Load balancing
        self.register_buffer('expert_usage', torch.zeros(num_experts))
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass with sparse expert routing.
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            
        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        B, T, C = x.shape
        x_flat = x.view(-1, C)  # (batch * seq_len, d_model)
        
        # Compute routing scores
        router_logits = self.router(x_flat)  # (batch * seq_len, num_experts)
        router_probs = F.softmax(router_logits, dim=-1)
        
        # Select top-k experts
        top_k_probs, top_k_indices = torch.topk(
            router_probs,
            k=min(self.expert_capacity, self.num_experts),
            dim=-1
        )
        
        # Normalize top-k probabilities
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        
        # Initialize output
        output = torch.zeros_like(x_flat)
        
        # Route to experts
        for i in range(self.expert_capacity):
            expert_idx = top_k_indices[:, i]
            expert_weight = top_k_probs[:, i].unsqueeze(-1)
            
            # Process each expert
            for expert_id in range(self.num_experts):
                mask = (expert_idx == expert_id)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[expert_id](expert_input)
                    output[mask] += expert_output * expert_weight[mask]
                    
                    # Update usage statistics
                    if self.training:
                        self.expert_usage[expert_id] += mask.sum().item()
        
        # Reshape output
        output = output.view(B, T, C)
        
        return output
    
    def get_expert_usage(self) -> torch.Tensor:
        """Get expert usage statistics."""
        return self.expert_usage / (self.expert_usage.sum() + 1e-8)
    
    def get_info(self) -> Dict[str, Any]:
        """Get layer information."""
        return {
            'type': 'moe',
            'd_model': self.d_model,
            'num_experts': self.num_experts,
            'expert_capacity': self.expert_capacity,
            'parameters': self.count_parameters(),
            'complexity': 'O(N * k)',
            'features': [
                'sparse_activation',
                'learned_routing',
                'expert_specialization',
                'load_balancing'
            ],
            'expert_usage': self.get_expert_usage().tolist()
        }


if __name__ == "__main__":
    print("Testing Mixture of Experts Layer...")
    layer = MixtureOfExpertsLayer(d_model=64, num_experts=8, expert_capacity=2)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    print(f"Info: {layer.get_info()}")
    print(f"Expert usage: {layer.get_expert_usage()}")
    print("✅ MoE Layer test passed!")
