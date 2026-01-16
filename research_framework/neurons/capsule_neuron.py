"""
Capsule Neuron Implementation

Based on "Dynamic Routing Between Capsules" (Hinton et al., 2017).
Implements capsule networks with routing-by-agreement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.neurons.base_neuron import BaseNeuron, NeuronRegistry


@NeuronRegistry.register('capsule')
class CapsuleNeuron(BaseNeuron):
    """
    Capsule Neuron with dynamic routing.
    
    Features:
    - Vector outputs (not scalars)
    - Routing-by-agreement
    - Part-whole relationships
    - Viewpoint invariance
    """
    
    def __init__(
        self,
        input_size: int,
        num_capsules: int,
        capsule_dim: int,
        num_routing_iterations: int = 3
    ):
        super().__init__()
        self._neuron_type = "capsule"
        
        self.input_size = input_size
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.num_routing_iterations = num_routing_iterations
        
        # Transformation matrices for each capsule
        self.W = nn.Parameter(
            torch.randn(num_capsules, capsule_dim, input_size) * 0.1
        )
        
        self._metadata = {
            'input_size': input_size,
            'num_capsules': num_capsules,
            'capsule_dim': capsule_dim,
            'num_routing_iterations': num_routing_iterations
        }
    
    def squash(self, s: torch.Tensor) -> torch.Tensor:
        """
        Squashing non-linearity for capsules.
        
        Args:
            s: Input tensor
            
        Returns:
            Squashed tensor with norm < 1
        """
        s_norm = torch.norm(s, dim=-1, keepdim=True)
        s_norm_sq = s_norm ** 2
        return (s_norm_sq / (1 + s_norm_sq)) * (s / (s_norm + 1e-8))
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with dynamic routing.
        
        Args:
            x: Input tensor (batch_size, input_size)
            state: Not used (capsules are stateless)
            
        Returns:
            output: Capsule outputs (batch_size, num_capsules * capsule_dim)
            state: None
        """
        batch_size = x.shape[0]
        
        # Transform input for each capsule
        # u_hat: (batch, num_capsules, capsule_dim)
        u_hat = torch.einsum('bi,cdi->bcd', x, self.W)
        
        # Initialize routing logits
        b = torch.zeros(batch_size, self.num_capsules, device=x.device)
        
        # Dynamic routing
        for iteration in range(self.num_routing_iterations):
            # Softmax routing coefficients
            c = F.softmax(b, dim=-1)  # (batch, num_capsules)
            
            # Weighted sum
            s = torch.einsum('bc,bcd->bcd', c, u_hat)  # (batch, num_capsules, capsule_dim)
            
            # Squash
            v = self.squash(s)  # (batch, num_capsules, capsule_dim)
            
            # Update routing logits (except last iteration)
            if iteration < self.num_routing_iterations - 1:
                # Agreement: dot product between u_hat and v
                agreement = torch.einsum('bcd,bcd->bc', u_hat, v)
                b = b + agreement
        
        # Flatten capsules for output
        output = v.view(batch_size, -1)  # (batch, num_capsules * capsule_dim)
        
        # Project back to input_size if needed
        if output.size(-1) != self.input_size:
            if not hasattr(self, 'output_proj'):
                self.output_proj = nn.Linear(
                    self.num_capsules * self.capsule_dim,
                    self.input_size
                ).to(x.device)
            output = self.output_proj(output)
        
        return output, None
    
    def get_info(self) -> Dict[str, Any]:
        """Get neuron information."""
        return {
            'type': 'capsule',
            'parameters': self.count_parameters(),
            'stateful': False,
            'complexity': 'O(n * k)',
            'properties': [
                'vector_outputs',
                'routing_by_agreement',
                'part_whole_relationships',
                'viewpoint_invariant',
                'hinton_architecture'
            ],
            'config': {
                'input_size': self.input_size,
                'num_capsules': self.num_capsules,
                'capsule_dim': self.capsule_dim,
                'routing_iterations': self.num_routing_iterations
            }
        }


if __name__ == "__main__":
    print("Testing Capsule Neuron...")
    
    neuron = CapsuleNeuron(
        input_size=10,
        num_capsules=4,
        capsule_dim=8,
        num_routing_iterations=3
    )
    
    print(f"Neuron: {neuron}")
    print(f"Info: {neuron.get_info()}")
    
    x = torch.randn(2, 10)
    output, state = neuron(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    print("\n✅ Capsule Neuron test passed!")
