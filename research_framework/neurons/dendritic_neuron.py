"""
Dendritic Neuron Implementation

Implements neurons with dendritic compartments for non-linear computation.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.neurons.base_neuron import BaseNeuron, NeuronRegistry


@NeuronRegistry.register('dendritic')
class DendriticNeuron(BaseNeuron):
    """
    Dendritic Neuron with compartmental processing.
    
    Features:
    - Multiple dendritic compartments
    - Non-linear dendritic computation
    - Context-dependent gating
    - Biological plausibility
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_dendrites: int = 4
    ):
        super().__init__()
        self._neuron_type = "dendritic"
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_dendrites = num_dendrites
        
        # Dendritic compartments
        self.dendrites = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.Tanh()
            )
            for _ in range(num_dendrites)
        ])
        
        # Context-dependent gating
        self.gate_net = nn.Sequential(
            nn.Linear(input_size, num_dendrites),
            nn.Softmax(dim=-1)
        )
        
        # Soma (cell body) integration
        self.soma = nn.Linear(hidden_size, input_size)
        
        self._metadata = {
            'input_size': input_size,
            'hidden_size': hidden_size,
            'num_dendrites': num_dendrites
        }
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with dendritic computation.
        
        Args:
            x: Input tensor (batch_size, input_size)
            state: Not used
            
        Returns:
            output: Output tensor (batch_size, input_size)
            state: None
        """
        batch_size = x.shape[0]
        
        # Compute gating weights (context-dependent)
        gates = self.gate_net(x)  # (batch, num_dendrites)
        
        # Process through each dendrite
        dendrite_outputs = []
        for dendrite in self.dendrites:
            d_out = dendrite(x)  # (batch, hidden_size)
            dendrite_outputs.append(d_out)
        
        # Stack dendrite outputs
        dendrite_stack = torch.stack(dendrite_outputs, dim=1)  # (batch, num_dendrites, hidden)
        
        # Weighted sum based on gates
        gated_dendrites = torch.einsum('bd,bdh->bh', gates, dendrite_stack)
        
        # Soma integration
        output = self.soma(gated_dendrites)  # (batch, input_size)
        
        return output, None
    
    def get_info(self) -> Dict[str, Any]:
        """Get neuron information."""
        return {
            'type': 'dendritic',
            'parameters': self.count_parameters(),
            'stateful': False,
            'complexity': 'O(n * k)',
            'properties': [
                'dendritic_compartments',
                'non_linear_computation',
                'context_dependent_gating',
                'biologically_plausible',
                'multi_compartment'
            ],
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'num_dendrites': self.num_dendrites
            }
        }


if __name__ == "__main__":
    print("Testing Dendritic Neuron...")
    
    neuron = DendriticNeuron(
        input_size=10,
        hidden_size=20,
        num_dendrites=4
    )
    
    print(f"Neuron: {neuron}")
    print(f"Info: {neuron.get_info()}")
    
    x = torch.randn(2, 10)
    output, state = neuron(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    print("\n✅ Dendritic Neuron test passed!")
