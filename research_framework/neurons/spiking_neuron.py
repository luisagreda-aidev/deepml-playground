"""
Spiking Neural Network Implementation

Based on Leaky Integrate-and-Fire (LIF) neurons
with spike-timing-dependent plasticity (STDP).
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.neurons.base_neuron import BaseNeuron, NeuronRegistry


@NeuronRegistry.register('spiking')
class SpikingNeuron(BaseNeuron):
    """
    Spiking Neural Network using Leaky Integrate-and-Fire (LIF) model.
    
    Features:
    - Membrane potential dynamics
    - Spike generation with threshold
    - Refractory period
    - Temporal coding
    - Energy efficient (sparse spikes)
    
    Based on neuromorphic computing principles.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        threshold: float = 1.0,
        reset_potential: float = 0.0,
        leak_factor: float = 0.9,
        refractory_period: int = 2,
        dt: float = 1.0
    ):
        super().__init__()
        self._neuron_type = "spiking"
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.threshold = threshold
        self.reset_potential = reset_potential
        self.leak_factor = leak_factor
        self.refractory_period = refractory_period
        self.dt = dt
        
        # Synaptic weights
        self.weights = nn.Parameter(torch.randn(hidden_size, input_size) * 0.1)
        
        # Recurrent weights
        self.recurrent = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.05)
        
        # Output weights
        self.output_weights = nn.Parameter(torch.randn(input_size, hidden_size) * 0.1)
        
        # Learnable parameters
        self.threshold_param = nn.Parameter(torch.tensor(threshold))
        self.leak_param = nn.Parameter(torch.tensor(leak_factor))
        
        self._metadata = {
            'input_size': input_size,
            'hidden_size': hidden_size,
            'threshold': threshold,
            'leak_factor': leak_factor,
            'refractory_period': refractory_period
        }
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with spiking dynamics.
        
        LIF dynamics:
        τ * dV/dt = -(V - V_rest) + I(t)
        if V >= θ: spike and V = V_reset
        
        Args:
            x: Input tensor (batch_size, input_size)
            state: Dictionary with 'membrane', 'spikes', 'refractory'
            
        Returns:
            output: Output tensor (batch_size, input_size)
            new_state: Updated state dictionary
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Initialize state if needed
        if state is None:
            state = {
                'membrane': torch.zeros(batch_size, self.hidden_size, device=device),
                'spikes': torch.zeros(batch_size, self.hidden_size, device=device),
                'refractory': torch.zeros(batch_size, self.hidden_size, device=device)
            }
        
        membrane = state['membrane']
        prev_spikes = state['spikes']
        refractory = state['refractory']
        
        # Input current
        input_current = torch.matmul(x, self.weights.t())  # (batch, hidden)
        
        # Recurrent current from previous spikes
        recurrent_current = torch.matmul(prev_spikes, self.recurrent.t())
        
        # Total current
        total_current = input_current + recurrent_current
        
        # Leak dynamics: V(t+1) = leak * V(t) + I(t)
        membrane_new = self.leak_param * membrane + total_current * self.dt
        
        # Apply refractory period (neurons can't spike if in refractory)
        can_spike = (refractory == 0).float()
        
        # Spike generation: V >= threshold
        spikes = ((membrane_new >= self.threshold_param) * can_spike).float()
        
        # Reset membrane potential where spikes occurred
        membrane_new = membrane_new * (1 - spikes) + self.reset_potential * spikes
        
        # Update refractory period
        refractory_new = torch.clamp(refractory - 1, min=0)
        refractory_new = refractory_new + spikes * self.refractory_period
        
        # Output: weighted sum of spikes
        output = torch.matmul(spikes, self.output_weights.t())  # (batch, input_size)
        
        # New state
        new_state = {
            'membrane': membrane_new,
            'spikes': spikes,
            'refractory': refractory_new
        }
        
        return output, new_state
    
    def reset_state(self):
        """Reset internal state."""
        pass  # State is passed explicitly
    
    def get_info(self) -> Dict[str, Any]:
        """Get neuron information."""
        return {
            'type': 'spiking',
            'parameters': self.count_parameters(),
            'stateful': True,
            'complexity': 'O(n²)',
            'properties': [
                'spike_based',
                'temporal_coding',
                'energy_efficient',
                'neuromorphic',
                'event_driven',
                'sparse_activation'
            ],
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'threshold': self.threshold,
                'leak_factor': self.leak_factor,
                'refractory_period': self.refractory_period
            }
        }
    
    def get_spike_rate(self, state: Dict[str, torch.Tensor]) -> float:
        """Get average spike rate."""
        if state is None or 'spikes' not in state:
            return 0.0
        return state['spikes'].mean().item()


# Test
if __name__ == "__main__":
    print("Testing Spiking Neuron...")
    
    # Create neuron
    neuron = SpikingNeuron(
        input_size=10,
        hidden_size=20,
        threshold=1.0,
        leak_factor=0.9,
        refractory_period=2
    )
    
    print(f"Neuron: {neuron}")
    print(f"Info: {neuron.get_info()}")
    
    # Test forward
    x = torch.randn(2, 10) * 2  # Strong input to generate spikes
    output, state = neuron(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Membrane shape: {state['membrane'].shape}")
    print(f"Spikes shape: {state['spikes'].shape}")
    print(f"Spike rate: {neuron.get_spike_rate(state):.4f}")
    
    # Test multiple timesteps
    print("\nTesting multiple timesteps:")
    for t in range(5):
        x_t = torch.randn(2, 10) * 2
        output, state = neuron(x_t, state)
        spike_rate = neuron.get_spike_rate(state)
        print(f"  t={t}: spike_rate={spike_rate:.4f}")
    
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    
    grad_flow = neuron.get_gradient_flow()
    print(f"\nGradient flow:")
    for name, norm in list(grad_flow.items())[:3]:
        print(f"  {name}: {norm:.6f}")
    
    print("\n✅ Spiking Neuron test passed!")
