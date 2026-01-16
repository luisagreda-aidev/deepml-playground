"""
Liquid Neural Network Implementation

Based on "Liquid Time-constant Networks" (Hasani et al., 2021)
with improvements from Nested Learning concepts.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.neurons.base_neuron import BaseNeuron, NeuronRegistry


@NeuronRegistry.register('liquid')
class LiquidNeuron(BaseNeuron):
    """
    Liquid Neural Network with continuous-time dynamics.
    
    Features:
    - Continuous-time ODE dynamics
    - Input-dependent time constants
    - Adaptive plasticity
    - Stability through bounded activations
    
    Based on Liquid Time-constant Networks (Hasani et al., 2021)
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        time_constant: float = 1.0,
        use_input_modulation: bool = True,
        ode_solver: str = 'euler',
        dt: float = 0.1
    ):
        super().__init__()
        self._neuron_type = "liquid"
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.time_constant = time_constant
        self.use_input_modulation = use_input_modulation
        self.ode_solver = ode_solver
        self.dt = dt
        
        # State transition matrix A (recurrent connections)
        self.A = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        
        # Input matrix B
        self.B = nn.Parameter(torch.randn(hidden_size, input_size) * 0.1)
        
        # Output matrix C
        self.C = nn.Parameter(torch.randn(input_size, hidden_size) * 0.1)
        
        # Input-dependent time constants (Liquid NN key feature)
        if use_input_modulation:
            self.time_modulation = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.Sigmoid()  # Keep time constants positive
            )
            
            # Input-dependent state modulation
            self.state_modulation = nn.Linear(input_size, hidden_size * hidden_size)
        
        # Learnable time constant per neuron
        self.tau = nn.Parameter(torch.ones(hidden_size) * time_constant)
        
        self._metadata = {
            'input_size': input_size,
            'hidden_size': hidden_size,
            'time_constant': time_constant,
            'use_input_modulation': use_input_modulation,
            'ode_solver': ode_solver
        }
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with continuous-time dynamics.
        
        Implements: τ * dx/dt = -x + σ(Ax + Bu)
        
        Args:
            x: Input tensor (batch_size, input_size)
            state: Previous hidden state (batch_size, hidden_size)
            
        Returns:
            output: Output tensor (batch_size, input_size)
            new_state: Updated hidden state (batch_size, hidden_size)
        """
        batch_size = x.shape[0]
        
        # Initialize state if needed
        if state is None:
            state = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        # Compute input-dependent time constants
        if self.use_input_modulation:
            tau_mod = self.time_modulation(x)  # (batch, hidden)
            tau_effective = self.tau.unsqueeze(0) * tau_mod
        else:
            tau_effective = self.tau.unsqueeze(0).expand(batch_size, -1)
        
        # Compute input-dependent A matrix modulation
        if self.use_input_modulation:
            A_mod = self.state_modulation(x).view(batch_size, self.hidden_size, self.hidden_size)
            A_effective = self.A.unsqueeze(0) + A_mod * 0.1
        else:
            A_effective = self.A.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Compute Bu (input contribution)
        Bu = torch.matmul(x, self.B.t())  # (batch, hidden)
        
        # Compute Ax (recurrent contribution)
        Ax = torch.bmm(A_effective, state.unsqueeze(-1)).squeeze(-1)  # (batch, hidden)
        
        # ODE: τ * dx/dt = -x + σ(Ax + Bu)
        pre_activation = Ax + Bu
        activation = torch.tanh(pre_activation)  # Bounded activation for stability
        
        # Euler integration: x(t+dt) = x(t) + dt/τ * dx/dt
        dx_dt = (-state + activation) / tau_effective
        state_new = state + self.dt * dx_dt
        
        # Stability: clip state to prevent explosion
        state_new = torch.clamp(state_new, -10, 10)
        
        # Output projection
        output = torch.matmul(state_new, self.C.t())  # (batch, input_size)
        
        return output, state_new
    
    def reset_state(self):
        """Reset internal state."""
        pass  # State is passed explicitly
    
    def get_info(self) -> Dict[str, Any]:
        """Get neuron information."""
        return {
            'type': 'liquid',
            'parameters': self.count_parameters(),
            'stateful': True,
            'complexity': 'O(n²)',
            'properties': [
                'continuous_dynamics',
                'input_dependent_time_constants',
                'adaptive_plasticity',
                'ode_based',
                'biologically_inspired'
            ],
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'time_constant': self.time_constant,
                'use_input_modulation': self.use_input_modulation,
                'ode_solver': self.ode_solver,
                'dt': self.dt
            }
        }


# Test
if __name__ == "__main__":
    print("Testing Liquid Neuron...")
    
    # Create neuron
    neuron = LiquidNeuron(
        input_size=10,
        hidden_size=20,
        time_constant=1.0,
        use_input_modulation=True
    )
    
    print(f"Neuron: {neuron}")
    print(f"Info: {neuron.get_info()}")
    
    # Test forward
    x = torch.randn(2, 10)
    output, state = neuron(x)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"State shape: {state.shape}")
    
    # Test with state
    output2, state2 = neuron(x, state)
    print(f"\nWith state - Output shape: {output2.shape}")
    print(f"State changed: {not torch.allclose(state, state2)}")
    
    # Test gradient flow
    loss = output2.sum()
    loss.backward()
    
    grad_flow = neuron.get_gradient_flow()
    print(f"\nGradient flow:")
    for name, norm in grad_flow.items():
        print(f"  {name}: {norm:.6f}")
    
    print("\n✅ Liquid Neuron test passed!")
