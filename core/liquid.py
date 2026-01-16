"""
Liquid Neural Networks (LNN) Implementation
Based on continuous-time dynamics and adaptive plasticity

Liquid networks use differential equations to create neurons that
continuously adapt to input changes, providing superior generalization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class LiquidNeuron(nn.Module):
    """
    Single Liquid Neuron with continuous-time dynamics
    
    Implements the differential equation:
        dx/dt = (A + Bu)x + Bu
        y = Cx
    
    where parameters depend on input, creating adaptive behavior.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        time_constant: float = 1.0,
        use_input_dependent: bool = True,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.time_constant = time_constant
        self.use_input_dependent = use_input_dependent
        
        # State transition matrix A (learnable)
        self.A = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        
        # Input matrix B
        self.B = nn.Parameter(torch.randn(hidden_size, input_size) * 0.1)
        
        # Output matrix C
        self.C = nn.Parameter(torch.randn(input_size, hidden_size) * 0.1)
        
        if use_input_dependent:
            # Input-dependent modulation
            self.input_modulation = nn.Linear(input_size, hidden_size * hidden_size)
            
    def forward(
        self,
        u: torch.Tensor,
        x: Optional[torch.Tensor] = None,
        dt: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with continuous-time integration
        
        Args:
            u: Input (B, input_size)
            x: Previous state (B, hidden_size) or None
            dt: Time step for integration
            
        Returns:
            y: Output (B, input_size)
            x_new: New state (B, hidden_size)
        """
        batch_size = u.shape[0]
        
        # Initialize state if needed
        if x is None:
            x = torch.zeros(batch_size, self.hidden_size, device=u.device)
        
        # Compute A matrix (potentially input-dependent)
        if self.use_input_dependent:
            # Modulate A based on input
            A_mod = self.input_modulation(u).view(batch_size, self.hidden_size, self.hidden_size)
            A_effective = self.A.unsqueeze(0) + A_mod * 0.1  # Small modulation
        else:
            A_effective = self.A.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Compute Bu
        Bu = torch.matmul(u, self.B.t())  # (B, hidden_size)
        
        # Continuous-time dynamics: dx/dt = (A + Bu)x + Bu
        # Using Euler integration: x_new = x + dt * dx/dt
        Ax = torch.bmm(A_effective, x.unsqueeze(-1)).squeeze(-1)  # (B, hidden_size)
        Bu_x = Bu * x  # Element-wise (input-dependent dynamics)
        
        dx_dt = Ax + Bu_x + Bu
        x_new = x + (dt / self.time_constant) * dx_dt
        
        # Apply activation for stability
        x_new = torch.tanh(x_new)
        
        # Output: y = Cx
        y = torch.matmul(x_new, self.C.t())  # (B, input_size)
        
        return y, x_new


class LiquidLayer(nn.Module):
    """
    Layer of Liquid Neurons with parallel processing
    
    Combines multiple liquid neurons for rich dynamics while
    maintaining computational efficiency.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_neurons: int = 4,
        time_constant: float = 1.0,
        use_input_dependent: bool = True,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_neurons = num_neurons
        
        # Create multiple liquid neurons
        self.neurons = nn.ModuleList([
            LiquidNeuron(
                input_size=input_size,
                hidden_size=hidden_size,
                time_constant=time_constant,
                use_input_dependent=use_input_dependent,
            )
            for _ in range(num_neurons)
        ])
        
        # Combine outputs from multiple neurons
        self.output_proj = nn.Linear(input_size * num_neurons, output_size)
        
    def forward(
        self,
        x: torch.Tensor,
        states: Optional[list] = None,
        dt: float = 0.1
    ) -> Tuple[torch.Tensor, list]:
        """
        Forward pass through liquid layer
        
        Args:
            x: Input (B, input_size)
            states: List of previous states or None
            dt: Time step
            
        Returns:
            output: Output (B, output_size)
            new_states: List of new states
        """
        if states is None:
            states = [None] * self.num_neurons
        
        outputs = []
        new_states = []
        
        for neuron, state in zip(self.neurons, states):
            y, new_state = neuron(x, state, dt)
            outputs.append(y)
            new_states.append(new_state)
        
        # Concatenate outputs from all neurons
        combined = torch.cat(outputs, dim=-1)  # (B, input_size * num_neurons)
        
        # Project to output size
        output = self.output_proj(combined)  # (B, output_size)
        
        return output, new_states


class LiquidS4(nn.Module):
    """
    Liquid-S4: Integration of Liquid dynamics with State Space Models
    
    Combines the stability of SSM with the plasticity of liquid networks
    for superior long-sequence generalization.
    """
    
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        liquid_hidden: int = 128,
        num_liquid_neurons: int = 4,
        time_constant: float = 1.0,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        
        # State space parameters (stable backbone)
        self.A = nn.Parameter(torch.randn(d_state, d_state) * 0.1)
        self.B = nn.Parameter(torch.randn(d_state, d_model) * 0.1)
        self.C = nn.Parameter(torch.randn(d_model, d_state) * 0.1)
        
        # Liquid layer for adaptive modulation
        self.liquid = LiquidLayer(
            input_size=d_model,
            hidden_size=liquid_hidden,
            output_size=d_state,
            num_neurons=num_liquid_neurons,
            time_constant=time_constant,
            use_input_dependent=True,
        )
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
    def forward(
        self,
        x: torch.Tensor,
        ssm_state: Optional[torch.Tensor] = None,
        liquid_states: Optional[list] = None,
        dt: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor, list]:
        """
        Forward pass combining SSM and liquid dynamics
        
        Args:
            x: Input (B, L, D)
            ssm_state: SSM state (B, N) or None
            liquid_states: Liquid neuron states or None
            dt: Time step
            
        Returns:
            output: Output (B, L, D)
            new_ssm_state: Updated SSM state
            new_liquid_states: Updated liquid states
        """
        batch, seqlen, dim = x.shape
        
        # Initialize SSM state if needed
        if ssm_state is None:
            ssm_state = torch.zeros(batch, self.d_state, device=x.device)
        
        outputs = []
        
        for t in range(seqlen):
            x_t = x[:, t, :]  # (B, D)
            
            # Liquid modulation (adaptive component)
            liquid_mod, liquid_states = self.liquid(x_t, liquid_states, dt)
            
            # SSM update with liquid modulation
            # x_new = Ax + Bu + liquid_modulation
            Ax = torch.matmul(ssm_state, self.A.t())
            Bu = torch.matmul(x_t, self.B.t())
            ssm_state = Ax + Bu + liquid_mod
            ssm_state = torch.tanh(ssm_state)  # Stability
            
            # Output: y = Cx
            y = torch.matmul(ssm_state, self.C.t())
            outputs.append(y)
        
        # Stack outputs
        output = torch.stack(outputs, dim=1)  # (B, L, D)
        
        # Output projection
        output = self.out_proj(output)
        
        return output, ssm_state, liquid_states


class LiquidBlock(nn.Module):
    """
    Complete Liquid block with normalization and residual connection
    """
    
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        liquid_hidden: int = 128,
        num_liquid_neurons: int = 4,
        time_constant: float = 1.0,
    ):
        super().__init__()
        
        self.norm = nn.LayerNorm(d_model)
        self.liquid_s4 = LiquidS4(
            d_model=d_model,
            d_state=d_state,
            liquid_hidden=liquid_hidden,
            num_liquid_neurons=num_liquid_neurons,
            time_constant=time_constant,
        )
        
    def forward(
        self,
        x: torch.Tensor,
        ssm_state: Optional[torch.Tensor] = None,
        liquid_states: Optional[list] = None,
        dt: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor, list]:
        """
        Forward with residual connection
        """
        residual = x
        x = self.norm(x)
        x, ssm_state, liquid_states = self.liquid_s4(x, ssm_state, liquid_states, dt)
        x = x + residual
        return x, ssm_state, liquid_states


if __name__ == "__main__":
    # Test Liquid Neural Network
    batch_size = 2
    seq_len = 50
    d_model = 256
    
    model = LiquidBlock(d_model=d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    
    output, ssm_state, liquid_states = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"SSM state shape: {ssm_state.shape}")
    print(f"Number of liquid states: {len(liquid_states)}")
    print(f"✅ Liquid Neural Network test passed!")
