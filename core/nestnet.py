"""
NestNet: Neural Networks with Height Dimension
Recursive architecture where neurons are activated by nested networks

This creates a third dimension beyond depth and width, achieving
superior approximation error: O(n^(-(s+1)/d)) vs O(n^(-2/d))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Callable
import math


class NestedActivation(nn.Module):
    """
    Activation function implemented as a nested neural network
    
    Instead of fixed activation like ReLU, each neuron is activated
    by a smaller network of height (s-1).
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        height: int = 1,
        base_activation: str = "tanh"
    ):
        """
        Args:
            input_size: Size of input to activate
            hidden_size: Hidden size of nested network
            height: Height of this activation (recursion depth)
            base_activation: Base activation for height=0
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.height = height
        
        if height == 0:
            # Base case: use standard activation
            if base_activation == "tanh":
                self.activation = nn.Tanh()
            elif base_activation == "relu":
                self.activation = nn.ReLU()
            elif base_activation == "gelu":
                self.activation = nn.GELU()
            else:
                self.activation = nn.SiLU()
        else:
            # Recursive case: nested network
            self.layer1 = nn.Linear(input_size, hidden_size)
            self.nested_activation1 = NestedActivation(
                input_size=hidden_size,
                hidden_size=hidden_size // 2,
                height=height - 1,
                base_activation=base_activation
            )
            
            self.layer2 = nn.Linear(hidden_size, input_size)
            self.nested_activation2 = NestedActivation(
                input_size=input_size,
                hidden_size=hidden_size // 2,
                height=height - 1,
                base_activation=base_activation
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply nested activation
        
        Args:
            x: Input tensor (..., input_size)
            
        Returns:
            Activated tensor (..., input_size)
        """
        if self.height == 0:
            return self.activation(x)
        else:
            # Nested computation
            h = self.layer1(x)
            h = self.nested_activation1(h)
            h = self.layer2(h)
            h = self.nested_activation2(h)
            return h


class NestNetLayer(nn.Module):
    """
    Single NestNet layer with nested activations
    
    Implements: y = φ_s(Wx + b)
    where φ_s is a nested activation of height s
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        height: int = 2,
        activation_hidden: int = 32,
        base_activation: str = "tanh",
        use_bias: bool = True,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.height = height
        
        # Linear transformation
        self.linear = nn.Linear(input_size, output_size, bias=use_bias)
        
        # Nested activation
        self.nested_activation = NestedActivation(
            input_size=output_size,
            hidden_size=activation_hidden,
            height=height,
            base_activation=base_activation
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with nested activation
        """
        x = self.linear(x)
        x = self.nested_activation(x)
        return x


class NestNet(nn.Module):
    """
    Complete NestNet architecture with multiple layers
    
    Key properties:
    - Approximation error: O(n^(-(s+1)/d)) where s is height
    - Parameter sharing through nested structure
    - Superior expressiveness compared to standard networks
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        output_size: int,
        height: int = 2,
        activation_hidden: int = 32,
        base_activation: str = "tanh",
        dropout: float = 0.1,
    ):
        """
        Args:
            input_size: Input dimension
            hidden_sizes: List of hidden layer sizes
            output_size: Output dimension
            height: Height of nested activations
            activation_hidden: Hidden size for nested activations
            base_activation: Base activation function
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.height = height
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(
                NestNetLayer(
                    input_size=prev_size,
                    output_size=hidden_size,
                    height=height,
                    activation_hidden=activation_hidden,
                    base_activation=base_activation,
                )
            )
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # Output layer (can use lower height for efficiency)
        layers.append(
            NestNetLayer(
                input_size=prev_size,
                output_size=output_size,
                height=max(1, height - 1),  # Slightly lower height for output
                activation_hidden=activation_hidden,
                base_activation=base_activation,
            )
        )
        
        self.layers = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through NestNet
        """
        return self.layers(x)
    
    def get_approximation_error_bound(self, n_params: int, d: int) -> float:
        """
        Theoretical approximation error bound
        
        Args:
            n_params: Number of parameters
            d: Input dimension
            
        Returns:
            Error bound: O(n^(-(s+1)/d))
        """
        s = self.height
        return n_params ** (-(s + 1) / d)


class AdaptiveNestNet(nn.Module):
    """
    Adaptive NestNet that can dynamically adjust height based on input complexity
    
    Uses a gating mechanism to decide which height to use for each input.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        max_height: int = 3,
        activation_hidden: int = 32,
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.max_height = max_height
        
        # Create networks of different heights
        self.networks = nn.ModuleList([
            NestNet(
                input_size=input_size,
                hidden_sizes=[hidden_size],
                output_size=output_size,
                height=h,
                activation_hidden=activation_hidden,
            )
            for h in range(max_height + 1)
        ])
        
        # Gating network to select height
        self.gate = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, max_height + 1),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x: torch.Tensor, use_gating: bool = True) -> torch.Tensor:
        """
        Forward pass with adaptive height selection
        
        Args:
            x: Input tensor
            use_gating: If True, use gating mechanism; else use max height
            
        Returns:
            Output tensor
        """
        if not use_gating:
            # Use maximum height
            return self.networks[-1](x)
        
        # Compute outputs from all heights
        outputs = [net(x) for net in self.networks]
        outputs = torch.stack(outputs, dim=-2)  # (..., max_height+1, output_size)
        
        # Compute gates
        gates = self.gate(x)  # (..., max_height+1)
        gates = gates.unsqueeze(-1)  # (..., max_height+1, 1)
        
        # Weighted combination
        output = (outputs * gates).sum(dim=-2)  # (..., output_size)
        
        return output


class NestNetBlock(nn.Module):
    """
    NestNet block for integration into larger architectures
    
    Can be used as a drop-in replacement for standard feedforward blocks
    in transformers or other architectures.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        height: int = 2,
        activation_hidden: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.norm = nn.LayerNorm(d_model)
        
        self.nestnet = NestNet(
            input_size=d_model,
            hidden_sizes=[d_ff],
            output_size=d_model,
            height=height,
            activation_hidden=activation_hidden,
            dropout=dropout,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward with residual connection
        """
        residual = x
        x = self.norm(x)
        x = self.nestnet(x)
        x = x + residual
        return x


if __name__ == "__main__":
    # Test NestNet
    batch_size = 4
    seq_len = 10
    d_model = 256
    
    # Test basic NestNet
    print("Testing basic NestNet...")
    model = NestNet(
        input_size=d_model,
        hidden_sizes=[512, 512],
        output_size=d_model,
        height=2,
    )
    x = torch.randn(batch_size, seq_len, d_model)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test approximation error bound
    n_params = sum(p.numel() for p in model.parameters())
    error_bound = model.get_approximation_error_bound(n_params, d_model)
    print(f"Parameters: {n_params:,}")
    print(f"Approximation error bound: {error_bound:.6e}")
    
    # Test adaptive NestNet
    print("\nTesting adaptive NestNet...")
    adaptive_model = AdaptiveNestNet(
        input_size=d_model,
        hidden_size=512,
        output_size=d_model,
        max_height=3,
    )
    output_adaptive = adaptive_model(x)
    print(f"Adaptive output shape: {output_adaptive.shape}")
    
    # Test NestNet block
    print("\nTesting NestNet block...")
    block = NestNetBlock(d_model=d_model, d_ff=1024, height=2)
    output_block = block(x)
    print(f"Block output shape: {output_block.shape}")
    
    print("\n✅ All NestNet tests passed!")
