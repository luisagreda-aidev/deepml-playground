"""
Mamba Layer - State Space Model Layer

Integrates Mamba3SSM from core/ into research framework.
"""

import torch
import torch.nn as nn
from typing import Dict, Any
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.layers.base_layer import BaseLayer, LayerRegistry

try:
    from core.ssm import Mamba3SSM
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    print("⚠️  Warning: Mamba3SSM not available from core/ssm.py")


@LayerRegistry.register('mamba')
class MambaLayer(BaseLayer):
    """
    Mamba-based layer using Mamba3SSM.
    
    Features:
    - O(N) complexity
    - Selective state space
    - Long-range dependencies
    - Efficient computation
    """
    
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        use_complex: bool = False
    ):
        super().__init__()
        self._layer_type = "mamba"
        
        if not MAMBA_AVAILABLE:
            # Fallback: simple linear layer
            print("⚠️  Using fallback linear layer instead of Mamba")
            self.mamba = nn.Sequential(
                nn.Linear(d_model, d_model * expand),
                nn.GELU(),
                nn.Linear(d_model * expand, d_model)
            )
            self.is_fallback = True
        else:
            self.mamba = Mamba3SSM(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                use_complex=use_complex
            )
            self.is_fallback = False
        
        self.d_model = d_model
        self.d_state = d_state
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass."""
        return self.mamba(x)
    
    def get_info(self) -> Dict[str, Any]:
        """Get layer information."""
        return {
            'type': 'mamba',
            'd_model': self.d_model,
            'd_state': self.d_state,
            'parameters': self.count_parameters(),
            'complexity': 'O(N)' if not self.is_fallback else 'O(N²)',
            'features': ['selective_ssm', 'linear_complexity', 'long_context'] if not self.is_fallback else ['fallback'],
            'is_fallback': self.is_fallback
        }


if __name__ == "__main__":
    print("Testing Mamba Layer...")
    layer = MambaLayer(d_model=64, d_state=16)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    print(f"Info: {layer.get_info()}")
    print("✅ Mamba Layer test passed!")
