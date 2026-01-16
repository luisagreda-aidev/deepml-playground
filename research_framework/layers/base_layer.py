"""
Base Layer Class

Abstract interface for all layer implementations in the research framework.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class BaseLayer(nn.Module, ABC):
    """
    Abstract base class for all layer implementations.
    
    Provides unified interface for:
    - Mamba layers
    - Hope layers
    - Titans layers
    - Mixture of Experts
    - Attention variants
    """
    
    def __init__(self):
        super().__init__()
        self._layer_type = "base"
        self._version = "1.0.0"
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass through the layer.
        
        Args:
            x: Input tensor
            **kwargs: Layer-specific arguments
            
        Returns:
            Output tensor
        """
        pass
    
    @abstractmethod
    def get_info(self) -> Dict[str, Any]:
        """
        Get layer information.
        
        Returns:
            Dictionary with layer information
        """
        pass
    
    def count_parameters(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())


class LayerRegistry:
    """Registry for managing different layer types."""
    
    _registry = {}
    
    @classmethod
    def register(cls, name: str):
        """Decorator to register a layer type."""
        def decorator(layer_class):
            if not issubclass(layer_class, BaseLayer):
                raise TypeError(f"{layer_class.__name__} must inherit from BaseLayer")
            cls._registry[name] = layer_class
            return layer_class
        return decorator
    
    @classmethod
    def get(cls, name: str) -> type:
        """Get layer class by name."""
        if name not in cls._registry:
            raise ValueError(f"Layer '{name}' not found. Available: {list(cls._registry.keys())}")
        return cls._registry[name]
    
    @classmethod
    def list_available(cls) -> list:
        """List all available layer types."""
        return list(cls._registry.keys())
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseLayer:
        """Create layer instance by name."""
        layer_class = cls.get(name)
        return layer_class(**kwargs)


if __name__ == "__main__":
    print("✅ Base Layer system ready!")
