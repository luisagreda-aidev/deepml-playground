"""
Base Neuron Class - Abstract Interface for All Neuron Types

This provides a unified interface for implementing different neuron variants
for scientific experimentation and comparison.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Tuple


class BaseNeuron(nn.Module, ABC):
    """
    Abstract base class for all neuron implementations.
    
    All custom neurons must inherit from this class and implement
    the required abstract methods.
    
    This ensures:
    1. Consistent interface across all neuron types
    2. Easy swapping of neuron implementations
    3. Automatic compatibility with experiment framework
    4. Standardized information reporting
    """
    
    def __init__(self):
        super().__init__()
        self._neuron_type = "base"
        self._version = "1.0.0"
        self._metadata = {}
    
    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the neuron.
        
        Args:
            x: Input tensor
            state: Optional previous state
            **kwargs: Additional neuron-specific arguments
            
        Returns:
            output: Neuron output
            new_state: Updated state (if stateful)
        """
        pass
    
    @abstractmethod
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about this neuron type.
        
        Returns:
            Dictionary with neuron information including:
            - type: Neuron type name
            - parameters: Number of parameters
            - stateful: Whether neuron maintains state
            - complexity: Computational complexity
            - properties: Special properties
        """
        pass
    
    def reset_state(self):
        """
        Reset internal state (for stateful neurons).
        Override if neuron maintains state.
        """
        pass
    
    def get_state_dict_custom(self) -> Dict[str, Any]:
        """
        Get custom state dictionary with metadata.
        
        Returns:
            Extended state dict with metadata
        """
        state = self.state_dict()
        state['_metadata'] = {
            'neuron_type': self._neuron_type,
            'version': self._version,
            **self._metadata
        }
        return state
    
    def load_state_dict_custom(self, state: Dict[str, Any]):
        """
        Load custom state dictionary with metadata validation.
        
        Args:
            state: State dictionary to load
        """
        if '_metadata' in state:
            metadata = state.pop('_metadata')
            if metadata.get('neuron_type') != self._neuron_type:
                raise ValueError(
                    f"Neuron type mismatch: expected {self._neuron_type}, "
                    f"got {metadata.get('neuron_type')}"
                )
        self.load_state_dict(state)
    
    def count_parameters(self) -> int:
        """
        Count total number of parameters.
        
        Returns:
            Total parameter count
        """
        return sum(p.numel() for p in self.parameters())
    
    def get_computational_cost(self, input_size: Tuple[int, ...]) -> Dict[str, float]:
        """
        Estimate computational cost for given input size.
        
        Args:
            input_size: Input tensor size
            
        Returns:
            Dictionary with cost metrics:
            - flops: Floating point operations
            - memory: Memory usage (bytes)
            - latency: Estimated latency (ms)
        """
        # Default implementation - override for specific neurons
        params = self.count_parameters()
        batch_size = input_size[0] if len(input_size) > 0 else 1
        
        return {
            'flops': params * batch_size * 2,  # Rough estimate
            'memory': params * 4,  # 4 bytes per float32
            'latency': 0.0  # Unknown without profiling
        }
    
    def visualize_activation(
        self,
        x: torch.Tensor,
        save_path: Optional[str] = None
    ) -> Any:
        """
        Visualize neuron activation patterns.
        
        Args:
            x: Input tensor
            save_path: Optional path to save visualization
            
        Returns:
            Visualization object (matplotlib figure or similar)
        """
        # Default implementation - override for specific visualizations
        import matplotlib.pyplot as plt
        
        with torch.no_grad():
            output, _ = self.forward(x)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(output.cpu().numpy().flatten(), bins=50)
        ax.set_title(f"{self._neuron_type} Activation Distribution")
        ax.set_xlabel("Activation Value")
        ax.set_ylabel("Frequency")
        
        if save_path:
            plt.savefig(save_path)
        
        return fig
    
    def get_gradient_flow(self) -> Dict[str, torch.Tensor]:
        """
        Get gradient flow information for analysis.
        
        Returns:
            Dictionary mapping parameter names to gradient norms
        """
        grad_flow = {}
        for name, param in self.named_parameters():
            if param.grad is not None:
                grad_flow[name] = param.grad.norm().item()
        return grad_flow
    
    def __repr__(self) -> str:
        """String representation of neuron."""
        info = self.get_info()
        return (
            f"{self.__class__.__name__}(\n"
            f"  type={info.get('type', 'unknown')},\n"
            f"  parameters={self.count_parameters():,},\n"
            f"  stateful={info.get('stateful', False)}\n"
            f")"
        )


class NeuronRegistry:
    """
    Registry for managing different neuron types.
    
    Allows dynamic registration and retrieval of neuron implementations.
    """
    
    _registry = {}
    
    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a neuron type.
        
        Usage:
            @NeuronRegistry.register('my_neuron')
            class MyNeuron(BaseNeuron):
                ...
        """
        def decorator(neuron_class):
            if not issubclass(neuron_class, BaseNeuron):
                raise TypeError(
                    f"{neuron_class.__name__} must inherit from BaseNeuron"
                )
            cls._registry[name] = neuron_class
            return neuron_class
        return decorator
    
    @classmethod
    def get(cls, name: str) -> type:
        """
        Get neuron class by name.
        
        Args:
            name: Registered neuron name
            
        Returns:
            Neuron class
        """
        if name not in cls._registry:
            raise ValueError(
                f"Neuron '{name}' not found. Available: {list(cls._registry.keys())}"
            )
        return cls._registry[name]
    
    @classmethod
    def list_available(cls) -> list:
        """
        List all available neuron types.
        
        Returns:
            List of registered neuron names
        """
        return list(cls._registry.keys())
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseNeuron:
        """
        Create neuron instance by name.
        
        Args:
            name: Registered neuron name
            **kwargs: Arguments for neuron constructor
            
        Returns:
            Neuron instance
        """
        neuron_class = cls.get(name)
        return neuron_class(**kwargs)


# Example usage and testing
if __name__ == "__main__":
    # Example: Simple neuron implementation
    @NeuronRegistry.register('simple')
    class SimpleNeuron(BaseNeuron):
        def __init__(self, input_size: int, output_size: int):
            super().__init__()
            self._neuron_type = "simple"
            self.linear = nn.Linear(input_size, output_size)
            self.activation = nn.Tanh()
        
        def forward(self, x, state=None, **kwargs):
            output = self.activation(self.linear(x))
            return output, None
        
        def get_info(self):
            return {
                'type': 'simple',
                'parameters': self.count_parameters(),
                'stateful': False,
                'complexity': 'O(n)',
                'properties': ['feedforward', 'nonlinear']
            }
    
    # Test
    print("Available neurons:", NeuronRegistry.list_available())
    
    neuron = NeuronRegistry.create('simple', input_size=10, output_size=5)
    print(neuron)
    
    x = torch.randn(2, 10)
    output, state = neuron(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Info: {neuron.get_info()}")
    
    print("\n✅ Base neuron system test passed!")
