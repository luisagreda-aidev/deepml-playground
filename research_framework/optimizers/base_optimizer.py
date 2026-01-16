"""
Base Optimizer Class

Abstract interface for all custom optimizers in the research framework.
"""

import torch
import torch.optim as optim
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable
import copy


class BaseOptimizer(ABC):
    """
    Abstract base class for all optimizer implementations.
    
    Provides a unified interface for:
    - Standard optimization
    - Meta-learning
    - Nested optimization
    - Adaptive methods
    """
    
    def __init__(self, params, defaults: Dict[str, Any]):
        """
        Initialize optimizer.
        
        Args:
            params: Model parameters to optimize
            defaults: Default hyperparameters
        """
        self.defaults = defaults
        self.state = {}
        
        # Convert params to list if needed
        if isinstance(params, torch.Tensor):
            params = [params]
        elif not isinstance(params, list):
            params = list(params)
        
        self.param_groups = [{'params': params, **defaults}]
        
        # Initialize state for each parameter
        for group in self.param_groups:
            for p in group['params']:
                if p.requires_grad:
                    self.state[p] = {}
    
    @abstractmethod
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """
        Perform a single optimization step.
        
        Args:
            closure: Optional closure that reevaluates the model and returns loss
            
        Returns:
            Loss value if closure is provided
        """
        pass
    
    def zero_grad(self):
        """Zero out gradients of all parameters."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.grad.detach_()
                    p.grad.zero_()
    
    def state_dict(self) -> Dict[str, Any]:
        """
        Get optimizer state dictionary.
        
        Returns:
            State dictionary
        """
        return {
            'state': self.state,
            'param_groups': self.param_groups
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        """
        Load optimizer state dictionary.
        
        Args:
            state_dict: State dictionary to load
        """
        self.state = state_dict['state']
        self.param_groups = state_dict['param_groups']
    
    def get_lr(self) -> List[float]:
        """
        Get current learning rates.
        
        Returns:
            List of learning rates for each parameter group
        """
        return [group['lr'] for group in self.param_groups]
    
    def set_lr(self, lr: float):
        """
        Set learning rate for all parameter groups.
        
        Args:
            lr: New learning rate
        """
        for group in self.param_groups:
            group['lr'] = lr
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get optimizer information.
        
        Returns:
            Dictionary with optimizer info
        """
        return {
            'type': self.__class__.__name__,
            'num_param_groups': len(self.param_groups),
            'total_params': sum(
                sum(p.numel() for p in group['params'])
                for group in self.param_groups
            ),
            'defaults': self.defaults
        }
    
    def __repr__(self) -> str:
        """String representation."""
        info = self.get_info()
        return (
            f"{info['type']}(\n"
            f"  param_groups={info['num_param_groups']},\n"
            f"  total_params={info['total_params']:,},\n"
            f"  defaults={info['defaults']}\n"
            f")"
        )


class OptimizerRegistry:
    """
    Registry for managing different optimizer types.
    
    Allows dynamic registration and retrieval of optimizer implementations.
    """
    
    _registry = {}
    
    @classmethod
    def register(cls, name: str):
        """
        Decorator to register an optimizer type.
        
        Usage:
            @OptimizerRegistry.register('my_optimizer')
            class MyOptimizer(BaseOptimizer):
                ...
        """
        def decorator(optimizer_class):
            if not issubclass(optimizer_class, BaseOptimizer):
                raise TypeError(
                    f"{optimizer_class.__name__} must inherit from BaseOptimizer"
                )
            cls._registry[name] = optimizer_class
            return optimizer_class
        return decorator
    
    @classmethod
    def get(cls, name: str) -> type:
        """
        Get optimizer class by name.
        
        Args:
            name: Registered optimizer name
            
        Returns:
            Optimizer class
        """
        if name not in cls._registry:
            raise ValueError(
                f"Optimizer '{name}' not found. Available: {list(cls._registry.keys())}"
            )
        return cls._registry[name]
    
    @classmethod
    def list_available(cls) -> List[str]:
        """
        List all available optimizer types.
        
        Returns:
            List of registered optimizer names
        """
        return list(cls._registry.keys())
    
    @classmethod
    def create(cls, name: str, params, **kwargs) -> BaseOptimizer:
        """
        Create optimizer instance by name.
        
        Args:
            name: Registered optimizer name
            params: Model parameters
            **kwargs: Optimizer-specific arguments
            
        Returns:
            Optimizer instance
        """
        optimizer_class = cls.get(name)
        return optimizer_class(params, **kwargs)


# Test
if __name__ == "__main__":
    print("Testing Base Optimizer...")
    
    # Create a simple optimizer for testing
    @OptimizerRegistry.register('test_sgd')
    class TestSGD(BaseOptimizer):
        def __init__(self, params, lr=0.01):
            defaults = {'lr': lr}
            super().__init__(params, defaults)
        
        def step(self, closure=None):
            loss = None
            if closure is not None:
                loss = closure()
            
            for group in self.param_groups:
                lr = group['lr']
                for p in group['params']:
                    if p.grad is None:
                        continue
                    p.data.add_(p.grad.data, alpha=-lr)
            
            return loss
    
    # Test
    print("Available optimizers:", OptimizerRegistry.list_available())
    
    # Create test parameters
    params = [torch.randn(10, 10, requires_grad=True)]
    
    # Create optimizer
    optimizer = OptimizerRegistry.create('test_sgd', params, lr=0.01)
    print(f"\nOptimizer: {optimizer}")
    
    # Test step
    loss = (params[0] ** 2).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    print("\n✅ Base Optimizer test passed!")
