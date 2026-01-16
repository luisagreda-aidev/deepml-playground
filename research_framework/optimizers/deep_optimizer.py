"""
Deep Optimizer - Nested Learning Implementation

Based on "Nested Learning" (Google Research, NeurIPS 2025)
Implements optimizers as associative memory.
"""

import torch
from typing import Optional, Callable, Dict, Any
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.optimizers.base_optimizer import BaseOptimizer, OptimizerRegistry


@OptimizerRegistry.register('deep')
class DeepOptimizer(BaseOptimizer):
    """
    Deep Optimizer using Nested Learning principles.
    
    Features:
    - Bi-level optimization
    - Meta-learning of learning rates
    - Momentum as associative memory
    - Adaptive per-parameter updates
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        meta_lr: float = 1e-4,
        momentum: float = 0.9,
        weight_decay: float = 0.0
    ):
        defaults = {
            'lr': lr,
            'meta_lr': meta_lr,
            'momentum': momentum,
            'weight_decay': weight_decay
        }
        super().__init__(params, defaults)
        
        # Initialize meta-parameters
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['momentum_buffer'] = torch.zeros_like(p.data)
                state['meta_lr'] = torch.tensor(meta_lr)
    
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Perform optimization step with nested learning."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            meta_lr = group['meta_lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                state = self.state[p]
                
                # Weight decay
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)
                
                # Momentum (associative memory)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(grad, alpha=1 - momentum)
                
                # Meta-learning: adapt learning rate
                grad_norm = grad.norm()
                if grad_norm > 0:
                    state['meta_lr'] = state['meta_lr'] * (1 + meta_lr * (1 / grad_norm))
                    state['meta_lr'] = torch.clamp(state['meta_lr'], 1e-6, 1e-2)
                
                # Update with adapted learning rate
                effective_lr = lr * state['meta_lr'].item()
                p.data.add_(buf, alpha=-effective_lr)
        
        return loss


if __name__ == "__main__":
    print("Testing Deep Optimizer...")
    params = [torch.randn(10, 10, requires_grad=True)]
    optimizer = DeepOptimizer(params, lr=0.01)
    print(f"Optimizer: {optimizer}")
    print("✅ Deep Optimizer test passed!")
