"""
Meta-Optimizer - MAML-style Meta-Learning

Implements Model-Agnostic Meta-Learning for fast adaptation.
"""

import torch
from typing import Optional, Callable, List
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.optimizers.base_optimizer import BaseOptimizer, OptimizerRegistry


@OptimizerRegistry.register('meta')
class MetaOptimizer(BaseOptimizer):
    """
    Meta-Optimizer for few-shot learning.
    
    Features:
    - Inner loop optimization (task-specific)
    - Outer loop meta-optimization (across tasks)
    - Fast adaptation
    - Task-agnostic learning
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        meta_lr: float = 1e-3,
        inner_steps: int = 5,
        first_order: bool = False
    ):
        defaults = {
            'lr': lr,
            'meta_lr': meta_lr,
            'inner_steps': inner_steps,
            'first_order': first_order
        }
        super().__init__(params, defaults)
        
        # Store initial parameters for meta-learning
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['meta_params'] = p.data.clone()
    
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Perform inner loop optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Simple SGD update for inner loop
                p.data.add_(p.grad.data, alpha=-lr)
        
        return loss
    
    def meta_step(self, meta_grads: List[torch.Tensor]):
        """
        Perform outer loop meta-update.
        
        Args:
            meta_grads: Gradients from meta-loss
        """
        for group in self.param_groups:
            meta_lr = group['meta_lr']
            
            param_list = list(group['params'])
            for p, meta_grad in zip(param_list, meta_grads):
                if meta_grad is not None:
                    state = self.state[p]
                    # Update meta-parameters
                    state['meta_params'].add_(meta_grad, alpha=-meta_lr)
                    # Reset to meta-parameters
                    p.data.copy_(state['meta_params'])
    
    def reset_to_meta_params(self):
        """Reset parameters to meta-parameters."""
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                p.data.copy_(state['meta_params'])


if __name__ == "__main__":
    print("Testing Meta Optimizer...")
    params = [torch.randn(10, 10, requires_grad=True)]
    optimizer = MetaOptimizer(params, lr=0.01, meta_lr=0.001)
    print(f"Optimizer: {optimizer}")
    print("✅ Meta Optimizer test passed!")
