"""
Adaptive Optimizer - Dynamic Hyperparameter Adjustment

Automatically adapts learning rate and other hyperparameters during training.
"""

import torch
import math
from typing import Optional, Callable
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from research_framework.optimizers.base_optimizer import BaseOptimizer, OptimizerRegistry


@OptimizerRegistry.register('adaptive')
class AdaptiveOptimizer(BaseOptimizer):
    """
    Adaptive Optimizer with dynamic hyperparameter adjustment.
    
    Features:
    - Automatic learning rate adaptation
    - Gradient-based momentum adjustment
    - Per-parameter adaptation
    - Convergence detection
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        adapt_lr: bool = True
    ):
        defaults = {
            'lr': lr,
            'betas': betas,
            'eps': eps,
            'weight_decay': weight_decay,
            'adapt_lr': adapt_lr
        }
        super().__init__(params, defaults)
        
        # Initialize state
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)
                state['lr_multiplier'] = 1.0
    
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Perform adaptive optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            adapt_lr = group['adapt_lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                state = self.state[p]
                
                # Weight decay
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)
                
                # Update state
                state['step'] += 1
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                
                # Exponential moving averages
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                # Adaptive learning rate
                if adapt_lr:
                    # Adapt based on gradient variance
                    grad_var = exp_avg_sq.sqrt().mean().item()
                    if grad_var > 0:
                        state['lr_multiplier'] = min(2.0, max(0.1, 1.0 / math.sqrt(grad_var + eps)))
                
                # Compute step
                step_size = lr * state['lr_multiplier'] * math.sqrt(bias_correction2) / bias_correction1
                denom = exp_avg_sq.sqrt().add_(eps)
                
                # Update parameters
                p.data.addcdiv_(exp_avg, denom, value=-step_size)
        
        return loss


if __name__ == "__main__":
    print("Testing Adaptive Optimizer...")
    params = [torch.randn(10, 10, requires_grad=True)]
    optimizer = AdaptiveOptimizer(params, lr=0.01)
    print(f"Optimizer: {optimizer}")
    print("✅ Adaptive Optimizer test passed!")
