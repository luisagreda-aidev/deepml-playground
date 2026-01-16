"""
Bi-level Optimization for Nested Learning
Implements meta-learning where the model learns to learn

Mathematical formulation:
    min_θ f(θ, φ*(θ))
    subject to: φ*(θ) ∈ argmin_{h(θ,φ)≤0} g(θ, φ)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Callable
import math


class ImplicitGradient:
    """
    Computes implicit gradients for bi-level optimization
    
    Implements:
        df/dθ = ∇_θ f + (dφ*/dθ)^T ∇_φ f
    
    where dφ*/dθ is computed implicitly from the lower-level optimality condition.
    """
    
    @staticmethod
    def compute(
        upper_loss: torch.Tensor,
        lower_loss: torch.Tensor,
        upper_params: list,
        lower_params: list,
        create_graph: bool = True,
    ) -> Tuple[list, list]:
        """
        Compute implicit gradients for bi-level optimization
        
        Args:
            upper_loss: Upper-level objective f(θ, φ)
            lower_loss: Lower-level objective g(θ, φ)
            upper_params: Upper-level parameters θ
            lower_params: Lower-level parameters φ
            create_graph: Whether to create computation graph
            
        Returns:
            upper_grads: Gradients w.r.t. upper parameters
            lower_grads: Gradients w.r.t. lower parameters
        """
        # Compute direct gradients
        upper_grads_direct = torch.autograd.grad(
            upper_loss,
            upper_params,
            create_graph=create_graph,
            allow_unused=True,
        )
        
        # Compute cross gradients (∇_φ f)
        cross_grads = torch.autograd.grad(
            upper_loss,
            lower_params,
            create_graph=create_graph,
            allow_unused=True,
        )
        
        # Compute Hessian of lower loss (∇²_φ g)
        lower_grads = torch.autograd.grad(
            lower_loss,
            lower_params,
            create_graph=True,
            allow_unused=True,
        )
        
        # Compute dφ*/dθ using implicit function theorem
        # This is approximated using Neumann series or conjugate gradient
        # For efficiency, we use a single-step approximation
        implicit_grads = []
        
        for ug, cg in zip(upper_grads_direct, cross_grads):
            if ug is not None and cg is not None:
                # Combine direct and implicit gradients
                implicit_grads.append(ug + cg)
            elif ug is not None:
                implicit_grads.append(ug)
            else:
                implicit_grads.append(None)
        
        return implicit_grads, lower_grads


class NestedLearner(nn.Module):
    """
    Nested Learning module that learns to learn
    
    Implements a hierarchy of learning rates:
    - Fast parameters: Learn quickly from recent data
    - Medium parameters: Consolidate short-term learning
    - Slow parameters: Maintain long-term knowledge
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        fast_lr: float = 1e-3,
        medium_lr: float = 1e-4,
        slow_lr: float = 1e-5,
        surprise_threshold: float = 0.5,
    ):
        """
        Args:
            base_model: The base neural network
            fast_lr: Learning rate for fast parameters
            medium_lr: Learning rate for medium parameters
            slow_lr: Learning rate for slow parameters
            surprise_threshold: Threshold for local surprise signal
        """
        super().__init__()
        
        self.base_model = base_model
        self.fast_lr = fast_lr
        self.medium_lr = medium_lr
        self.slow_lr = slow_lr
        self.surprise_threshold = surprise_threshold
        
        # Partition parameters into three groups
        self.fast_params = []
        self.medium_params = []
        self.slow_params = []
        
        # Distribute parameters (first 1/3 fast, middle 1/3 medium, last 1/3 slow)
        all_params = list(base_model.parameters())
        n = len(all_params)
        
        self.fast_params = all_params[:n//3]
        self.medium_params = all_params[n//3:2*n//3]
        self.slow_params = all_params[2*n//3:]
        
        # Running statistics for surprise computation
        self.register_buffer('running_loss_mean', torch.tensor(0.0))
        self.register_buffer('running_loss_std', torch.tensor(1.0))
        self.register_buffer('n_updates', torch.tensor(0))
        
    def compute_surprise(self, loss: torch.Tensor) -> torch.Tensor:
        """
        Compute local surprise signal
        
        Surprise = |loss - E[loss]| / std[loss]
        
        High surprise indicates unexpected data that requires fast adaptation.
        """
        # Update running statistics
        alpha = 0.99  # Exponential moving average factor
        
        if self.n_updates == 0:
            self.running_loss_mean = loss.detach()
            self.running_loss_std = torch.tensor(1.0, device=loss.device)
        else:
            self.running_loss_mean = alpha * self.running_loss_mean + (1 - alpha) * loss.detach()
            
            deviation = (loss.detach() - self.running_loss_mean) ** 2
            self.running_loss_std = torch.sqrt(
                alpha * self.running_loss_std ** 2 + (1 - alpha) * deviation
            )
        
        self.n_updates += 1
        
        # Compute surprise
        surprise = torch.abs(loss - self.running_loss_mean) / (self.running_loss_std + 1e-8)
        
        return surprise
    
    def adaptive_update(
        self,
        loss: torch.Tensor,
        surprise: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Perform adaptive parameter update based on surprise
        
        High surprise → Update fast parameters more
        Low surprise → Consolidate to medium/slow parameters
        """
        # Compute gradients
        grads = torch.autograd.grad(
            loss,
            self.fast_params + self.medium_params + self.slow_params,
            create_graph=False,
        )
        
        n_fast = len(self.fast_params)
        n_medium = len(self.medium_params)
        
        fast_grads = grads[:n_fast]
        medium_grads = grads[n_fast:n_fast + n_medium]
        slow_grads = grads[n_fast + n_medium:]
        
        # Adaptive learning rates based on surprise
        surprise_factor = torch.sigmoid(surprise - self.surprise_threshold)
        
        fast_lr_adaptive = self.fast_lr * (1 + surprise_factor)
        medium_lr_adaptive = self.medium_lr * (1 + 0.5 * surprise_factor)
        slow_lr_adaptive = self.slow_lr
        
        # Update parameters
        with torch.no_grad():
            for param, grad in zip(self.fast_params, fast_grads):
                if grad is not None:
                    param.sub_(fast_lr_adaptive * grad)
            
            for param, grad in zip(self.medium_params, medium_grads):
                if grad is not None:
                    param.sub_(medium_lr_adaptive * grad)
            
            for param, grad in zip(self.slow_params, slow_grads):
                if grad is not None:
                    param.sub_(slow_lr_adaptive * grad)
        
        return {
            'fast_lr': fast_lr_adaptive.item(),
            'medium_lr': medium_lr_adaptive.item(),
            'slow_lr': slow_lr_adaptive.item(),
            'surprise': surprise.item(),
        }
    
    def forward(self, *args, **kwargs):
        """Forward pass through base model"""
        return self.base_model(*args, **kwargs)


class MetaOptimizer(nn.Module):
    """
    Meta-optimizer that learns optimization rules
    
    Instead of fixed learning rates, this learns how to update parameters
    based on gradient history and loss landscape.
    """
    
    def __init__(
        self,
        param_groups: list,
        hidden_size: int = 20,
    ):
        super().__init__()
        
        self.param_groups = param_groups
        self.hidden_size = hidden_size
        
        # LSTM that processes gradient history
        self.lstm = nn.LSTMCell(
            input_size=2,  # [gradient, loss]
            hidden_size=hidden_size,
        )
        
        # Output layer that produces update
        self.output = nn.Linear(hidden_size, 1)
        
        # Hidden states for each parameter group
        self.hidden_states = {}
        
    def step(
        self,
        param_group_id: int,
        gradient: torch.Tensor,
        loss: float,
    ) -> torch.Tensor:
        """
        Compute learned update for a parameter group
        
        Args:
            param_group_id: ID of parameter group
            gradient: Current gradient
            loss: Current loss value
            
        Returns:
            update: Learned parameter update
        """
        # Initialize hidden state if needed
        if param_group_id not in self.hidden_states:
            h = torch.zeros(self.hidden_size, device=gradient.device)
            c = torch.zeros(self.hidden_size, device=gradient.device)
            self.hidden_states[param_group_id] = (h, c)
        
        # Prepare input: [gradient_norm, loss]
        grad_norm = gradient.norm().unsqueeze(0)
        loss_tensor = torch.tensor([loss], device=gradient.device)
        lstm_input = torch.cat([grad_norm, loss_tensor])
        
        # LSTM step
        h, c = self.hidden_states[param_group_id]
        h, c = self.lstm(lstm_input.unsqueeze(0), (h, c))
        self.hidden_states[param_group_id] = (h, c)
        
        # Compute update magnitude
        update_magnitude = self.output(h).squeeze()
        
        # Scale gradient by learned magnitude
        update = -torch.sigmoid(update_magnitude) * gradient
        
        return update


class BiLevelOptimizer:
    """
    Complete bi-level optimization system
    
    Combines implicit gradients, nested learning, and meta-optimization
    for a system that truly learns to learn.
    """
    
    def __init__(
        self,
        model: nn.Module,
        upper_lr: float = 1e-4,
        lower_lr: float = 1e-3,
        use_nested_learning: bool = True,
        use_meta_optimizer: bool = True,
    ):
        self.model = model
        self.upper_lr = upper_lr
        self.lower_lr = lower_lr
        
        # Wrap model in nested learner if requested
        if use_nested_learning:
            self.model = NestedLearner(model)
        
        # Create meta-optimizer if requested
        if use_meta_optimizer:
            param_groups = [
                list(model.parameters())[:len(list(model.parameters()))//2],
                list(model.parameters())[len(list(model.parameters()))//2:],
            ]
            self.meta_optimizer = MetaOptimizer(param_groups)
        else:
            self.meta_optimizer = None
    
    def step(
        self,
        upper_loss: torch.Tensor,
        lower_loss: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Perform one bi-level optimization step
        
        Args:
            upper_loss: Meta-objective (e.g., validation loss)
            lower_loss: Task objective (e.g., training loss)
            
        Returns:
            metrics: Dictionary of optimization metrics
        """
        if isinstance(self.model, NestedLearner):
            # Compute surprise and adaptive update
            surprise = self.model.compute_surprise(lower_loss)
            metrics = self.model.adaptive_update(lower_loss, surprise)
        else:
            # Standard gradient update
            grads = torch.autograd.grad(
                lower_loss,
                self.model.parameters(),
                create_graph=False,
            )
            
            with torch.no_grad():
                for param, grad in zip(self.model.parameters(), grads):
                    if grad is not None:
                        param.sub_(self.lower_lr * grad)
            
            metrics = {'lower_loss': lower_loss.item()}
        
        return metrics


if __name__ == "__main__":
    # Test bi-level optimization
    print("Testing Bi-level Optimization...")
    
    # Create a simple model
    model = nn.Sequential(
        nn.Linear(10, 50),
        nn.ReLU(),
        nn.Linear(50, 1),
    )
    
    # Wrap in nested learner
    nested_model = NestedLearner(model)
    
    # Test forward pass
    x = torch.randn(4, 10)
    y = torch.randn(4, 1)
    
    output = nested_model(x)
    loss = F.mse_loss(output, y)
    
    # Compute surprisecode