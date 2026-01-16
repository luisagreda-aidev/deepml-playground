"""
Mono-Forward Training Algorithm
Training without global backpropagation

Each layer learns with local objectives, eliminating the need to store
all activations and enabling true online learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict
import math


class LocalLearningLayer(nn.Module):
    """
    Layer that learns with local objective (no global backprop)
    
    Uses Forward-Forward algorithm or similar local learning rules.
    Each layer has its own objective and learns independently.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        learning_rate: float = 1e-3,
        threshold: float = 2.0,
        use_positive_negative: bool = True,
    ):
        """
        Args:
            input_size: Input dimension
            output_size: Output dimension
            learning_rate: Local learning rate
            threshold: Threshold for goodness function
            use_positive_negative: Use positive/negative samples
        """
        super().__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.use_positive_negative = use_positive_negative
        
        # Layer parameters
        self.weight = nn.Parameter(torch.randn(output_size, input_size) * 0.01)
        self.bias = nn.Parameter(torch.zeros(output_size))
        
        # Normalization
        self.norm = nn.LayerNorm(output_size)
        
    def forward(self, x: torch.Tensor, is_positive: bool = True) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input (B, input_size)
            is_positive: Whether this is a positive sample
            
        Returns:
            output: Activated output (B, output_size)
        """
        # Linear transformation
        h = F.linear(x, self.weight, self.bias)
        
        # Normalize
        h = self.norm(h)
        
        # Activation
        h = F.relu(h)
        
        return h
    
    def goodness(self, h: torch.Tensor) -> torch.Tensor:
        """
        Compute goodness of representation
        
        Goodness = sum of squared activations
        High goodness = good representation
        """
        return (h ** 2).sum(dim=-1)
    
    def local_loss(
        self,
        x_pos: torch.Tensor,
        x_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute local loss for this layer
        
        Args:
            x_pos: Positive samples
            x_neg: Negative samples (optional)
            
        Returns:
            loss: Local loss value
        """
        # Forward pass on positive samples
        h_pos = self.forward(x_pos, is_positive=True)
        goodness_pos = self.goodness(h_pos)
        
        # Loss: encourage high goodness for positive samples
        loss_pos = F.relu(self.threshold - goodness_pos).mean()
        
        if x_neg is not None and self.use_positive_negative:
            # Forward pass on negative samples
            h_neg = self.forward(x_neg, is_positive=False)
            goodness_neg = self.goodness(h_neg)
            
            # Loss: encourage low goodness for negative samples
            loss_neg = F.relu(goodness_neg - self.threshold).mean()
            
            loss = loss_pos + loss_neg
        else:
            loss = loss_pos
        
        return loss
    
    def local_update(
        self,
        x_pos: torch.Tensor,
        x_neg: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Perform local parameter update
        
        Args:
            x_pos: Positive samples
            x_neg: Negative samples
            
        Returns:
            metrics: Update metrics
        """
        # Compute local loss
        loss = self.local_loss(x_pos, x_neg)
        
        # Compute gradients
        grads = torch.autograd.grad(
            loss,
            [self.weight, self.bias],
            create_graph=False,
        )
        
        # Update parameters
        with torch.no_grad():
            self.weight.sub_(self.learning_rate * grads[0])
            self.bias.sub_(self.learning_rate * grads[1])
        
        return {
            'loss': loss.item(),
            'weight_norm': self.weight.norm().item(),
        }


class MonoForwardNetwork(nn.Module):
    """
    Complete network trained with Mono-Forward algorithm
    
    Each layer learns independently with local objectives.
    No global backpropagation required.
    """
    
    def __init__(
        self,
        layer_sizes: List[int],
        learning_rate: float = 1e-3,
        threshold: float = 2.0,
    ):
        """
        Args:
            layer_sizes: List of layer sizes [input, hidden1, hidden2, ..., output]
            learning_rate: Learning rate for all layers
            threshold: Goodness threshold
        """
        super().__init__()
        
        self.layer_sizes = layer_sizes
        
        # Create local learning layers
        self.layers = nn.ModuleList([
            LocalLearningLayer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i + 1],
                learning_rate=learning_rate,
                threshold=threshold,
            )
            for i in range(len(layer_sizes) - 1)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all layers
        """
        h = x
        for layer in self.layers:
            h = layer(h)
        return h
    
    def train_step(
        self,
        x_pos: torch.Tensor,
        x_neg: Optional[torch.Tensor] = None,
    ) -> Dict[str, List[float]]:
        """
        Training step with local updates for each layer
        
        Args:
            x_pos: Positive samples
            x_neg: Negative samples
            
        Returns:
            metrics: Metrics for each layer
        """
        metrics = {
            'losses': [],
            'weight_norms': [],
        }
        
        # Forward pass and local updates layer by layer
        h_pos = x_pos
        h_neg = x_neg if x_neg is not None else None
        
        for i, layer in enumerate(self.layers):
            # Local update for this layer
            layer_metrics = layer.local_update(h_pos, h_neg)
            
            metrics['losses'].append(layer_metrics['loss'])
            metrics['weight_norms'].append(layer_metrics['weight_norm'])
            
            # Forward to next layer (detach to prevent global backprop)
            with torch.no_grad():
                h_pos = layer(h_pos)
                if h_neg is not None:
                    h_neg = layer(h_neg)
        
        return metrics


class HybridMonoForward(nn.Module):
    """
    Hybrid approach: Mono-Forward for hidden layers, standard backprop for output
    
    This combines the efficiency of local learning with the precision of
    supervised learning for the final layer.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        output_size: int,
        local_lr: float = 1e-3,
        global_lr: float = 1e-4,
    ):
        super().__init__()
        
        # Local learning layers
        layer_sizes = [input_size] + hidden_sizes
        self.local_layers = nn.ModuleList([
            LocalLearningLayer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i + 1],
                learning_rate=local_lr,
            )
            for i in range(len(layer_sizes) - 1)
        ])
        
        # Output layer (trained with standard backprop)
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)
        
        # Optimizer for output layer
        self.output_optimizer = torch.optim.Adam(
            self.output_layer.parameters(),
            lr=global_lr,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        """
        # Through local layers
        h = x
        for layer in self.local_layers:
            h = layer(h)
        
        # Through output layer
        output = self.output_layer(h)
        
        return output
    
    def train_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        x_neg: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Hybrid training step
        
        Args:
            x: Input
            y: Target labels
            x_neg: Negative samples for local learning
            
        Returns:
            metrics: Training metrics
        """
        # 1. Local updates for hidden layers
        h_pos = x
        h_neg = x_neg if x_neg is not None else None
        
        local_losses = []
        
        for layer in self.local_layers:
            # Local update
            layer_metrics = layer.local_update(h_pos, h_neg)
            local_losses.append(layer_metrics['loss'])
            
            # Forward (detached)
            with torch.no_grad():
                h_pos = layer(h_pos)
                if h_neg is not None:
                    h_neg = layer(h_neg)
        
        # 2. Global update for output layer
        # Forward through output layer
        output = self.output_layer(h_pos.detach())
        
        # Compute supervised loss
        if y.dim() == 1:
            # Classification
            output_loss = F.cross_entropy(output, y)
        else:
            # Regression
            output_loss = F.mse_loss(output, y)
        
        # Backprop and update output layer
        self.output_optimizer.zero_grad()
        output_loss.backward()
        self.output_optimizer.step()
        
        return {
            'local_loss_mean': sum(local_losses) / len(local_losses),
            'output_loss': output_loss.item(),
        }


if __name__ == "__main__":
    # Test Mono-Forward training
    print("Testing Mono-Forward Training...")
    
    # Create network
    model = MonoForwardNetwork(
        layer_sizes=[784, 500, 500, 10],
        learning_rate=1e-3,
    )
    
    # Create dummy data
    batch_size = 32
    x_pos = torch.randn(batch_size, 784)
    x_neg = torch.randn(batch_size, 784)
    
    # Training step
    metrics = model.train_step(x_pos, x_neg)
    
    print(f"Layer losses: {metrics['losses']}")
    print(f"Weight norms: {metrics['weight_norms']}")
    
    # Test hybrid approach
    print("\nTesting Hybrid Mono-Forward...")
    
    hybrid_model = HybridMonoForward(
        input_size=784,
        hidden_sizes=[500, 500],
        output_size=10,
    )
    
    y = torch.randint(0, 10, (batch_size,))
    hybrid_metrics = hybrid_model.train_step(x_pos, y, x_neg)
    
    print(f"Hybrid metrics: {hybrid_metrics}")
    
    print("\n✅ Mono-Forward training test passed!")
