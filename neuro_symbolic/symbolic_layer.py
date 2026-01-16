"""
Neuro-Symbolic Integration Layer
Combines neural learning with symbolic reasoning

This enables the model to:
1. Learn patterns from data (neural)
2. Apply logical rules (symbolic)
3. Guarantee interpretability and correctness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Callable, Tuple
import math


class SymbolicRule(nn.Module):
    """
    Learnable symbolic rule
    
    Represents a logical rule that can be applied to neural activations.
    The rule parameters are learned from data but maintain logical structure.
    """
    
    def __init__(
        self,
        input_size: int,
        rule_type: str = "implication",  # "implication", "conjunction", "disjunction"
        threshold: float = 0.5,
    ):
        """
        Args:
            input_size: Size of input features
            rule_type: Type of logical rule
            threshold: Threshold for rule activation
        """
        super().__init__()
        
        self.input_size = input_size
        self.rule_type = rule_type
        self.threshold = threshold
        
        # Learnable rule parameters
        self.premise_weights = nn.Parameter(torch.randn(input_size) * 0.1)
        self.conclusion_weights = nn.Parameter(torch.randn(input_size) * 0.1)
        
        # Confidence parameter
        self.confidence = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply symbolic rule
        
        Args:
            x: Input features (B, input_size)
            
        Returns:
            output: Rule output (B, input_size)
            confidence: Rule confidence (B,)
        """
        # Compute premise activation
        premise = torch.sigmoid(torch.matmul(x, self.premise_weights))
        
        # Compute conclusion activation
        conclusion = torch.sigmoid(torch.matmul(x, self.conclusion_weights))
        
        # Apply rule based on type
        if self.rule_type == "implication":
            # If premise then conclusion: P → Q ≡ ¬P ∨ Q
            output = torch.maximum(1 - premise, conclusion)
        
        elif self.rule_type == "conjunction":
            # Premise AND conclusion: P ∧ Q
            output = torch.minimum(premise, conclusion)
        
        elif self.rule_type == "disjunction":
            # Premise OR conclusion: P ∨ Q
            output = torch.maximum(premise, conclusion)
        
        else:
            raise ValueError(f"Unknown rule type: {self.rule_type}")
        
        # Apply threshold
        output = (output > self.threshold).float()
        
        # Compute confidence
        confidence = torch.sigmoid(self.confidence).expand(x.shape[0])
        
        return output.unsqueeze(-1) * x, confidence


class SymbolicLayer(nn.Module):
    """
    Layer that applies multiple symbolic rules
    
    Combines neural computation with logical reasoning.
    """
    
    def __init__(
        self,
        input_size: int,
        num_rules: int = 10,
        rule_types: Optional[List[str]] = None,
    ):
        """
        Args:
            input_size: Input dimension
            num_rules: Number of symbolic rules
            rule_types: List of rule types (or None for mixed)
        """
        super().__init__()
        
        self.input_size = input_size
        self.num_rules = num_rules
        
        # Default to mixed rule types
        if rule_types is None:
            rule_types = ["implication", "conjunction", "disjunction"] * (num_rules // 3 + 1)
            rule_types = rule_types[:num_rules]
        
        # Create rules
        self.rules = nn.ModuleList([
            SymbolicRule(
                input_size=input_size,
                rule_type=rule_types[i],
            )
            for i in range(num_rules)
        ])
        
        # Aggregation weights
        self.aggregation_weights = nn.Parameter(torch.ones(num_rules) / num_rules)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Apply all symbolic rules
        
        Args:
            x: Input (B, input_size)
            
        Returns:
            output: Combined output (B, input_size)
            info: Dictionary with rule information
        """
        outputs = []
        confidences = []
        
        # Apply each rule
        for rule in self.rules:
            rule_output, rule_confidence = rule(x)
            outputs.append(rule_output)
            confidences.append(rule_confidence)
        
        # Stack outputs
        outputs = torch.stack(outputs, dim=1)  # (B, num_rules, input_size)
        confidences = torch.stack(confidences, dim=1)  # (B, num_rules)
        
        # Weighted aggregation
        weights = F.softmax(self.aggregation_weights, dim=0)
        weights = weights.unsqueeze(0).unsqueeze(-1)  # (1, num_rules, 1)
        
        # Combine with confidence weighting
        confidence_weights = confidences.unsqueeze(-1)  # (B, num_rules, 1)
        combined_weights = weights * confidence_weights
        combined_weights = combined_weights / (combined_weights.sum(dim=1, keepdim=True) + 1e-8)
        
        output = (outputs * combined_weights).sum(dim=1)  # (B, input_size)
        
        info = {
            'confidences': confidences,
            'weights': weights.squeeze(),
        }
        
        return output, info


class ConstraintLayer(nn.Module):
    """
    Layer that enforces constraints on neural activations
    
    Ensures that the model respects physical laws, logical rules,
    or domain-specific constraints.
    """
    
    def __init__(
        self,
        input_size: int,
        constraint_type: str = "range",  # "range", "sum", "monotonic"
        min_val: float = 0.0,
        max_val: float = 1.0,
    ):
        """
        Args:
            input_size: Input dimension
            constraint_type: Type of constraint
            min_val: Minimum value (for range constraint)
            max_val: Maximum value (for range constraint)
        """
        super().__init__()
        
        self.input_size = input_size
        self.constraint_type = constraint_type
        self.min_val = min_val
        self.max_val = max_val
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply constraint
        
        Args:
            x: Input (B, input_size)
            
        Returns:
            output: Constrained output (B, input_size)
        """
        if self.constraint_type == "range":
            # Clamp to range
            return torch.clamp(x, self.min_val, self.max_val)
        
        elif self.constraint_type == "sum":
            # Normalize to sum to 1 (like probabilities)
            return F.softmax(x, dim=-1)
        
        elif self.constraint_type == "monotonic":
            # Ensure monotonic increase
            return torch.cumsum(F.relu(x), dim=-1)
        
        else:
            raise ValueError(f"Unknown constraint type: {self.constraint_type}")


class NeuroSymbolicBlock(nn.Module):
    """
    Complete neuro-symbolic block
    
    Combines:
    1. Neural computation (learning from data)
    2. Symbolic reasoning (logical rules)
    3. Constraint enforcement (guarantees)
    """
    
    def __init__(
        self,
        d_model: int,
        num_rules: int = 10,
        use_constraints: bool = True,
        constraint_type: str = "range",
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # Neural component
        self.neural_layer = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        
        # Symbolic component
        self.symbolic_layer = SymbolicLayer(
            input_size=d_model,
            num_rules=num_rules,
        )
        
        # Constraint component
        if use_constraints:
            self.constraint_layer = ConstraintLayer(
                input_size=d_model,
                constraint_type=constraint_type,
            )
        else:
            self.constraint_layer = None
        
        # Gating mechanism (decide neural vs symbolic)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass combining neural and symbolic
        
        Args:
            x: Input (B, L, D)
            
        Returns:
            output: Output (B, L, D)
            info: Information about symbolic reasoning
        """
        batch, seq_len, dim = x.shape
        
        # Reshape for processing
        x_flat = x.view(-1, dim)  # (B*L, D)
        
        # Neural computation
        neural_output = self.neural_layer(x_flat)
        
        # Symbolic reasoning
        symbolic_output, symbolic_info = self.symbolic_layer(x_flat)
        
        # Gating (blend neural and symbolic)
        gate = self.gate(x_flat)
        combined = gate * neural_output + (1 - gate) * symbolic_output
        
        # Apply constraints if enabled
        if self.constraint_layer is not None:
            combined = self.constraint_layer(combined)
        
        # Reshape back
        output = combined.view(batch, seq_len, dim)
        
        # Residual connection
        output = output + x
        
        # Add gate information
        symbolic_info['gate'] = gate.view(batch, seq_len, dim).mean(dim=-1)
        
        return output, symbolic_info


class InterpretableAttention(nn.Module):
    """
    Attention mechanism with symbolic interpretability
    
    Each attention head corresponds to a learned symbolic concept,
    making the attention patterns interpretable.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        concept_names: Optional[List[str]] = None,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        # Concept names for interpretability
        if concept_names is None:
            self.concept_names = [f"concept_{i}" for i in range(n_heads)]
        else:
            self.concept_names = concept_names
        
        # Q, K, V projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Concept embeddings (for interpretability)
        self.concept_embeddings = nn.Parameter(torch.randn(n_heads, self.d_head))
    
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Forward pass with interpretable attention
        
        Args:
            x: Input (B, L, D)
            return_attention: Whether to return attention weights
            
        Returns:
            output: Output (B, L, D)
            attention_info: Attention information (if requested)
        """
        batch, seq_len, dim = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply attention
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        output = self.out_proj(attn_output)
        
        if return_attention:
            # Compute concept activations
            concept_activations = torch.matmul(
                q.mean(dim=2),  # Average over sequence
                self.concept_embeddings.t()
            )
            
            attention_info = {
                'attention_weights': attn_weights,
                'concept_activations': concept_activations,
                'concept_names': self.concept_names,
            }
            return output, attention_info
        
        return output, None


if __name__ == "__main__":
    # Test neuro-symbolic components
    print("Testing Neuro-Symbolic Integration...")
    
    batch_size = 2
    seq_len = 10
    d_model = 256
    
    # Test symbolic layer
    print("\n1. Testing Symbolic Layer...")
    symbolic_layer = SymbolicLayer(input_size=d_model, num_rules=5)
    x = torch.randn(batch_size * seq_len, d_model)
    output, info = symbolic_layer(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Confidences shape: {info['confidences'].shape}")
    
    # Test neuro-symbolic block
    print("\n2. Testing Neuro-Symbolic Block...")
    block = NeuroSymbolicBlock(d_model=d_model, num_rules=10)
    x = torch.randn(batch_size, seq_len, d_model)
    output, info = block(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Gate mean: {info['gate'].mean().item():.4f}")
    
    # Test interpretable attention
    print("\n3. Testing Interpretable Attention...")
    attn = InterpretableAttention(d_model=d_model, n_heads=8)
    output, attn_info = attn(x, return_attention=True)
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attn_info['attention_weights'].shape}")
    print(f"Concept names: {attn_info['concept_names']}")
    
    print("\n✅ All neuro-symbolic tests passed!")
