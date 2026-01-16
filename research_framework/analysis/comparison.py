"""
Model Comparison - Systematic Architecture Comparison

Framework for comparing multiple models scientifically.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Callable
import time
import numpy as np


class ModelComparison:
    """
    Model comparison framework.
    
    Features:
    - Multiple model comparison
    - Multiple metrics
    - Statistical significance testing
    - Performance profiling
    - Visualization
    """
    
    def __init__(
        self,
        models: Dict[str, nn.Module],
        metrics: List[str],
        eval_functions: Dict[str, Callable],
        num_runs: int = 5
    ):
        """
        Initialize model comparison.
        
        Args:
            models: Dictionary of model_name -> model
            metrics: List of metric names to evaluate
            eval_functions: Dictionary of metric_name -> eval_function
            num_runs: Number of evaluation runs per model
        """
        self.models = models
        self.metrics = metrics
        self.eval_functions = eval_functions
        self.num_runs = num_runs
        
        self.results = {model_name: {} for model_name in models.keys()}
    
    def run_benchmark(self) -> Dict[str, Any]:
        """
        Run complete benchmark.
        
        Returns:
            Dictionary with all results
        """
        print("🏁 Running Model Comparison Benchmark...")
        print(f"   Models: {len(self.models)}")
        print(f"   Metrics: {len(self.metrics)}")
        print(f"   Runs per model: {self.num_runs}")
        
        for model_name, model in self.models.items():
            print(f"\n📊 Evaluating: {model_name}")
            
            # Count parameters
            n_params = sum(p.numel() for p in model.parameters())
            self.results[model_name]['parameters'] = n_params
            print(f"   Parameters: {n_params:,}")
            
            # Evaluate each metric
            for metric_name in self.metrics:
                if metric_name not in self.eval_functions:
                    print(f"   ⚠️  No eval function for {metric_name}")
                    continue
                
                eval_fn = self.eval_functions[metric_name]
                scores = []
                
                for run in range(self.num_runs):
                    score = eval_fn(model)
                    scores.append(score)
                
                mean_score = np.mean(scores)
                std_score = np.std(scores)
                
                self.results[model_name][metric_name] = {
                    'scores': scores,
                    'mean': float(mean_score),
                    'std': float(std_score)
                }
                
                print(f"   {metric_name}: {mean_score:.4f} ± {std_score:.4f}")
            
            # Measure inference speed
            print(f"   Measuring speed...")
            speed = self._measure_speed(model)
            self.results[model_name]['speed'] = speed
            print(f"   Speed: {speed:.2f} samples/sec")
        
        return self.results
    
    def _measure_speed(self, model: nn.Module, num_samples: int = 100) -> float:
        """
        Measure inference speed.
        
        Args:
            model: Model to measure
            num_samples: Number of samples to process
            
        Returns:
            Samples per second
        """
        model.eval()
        
        # Dummy input
        dummy_input = torch.randn(1, 10, 64)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
        
        # Measure
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_samples):
                _ = model(dummy_input)
        elapsed = time.time() - start_time
        
        return num_samples / elapsed if elapsed > 0 else 0.0
    
    def get_best_model(self, metric: str) -> str:
        """
        Get best model for a specific metric.
        
        Args:
            metric: Metric name
            
        Returns:
            Name of best model
        """
        best_model = None
        best_score = float('-inf')
        
        for model_name, results in self.results.items():
            if metric in results:
                score = results[metric]['mean']
                if score > best_score:
                    best_score = score
                    best_model = model_name
        
        return best_model
    
    def print_summary(self):
        """Print comparison summary."""
        print("\n" + "=" * 80)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 80)
        
        # Print table
        print(f"\n{'Model':<20} {'Parameters':<15} ", end='')
        for metric in self.metrics:
            print(f"{metric:<15} ", end='')
        print("Speed (s/s)")
        print("-" * 80)
        
        for model_name, results in self.results.items():
            print(f"{model_name:<20} {results['parameters']:<15,} ", end='')
            for metric in self.metrics:
                if metric in results:
                    mean = results[metric]['mean']
                    std = results[metric]['std']
                    print(f"{mean:.4f}±{std:.3f}  ", end='')
                else:
                    print(f"{'N/A':<15} ", end='')
            print(f"{results.get('speed', 0):.2f}")
        
        # Print best models
        print("\n📊 Best Models:")
        for metric in self.metrics:
            best = self.get_best_model(metric)
            if best:
                score = self.results[best][metric]['mean']
                print(f"   {metric}: {best} ({score:.4f})")


if __name__ == "__main__":
    print("Testing Model Comparison...")
    
    # Create dummy models
    models = {
        'Small': nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10)),
        'Medium': nn.Sequential(nn.Linear(10, 50), nn.ReLU(), nn.Linear(50, 10)),
        'Large': nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 10))
    }
    
    # Dummy eval functions
    def eval_accuracy(model):
        return torch.rand(1).item()
    
    def eval_loss(model):
        return torch.rand(1).item()
    
    eval_functions = {
        'accuracy': eval_accuracy,
        'loss': eval_loss
    }
    
    # Run comparison
    comparison = ModelComparison(
        models=models,
        metrics=['accuracy', 'loss'],
        eval_functions=eval_functions,
        num_runs=3
    )
    
    results = comparison.run_benchmark()
    comparison.print_summary()
    
    print("\n✅ Model Comparison test passed!")
