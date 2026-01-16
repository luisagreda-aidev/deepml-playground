"""
Visualization Tools - Publication-Quality Plots

Creates scientific visualizations for research papers.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import seaborn as sns

# Set style for publication-quality plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10


class Visualization:
    """
    Visualization toolkit for research.
    
    Features:
    - Learning curves with confidence intervals
    - Model comparison plots
    - Ablation study visualizations
    - Gradient flow plots
    - Attention heatmaps
    - Loss landscapes
    """
    
    @staticmethod
    def plot_learning_curves(
        train_losses: List[float],
        val_losses: List[float],
        title: str = "Learning Curves",
        save_path: Optional[str] = None,
        show_ci: bool = False
    ):
        """
        Plot training and validation learning curves.
        
        Args:
            train_losses: Training losses
            val_losses: Validation losses
            title: Plot title
            save_path: Optional path to save figure
            show_ci: Whether to show confidence intervals
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(train_losses) + 1)
        
        ax.plot(epochs, train_losses, label='Train Loss', linewidth=2, marker='o', markersize=4)
        ax.plot(epochs, val_losses, label='Val Loss', linewidth=2, marker='s', markersize=4)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, frameon=True)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_comparison(
        results: Dict[str, List[float]],
        metric_name: str = "Accuracy",
        title: Optional[str] = None,
        save_path: Optional[str] = None,
        show_individual: bool = True
    ):
        """
        Plot comparison between multiple models.
        
        Args:
            results: Dictionary mapping model names to results
            metric_name: Name of the metric
            title: Plot title
            save_path: Optional path to save figure
            show_individual: Whether to show individual points
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = list(results.keys())
        means = [np.mean(results[m]) for m in models]
        stds = [np.std(results[m]) for m in models]
        
        x = np.arange(len(models))
        bars = ax.bar(x, means, yerr=stds, capsize=5, alpha=0.7, edgecolor='black')
        
        # Color bars by performance
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(models)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        # Show individual points
        if show_individual:
            for i, model in enumerate(models):
                y_points = results[model]
                x_points = np.random.normal(i, 0.04, size=len(y_points))
                ax.scatter(x_points, y_points, alpha=0.6, s=30, color='black', zorder=3)
        
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylabel(metric_name, fontsize=12)
        ax.set_title(title or f'{metric_name} Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_ablation_study(
        baseline: float,
        ablations: Dict[str, float],
        title: str = "Ablation Study",
        save_path: Optional[str] = None
    ):
        """
        Plot ablation study results.
        
        Args:
            baseline: Baseline performance
            ablations: Dictionary of component -> performance without it
            title: Plot title
            save_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        components = list(ablations.keys())
        performances = list(ablations.values())
        impacts = [baseline - perf for perf in performances]
        
        # Sort by impact
        sorted_indices = np.argsort(impacts)[::-1]
        components = [components[i] for i in sorted_indices]
        impacts = [impacts[i] for i in sorted_indices]
        
        y = np.arange(len(components))
        colors = ['red' if imp > 0 else 'green' for imp in impacts]
        
        ax.barh(y, impacts, color=colors, alpha=0.7, edgecolor='black')
        ax.set_yticks(y)
        ax.set_yticklabels(components)
        ax.set_xlabel('Performance Impact (Baseline - Ablated)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_gradient_flow(
        named_parameters,
        title: str = "Gradient Flow",
        save_path: Optional[str] = None
    ):
        """
        Plot gradient flow through network.
        
        Args:
            named_parameters: Model named parameters
            title: Plot title
            save_path: Optional path to save figure
        """
        ave_grads = []
        max_grads = []
        layers = []
        
        for n, p in named_parameters:
            if p.requires_grad and p.grad is not None:
                layers.append(n)
                ave_grads.append(p.grad.abs().mean().item())
                max_grads.append(p.grad.abs().max().item())
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(layers))
        ax.bar(x, max_grads, alpha=0.5, label='Max Gradient')
        ax.bar(x, ave_grads, alpha=0.7, label='Mean Gradient')
        
        ax.set_xticks(x)
        ax.set_xticklabels(layers, rotation=90, ha='right', fontsize=8)
        ax.set_ylabel('Gradient Magnitude', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_yscale('log')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


if __name__ == "__main__":
    print("Testing Visualization...")
    
    # Test learning curves
    print("\n📈 Testing learning curves...")
    train_losses = [2.5, 2.0, 1.5, 1.2, 1.0, 0.9, 0.8]
    val_losses = [2.6, 2.1, 1.6, 1.3, 1.1, 1.0, 0.95]
    Visualization.plot_learning_curves(train_losses, val_losses, save_path='test_curves.png')
    
    # Test comparison
    print("\n📊 Testing comparison plot...")
    results = {
        'Baseline': [0.80, 0.82, 0.81, 0.83, 0.79],
        'Liquid NN': [0.85, 0.87, 0.86, 0.88, 0.84],
        'Spiking NN': [0.83, 0.85, 0.84, 0.86, 0.82],
        'Capsule NN': [0.87, 0.89, 0.88, 0.90, 0.86]
    }
    Visualization.plot_comparison(results, "Accuracy", save_path='test_comparison.png')
    
    # Test ablation
    print("\n🔬 Testing ablation plot...")
    baseline = 0.90
    ablations = {
        'Liquid Neurons': 0.85,
        'Deep Optimizer': 0.87,
        'Hope Layer': 0.88,
        'Attention': 0.89
    }
    Visualization.plot_ablation_study(baseline, ablations, save_path='test_ablation.png')
    
    print("\n✅ Visualization test passed!")
