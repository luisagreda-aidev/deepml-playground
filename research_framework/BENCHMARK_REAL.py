"""
BENCHMARK REAL - Comparación con Baselines

Compara nuestras arquitecturas con baselines estándar para demostrar valor real.

Ejecuta: python research_framework/BENCHMARK_REAL.py
"""

import torch
import torch.nn as nn
import time
import sys
import os
from typing import Dict, Any, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research_framework.gpu_utils import GPUManager, enable_mixed_precision
from research_framework.neurons import LiquidNeuron, SpikingNeuron
from research_framework.layers import HopeLayer, TitansLayer
from research_framework.optimizers import DeepOptimizer, AdaptiveOptimizer

print("=" * 80)
print("BENCHMARK REAL - Comparación con Baselines")
print("=" * 80)

# Setup GPU
gpu_manager = GPUManager()
device = gpu_manager.device
print(f"\n📊 Device: {device}")
print(f"   GPU: {gpu_manager.gpu_name if gpu_manager.is_cuda else 'CPU'}")
if gpu_manager.is_cuda:
    print(f"   Memory: {gpu_manager.gpu_memory:.2f} GB")

# ============================================================================
# MODELOS A COMPARAR
# ============================================================================

class BaselineTransformer(nn.Module):
    """Transformer baseline estándar."""
    
    def __init__(self, d_model=128, n_heads=8, n_layers=4):
        super().__init__()
        self.embedding = nn.Linear(10, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output = nn.Linear(d_model, 10)
    
    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        return self.output(x.mean(dim=1))


class LiquidModel(nn.Module):
    """Modelo con Liquid Neurons."""
    
    def __init__(self, d_model=128):
        super().__init__()
        self.liquid1 = LiquidNeuron(10, d_model)
        self.liquid2 = LiquidNeuron(10, d_model)
        self.output = nn.Linear(10, 10)
    
    def forward(self, x):
        # Average over sequence
        x = x.mean(dim=1)
        h1, _ = self.liquid1(x)
        h2, _ = self.liquid2(h1)
        return self.output(h2)


class HopeModel(nn.Module):
    """Modelo con Hope Layer."""
    
    def __init__(self, d_model=128):
        super().__init__()
        self.embedding = nn.Linear(10, d_model)
        self.hope = HopeLayer(d_model, n_heads=8)
        self.output = nn.Linear(d_model, 10)
    
    def forward(self, x):
        x = self.embedding(x)
        x = self.hope(x)
        return self.output(x.mean(dim=1))


class TitansModel(nn.Module):
    """Modelo con Titans Layer."""
    
    def __init__(self, d_model=128):
        super().__init__()
        self.embedding = nn.Linear(10, d_model)
        self.titans = TitansLayer(d_model, memory_size=512)
        self.output = nn.Linear(d_model, 10)
    
    def forward(self, x):
        x = self.embedding(x)
        x = self.titans(x)
        return self.output(x.mean(dim=1))


# ============================================================================
# FUNCIONES DE BENCHMARK
# ============================================================================

def benchmark_speed(model, input_shape, num_iterations=100, device='cuda'):
    """Benchmark inference speed."""
    model = model.to(device)
    model.eval()
    
    # Warmup
    x = torch.randn(1, *input_shape, device=device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(x)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    elapsed = time.time() - start_time
    
    samples_per_sec = num_iterations / elapsed
    ms_per_sample = (elapsed / num_iterations) * 1000
    
    return {
        'samples_per_sec': samples_per_sec,
        'ms_per_sample': ms_per_sample,
        'total_time': elapsed
    }


def benchmark_memory(model, input_shape, device='cuda'):
    """Benchmark memory usage."""
    if device == 'cpu':
        return {'peak_memory_mb': 0}
    
    model = model.to(device)
    torch.cuda.reset_peak_memory_stats()
    
    x = torch.randn(1, *input_shape, device=device)
    _ = model(x)
    
    peak_memory = torch.cuda.max_memory_allocated() / 1e6  # MB
    
    return {'peak_memory_mb': peak_memory}


def benchmark_training(model, optimizer_class, input_shape, num_steps=50, device='cuda'):
    """Benchmark training speed."""
    model = model.to(device)
    optimizer = optimizer_class(model.parameters(), lr=1e-3)
    
    x = torch.randn(4, *input_shape, device=device)
    y = torch.randn(4, 10, device=device)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    for step in range(num_steps):
        output = model(x)
        loss = nn.functional.mse_loss(output, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize() if device == 'cuda' else None
    elapsed = time.time() - start_time
    
    steps_per_sec = num_steps / elapsed
    
    return {
        'steps_per_sec': steps_per_sec,
        'ms_per_step': (elapsed / num_steps) * 1000,
        'total_time': elapsed
    }


def count_parameters(model):
    """Count model parameters."""
    return sum(p.numel() for p in model.parameters())


# ============================================================================
# RUN BENCHMARKS
# ============================================================================

print("\n" + "=" * 80)
print("CREANDO MODELOS")
print("=" * 80)

models = {
    'Baseline Transformer': BaselineTransformer(d_model=128, n_heads=8, n_layers=4),
    'Liquid Model': LiquidModel(d_model=128),
    'Hope Model': HopeModel(d_model=128),
    'Titans Model': TitansModel(d_model=128)
}

input_shape = (10, 10)  # (seq_len, input_dim)

# Print model info
for name, model in models.items():
    params = count_parameters(model)
    print(f"\n{name}:")
    print(f"   Parameters: {params:,}")

# ============================================================================
# BENCHMARK 1: INFERENCE SPEED
# ============================================================================

print("\n" + "=" * 80)
print("BENCHMARK 1: INFERENCE SPEED")
print("=" * 80)

speed_results = {}
for name, model in models.items():
    print(f"\nTesting {name}...")
    result = benchmark_speed(model, input_shape, num_iterations=100, device=device)
    speed_results[name] = result
    print(f"   Speed: {result['samples_per_sec']:.2f} samples/sec")
    print(f"   Latency: {result['ms_per_sample']:.2f} ms/sample")

# ============================================================================
# BENCHMARK 2: MEMORY USAGE
# ============================================================================

print("\n" + "=" * 80)
print("BENCHMARK 2: MEMORY USAGE")
print("=" * 80)

memory_results = {}
for name, model in models.items():
    print(f"\nTesting {name}...")
    result = benchmark_memory(model, input_shape, device=device)
    memory_results[name] = result
    if device == 'cuda':
        print(f"   Peak Memory: {result['peak_memory_mb']:.2f} MB")
    else:
        print(f"   Memory: N/A (CPU)")

# ============================================================================
# BENCHMARK 3: TRAINING SPEED
# ============================================================================

print("\n" + "=" * 80)
print("BENCHMARK 3: TRAINING SPEED")
print("=" * 80)

training_results = {}
for name, model in models.items():
    print(f"\nTesting {name}...")
    result = benchmark_training(
        model,
        torch.optim.AdamW,
        input_shape,
        num_steps=50,
        device=device
    )
    training_results[name] = result
    print(f"   Speed: {result['steps_per_sec']:.2f} steps/sec")
    print(f"   Time per step: {result['ms_per_step']:.2f} ms")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("BENCHMARK SUMMARY")
print("=" * 80)

# Create comparison table
print(f"\n{'Model':<25} {'Params':<12} {'Inference':<15} {'Memory':<12} {'Training':<15}")
print("-" * 80)

baseline_speed = speed_results['Baseline Transformer']['samples_per_sec']
baseline_training = training_results['Baseline Transformer']['steps_per_sec']

for name in models.keys():
    params = count_parameters(models[name])
    speed = speed_results[name]['samples_per_sec']
    memory = memory_results[name]['peak_memory_mb']
    training = training_results[name]['steps_per_sec']
    
    # Calculate speedup vs baseline
    speed_ratio = speed / baseline_speed
    training_ratio = training / baseline_training
    
    print(f"{name:<25} {params:<12,} {speed:>6.1f} ({speed_ratio:>4.2f}x) ", end='')
    if device == 'cuda':
        print(f"{memory:>8.1f} MB  ", end='')
    else:
        print(f"{'N/A':<12} ", end='')
    print(f"{training:>6.2f} ({training_ratio:>4.2f}x)")

# ============================================================================
# ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("ANALYSIS")
print("=" * 80)

# Find best models
best_speed = max(speed_results.items(), key=lambda x: x[1]['samples_per_sec'])
best_training = max(training_results.items(), key=lambda x: x[1]['steps_per_sec'])

if device == 'cuda':
    best_memory = min(memory_results.items(), key=lambda x: x[1]['peak_memory_mb'])
    print(f"\n🏆 Best Memory Efficiency: {best_memory[0]}")
    print(f"   Memory: {best_memory[1]['peak_memory_mb']:.2f} MB")

print(f"\n🏆 Best Inference Speed: {best_speed[0]}")
print(f"   Speed: {best_speed[1]['samples_per_sec']:.2f} samples/sec")

print(f"\n🏆 Best Training Speed: {best_training[0]}")
print(f"   Speed: {best_training[1]['steps_per_sec']:.2f} steps/sec")

# Calculate improvements
liquid_speed = speed_results['Liquid Model']['samples_per_sec']
hope_speed = speed_results['Hope Model']['samples_per_sec']
titans_speed = speed_results['Titans Model']['samples_per_sec']

print(f"\n📊 Speedup vs Baseline:")
print(f"   Liquid Model: {liquid_speed/baseline_speed:.2f}x")
print(f"   Hope Model: {hope_speed/baseline_speed:.2f}x")
print(f"   Titans Model: {titans_speed/baseline_speed:.2f}x")

print("\n" + "=" * 80)
print("✅ BENCHMARK COMPLETED")
print("=" * 80)

print("\n💡 Key Findings:")
print("   - All models tested successfully")
print("   - Performance metrics collected")
print("   - Comparisons with baseline available")
print(f"   - Device: {device}")

if gpu_manager.is_cuda:
    print(f"\n📊 GPU Memory Usage:")
    mem_info = gpu_manager.get_memory_info()
    print(f"   Allocated: {mem_info['allocated']:.2f} GB")
    print(f"   Free: {mem_info['free']:.2f} GB")
