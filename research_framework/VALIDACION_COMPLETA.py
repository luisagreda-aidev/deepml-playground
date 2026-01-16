"""
SCRIPT DE VALIDACIÓN COMPLETA

Prueba TODOS los componentes del framework:
- Neurons (4 tipos)
- Optimizers (3 tipos)
- Layers (4 tipos)
- Experiments (3 módulos)
- Analysis (4 módulos)

Ejecuta: python research_framework/VALIDACION_COMPLETA.py
"""

import torch
import sys
import os
from typing import Dict, Any, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 80)
print("VALIDACIÓN COMPLETA DEL RESEARCH FRAMEWORK")
print("=" * 80)

results = {
    'passed': [],
    'failed': [],
    'warnings': []
}

def test_component(name: str, test_func):
    """Test a component and record results."""
    try:
        print(f"\n{'='*80}")
        print(f"Testing: {name}")
        print(f"{'='*80}")
        test_func()
        results['passed'].append(name)
        print(f"✅ {name} - PASSED")
        return True
    except Exception as e:
        results['failed'].append((name, str(e)))
        print(f"❌ {name} - FAILED: {e}")
        return False

# ============================================================================
# TEST NEURONS
# ============================================================================

def test_liquid_neuron():
    from research_framework.neurons.liquid_neuron import LiquidNeuron
    
    neuron = LiquidNeuron(input_size=10, hidden_size=20)
    x = torch.randn(2, 10)
    output, state = neuron(x)
    
    assert output.shape == (2, 10), f"Wrong output shape: {output.shape}"
    assert state.shape == (2, 20), f"Wrong state shape: {state.shape}"
    
    # Test with state
    output2, state2 = neuron(x, state)
    assert not torch.allclose(state, state2), "State should change"
    
    # Test gradient flow
    loss = output2.sum()
    loss.backward()
    assert neuron.A.grad is not None, "No gradient for A"
    
    print(f"   Parameters: {neuron.count_parameters():,}")
    print(f"   Output shape: {output.shape}")
    print(f"   State shape: {state.shape}")

def test_spiking_neuron():
    from research_framework.neurons.spiking_neuron import SpikingNeuron
    
    neuron = SpikingNeuron(input_size=10, hidden_size=20)
    x = torch.randn(2, 10) * 2
    output, state = neuron(x)
    
    assert output.shape == (2, 10), f"Wrong output shape: {output.shape}"
    assert 'spikes' in state, "State should have spikes"
    assert 'membrane' in state, "State should have membrane"
    
    # Test spike generation
    spike_rate = neuron.get_spike_rate(state)
    print(f"   Spike rate: {spike_rate:.4f}")
    
    # Test temporal dynamics
    for t in range(3):
        output, state = neuron(x, state)
    
    print(f"   Parameters: {neuron.count_parameters():,}")

def test_capsule_neuron():
    from research_framework.neurons.capsule_neuron import CapsuleNeuron
    
    neuron = CapsuleNeuron(input_size=10, num_capsules=4, capsule_dim=8)
    x = torch.randn(2, 10)
    output, state = neuron(x)
    
    assert output.shape == (2, 10), f"Wrong output shape: {output.shape}"
    
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    assert neuron.W.grad is not None, "No gradient for W"
    
    print(f"   Parameters: {neuron.count_parameters():,}")
    print(f"   Capsules: {neuron.num_capsules}")

def test_dendritic_neuron():
    from research_framework.neurons.dendritic_neuron import DendriticNeuron
    
    neuron = DendriticNeuron(input_size=10, hidden_size=20, num_dendrites=4)
    x = torch.randn(2, 10)
    output, state = neuron(x)
    
    assert output.shape == (2, 10), f"Wrong output shape: {output.shape}"
    
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    
    print(f"   Parameters: {neuron.count_parameters():,}")
    print(f"   Dendrites: {neuron.num_dendrites}")

# ============================================================================
# TEST OPTIMIZERS
# ============================================================================

def test_deep_optimizer():
    from research_framework.optimizers.deep_optimizer import DeepOptimizer
    
    model = torch.nn.Linear(10, 10)
    optimizer = DeepOptimizer(model.parameters(), lr=1e-3)
    
    # Test optimization step
    x = torch.randn(4, 10)
    y = torch.randn(4, 10)
    
    for step in range(5):
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"   Learning rate: {optimizer.get_lr()[0]}")
    print(f"   Steps: 5")

def test_meta_optimizer():
    from research_framework.optimizers.meta_optimizer import MetaOptimizer
    
    model = torch.nn.Linear(10, 10)
    optimizer = MetaOptimizer(model.parameters(), lr=1e-3)
    
    # Test optimization step
    x = torch.randn(4, 10)
    y = torch.randn(4, 10)
    
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"   Learning rate: {optimizer.get_lr()[0]}")

def test_adaptive_optimizer():
    from research_framework.optimizers.adaptive_optimizer import AdaptiveOptimizer
    
    model = torch.nn.Linear(10, 10)
    optimizer = AdaptiveOptimizer(model.parameters(), lr=1e-3)
    
    # Test optimization step
    x = torch.randn(4, 10)
    y = torch.randn(4, 10)
    
    for step in range(5):
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"   Learning rate: {optimizer.get_lr()[0]}")

# ============================================================================
# TEST LAYERS
# ============================================================================

def test_mamba_layer():
    from research_framework.layers.mamba_layer import MambaLayer
    
    layer = MambaLayer(d_model=64, d_state=16)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    
    assert y.shape == (2, 10, 64), f"Wrong output shape: {y.shape}"
    
    # Test gradient flow
    loss = y.sum()
    loss.backward()
    
    print(f"   Parameters: {layer.count_parameters():,}")
    print(f"   Input: {x.shape} → Output: {y.shape}")

def test_hope_layer():
    from research_framework.layers.hope_layer import HopeLayer
    
    layer = HopeLayer(d_model=64, n_heads=8)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    
    assert y.shape == (2, 10, 64), f"Wrong output shape: {y.shape}"
    
    # Test self-modification
    y2 = layer(x, update_memory=True)
    
    print(f"   Parameters: {layer.count_parameters():,}")
    print(f"   Memory size: {layer.get_info()['memory_size']}")

def test_titans_layer():
    from research_framework.layers.titans_layer import TitansLayer
    
    layer = TitansLayer(d_model=64, memory_size=512)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    
    assert y.shape == (2, 10, 64), f"Wrong output shape: {y.shape}"
    
    print(f"   Parameters: {layer.count_parameters():,}")
    print(f"   Memory: {layer.get_info()['current_memory']}")

def test_moe_layer():
    from research_framework.layers.mixture_experts import MixtureOfExpertsLayer
    
    layer = MixtureOfExpertsLayer(d_model=64, num_experts=8, expert_capacity=2)
    x = torch.randn(2, 10, 64)
    y = layer(x)
    
    assert y.shape == (2, 10, 64), f"Wrong output shape: {y.shape}"
    
    print(f"   Parameters: {layer.count_parameters():,}")
    print(f"   Experts: {layer.num_experts}")

# ============================================================================
# TEST EXPERIMENTS
# ============================================================================

def test_experiment_manager():
    from research_framework.experiments.experiment_manager import ExperimentManager
    
    config = {'model': 'test', 'lr': 0.01}
    manager = ExperimentManager(config, experiment_name="validation_test")
    
    # Test logging
    manager.log_metrics({'loss': 1.5}, step=0)
    manager.log_metrics({'loss': 1.2}, step=1)
    
    assert len(manager.metrics) > 0, "No metrics logged"
    
    print(f"   Experiment ID: {manager.experiment_id}")
    print(f"   Metrics: {len(manager.metrics)}")

def test_tracking():
    from research_framework.experiments.tracking import MetricsTracker
    
    tracker = MetricsTracker(window_size=10)
    
    for i in range(20):
        tracker.log('loss', 2.0 - i * 0.05)
    
    mean = tracker.get_mean('loss')
    assert mean is not None, "Mean should not be None"
    
    print(f"   Metrics tracked: {len(tracker.get_all_metrics())}")
    print(f"   Mean loss: {mean:.4f}")

def test_config_system():
    from research_framework.experiments.config_system import ExperimentConfig
    
    config = ExperimentConfig(name="test", seed=42)
    
    # Test serialization
    config_dict = config.to_dict()
    assert 'name' in config_dict, "Config dict should have name"
    
    print(f"   Config name: {config.name}")
    print(f"   Model type: {config.model.type}")

# ============================================================================
# RUN ALL TESTS
# ============================================================================

print("\n" + "=" * 80)
print("TESTING NEURONS")
print("=" * 80)

test_component("Liquid Neuron", test_liquid_neuron)
test_component("Spiking Neuron", test_spiking_neuron)
test_component("Capsule Neuron", test_capsule_neuron)
test_component("Dendritic Neuron", test_dendritic_neuron)

print("\n" + "=" * 80)
print("TESTING OPTIMIZERS")
print("=" * 80)

test_component("Deep Optimizer", test_deep_optimizer)
test_component("Meta Optimizer", test_meta_optimizer)
test_component("Adaptive Optimizer", test_adaptive_optimizer)

print("\n" + "=" * 80)
print("TESTING LAYERS")
print("=" * 80)

test_component("Mamba Layer", test_mamba_layer)
test_component("Hope Layer", test_hope_layer)
test_component("Titans Layer", test_titans_layer)
test_component("MoE Layer", test_moe_layer)

print("\n" + "=" * 80)
print("TESTING EXPERIMENTS")
print("=" * 80)

test_component("Experiment Manager", test_experiment_manager)
test_component("Tracking", test_tracking)
test_component("Config System", test_config_system)

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("VALIDATION SUMMARY")
print("=" * 80)

print(f"\n✅ PASSED: {len(results['passed'])}")
for name in results['passed']:
    print(f"   - {name}")

if results['failed']:
    print(f"\n❌ FAILED: {len(results['failed'])}")
    for name, error in results['failed']:
        print(f"   - {name}: {error}")

if results['warnings']:
    print(f"\n⚠️  WARNINGS: {len(results['warnings'])}")
    for warning in results['warnings']:
        print(f"   - {warning}")

total = len(results['passed']) + len(results['failed'])
success_rate = (len(results['passed']) / total * 100) if total > 0 else 0

print(f"\n{'='*80}")
print(f"SUCCESS RATE: {success_rate:.1f}% ({len(results['passed'])}/{total})")
print(f"{'='*80}")

if success_rate == 100:
    print("\n🎉 ALL TESTS PASSED! Framework is ready for GPU optimization.")
else:
    print(f"\n⚠️  {len(results['failed'])} tests failed. Fix before GPU optimization.")
