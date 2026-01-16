"""
EJEMPLO COMPLETO: Uso del Framework Científico Avanzado

Este ejemplo demuestra cómo usar el framework de investigación para:
1. Crear neuronas personalizadas
2. Registrar y usar componentes
3. Ejecutar experimentos
4. Analizar resultados científicamente
"""

import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research_framework.neurons.base_neuron import BaseNeuron, NeuronRegistry


# ============================================================================
# PARTE 1: CREAR NEURONAS PERSONALIZADAS
# ============================================================================

@NeuronRegistry.register('advanced_liquid')
class AdvancedLiquidNeuron(BaseNeuron):
    """
    Neurona líquida avanzada con dinámicas continuas.
    
    Basada en Liquid Neural Networks (Hasani et al., 2021)
    con mejoras de Nested Learning (2025).
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        time_constant: float = 1.0,
        use_input_modulation: bool = True
    ):
        super().__init__()
        self._neuron_type = "advanced_liquid"
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.time_constant = time_constant
        self.use_input_modulation = use_input_modulation
        
        # State transition matrix A
        self.A = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        
        # Input matrix B
        self.B = nn.Parameter(torch.randn(hidden_size, input_size) * 0.1)
        
        # Output matrix C
        self.C = nn.Parameter(torch.randn(input_size, hidden_size) * 0.1)
        
        if use_input_modulation:
            # Input-dependent modulation (Nested Learning concept)
            self.modulation = nn.Linear(input_size, hidden_size * hidden_size)
    
    def forward(self, x, state=None, dt=0.1):
        """
        Forward pass with continuous-time dynamics.
        
        Implements: dx/dt = (A + Bu)x + Bu
        """
        batch_size = x.shape[0]
        
        # Initialize state if needed
        if state is None:
            state = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        # Compute A matrix (potentially input-dependent)
        if self.use_input_modulation:
            A_mod = self.modulation(x).view(batch_size, self.hidden_size, self.hidden_size)
            A_effective = self.A.unsqueeze(0) + A_mod * 0.1
        else:
            A_effective = self.A.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Compute Bu
        Bu = torch.matmul(x, self.B.t())
        
        # Continuous-time dynamics
        Ax = torch.bmm(A_effective, state.unsqueeze(-1)).squeeze(-1)
        Bu_x = Bu * state
        
        dx_dt = Ax + Bu_x + Bu
        state_new = state + (dt / self.time_constant) * dx_dt
        state_new = torch.tanh(state_new)  # Stability
        
        # Output
        output = torch.matmul(state_new, self.C.t())
        
        return output, state_new
    
    def get_info(self):
        return {
            'type': 'advanced_liquid',
            'parameters': self.count_parameters(),
            'stateful': True,
            'complexity': 'O(n²)',
            'properties': [
                'continuous_dynamics',
                'input_dependent',
                'adaptive',
                'biologically_inspired'
            ],
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'time_constant': self.time_constant,
                'use_input_modulation': self.use_input_modulation
            }
        }


@NeuronRegistry.register('surprise_neuron')
class SurpriseBasedNeuron(BaseNeuron):
    """
    Neurona basada en sorpresa (Titans/Hope concept).
    
    Prioriza información basándose en qué tan "sorprendente" es.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        surprise_threshold: float = 0.5
    ):
        super().__init__()
        self._neuron_type = "surprise_neuron"
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.surprise_threshold = surprise_threshold
        
        # Main processing
        self.encoder = nn.Linear(input_size, hidden_size)
        self.decoder = nn.Linear(hidden_size, input_size)
        
        # Surprise computation
        self.surprise_net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )
        
        # Running statistics for surprise
        self.register_buffer('running_mean', torch.zeros(input_size))
        self.register_buffer('running_std', torch.ones(input_size))
        self.register_buffer('n_updates', torch.tensor(0))
    
    def compute_surprise(self, x):
        """
        Compute surprise signal: how unexpected is this input?
        """
        # Update running statistics
        if self.training:
            alpha = 0.99
            if self.n_updates == 0:
                self.running_mean = x.mean(dim=0).detach()
                self.running_std = x.std(dim=0).detach() + 1e-8
            else:
                self.running_mean = alpha * self.running_mean + (1 - alpha) * x.mean(dim=0).detach()
                deviation = (x.detach() - self.running_mean) ** 2
                self.running_std = torch.sqrt(
                    alpha * self.running_std ** 2 + (1 - alpha) * deviation.mean(dim=0)
                )
            self.n_updates += 1
        
        # Compute surprise
        normalized = (x - self.running_mean) / (self.running_std + 1e-8)
        surprise = torch.abs(normalized).mean(dim=-1, keepdim=True)
        
        # Also use learned surprise network
        learned_surprise = self.surprise_net(x)
        
        # Combine
        total_surprise = (surprise + learned_surprise) / 2
        
        return total_surprise
    
    def forward(self, x, state=None):
        """
        Forward with surprise-based modulation.
        """
        # Compute surprise
        surprise = self.compute_surprise(x)
        
        # Encode
        hidden = torch.tanh(self.encoder(x))
        
        # Modulate by surprise (high surprise = more processing)
        surprise_gate = (surprise > self.surprise_threshold).float()
        hidden = hidden * (1 + surprise_gate)
        
        # Decode
        output = self.decoder(hidden)
        
        # Store surprise in state for analysis
        state = {'surprise': surprise, 'hidden': hidden}
        
        return output, state
    
    def get_info(self):
        return {
            'type': 'surprise_neuron',
            'parameters': self.count_parameters(),
            'stateful': True,
            'complexity': 'O(n)',
            'properties': [
                'surprise_based',
                'adaptive_processing',
                'memory_prioritization',
                'titans_inspired'
            ],
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'surprise_threshold': self.surprise_threshold
            }
        }


# ============================================================================
# PARTE 2: CREAR MODELO HÍBRIDO
# ============================================================================

class HybridResearchModel(nn.Module):
    """
    Modelo híbrido que combina diferentes tipos de neuronas.
    
    Demuestra la modularidad del framework.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        neuron_types: list = ['advanced_liquid', 'surprise_neuron']
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Create neurons dynamically from registry
        self.neurons = nn.ModuleList([
            NeuronRegistry.create(
                neuron_type,
                input_size=input_size if i == 0 else hidden_size,
                hidden_size=hidden_size
            )
            for i, neuron_type in enumerate(neuron_types)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        """
        Forward through all neuron types.
        """
        states = []
        
        for neuron in self.neurons:
            x, state = neuron(x)
            states.append(state)
        
        output = self.output_proj(x)
        
        return output, states
    
    def get_model_info(self):
        """
        Get information about all components.
        """
        info = {
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'neurons': [neuron.get_info() for neuron in self.neurons]
        }
        return info


# ============================================================================
# PARTE 3: EXPERIMENTO CIENTÍFICO
# ============================================================================

def run_scientific_experiment():
    """
    Ejecutar experimento científico completo.
    """
    print("=" * 80)
    print("EXPERIMENTO CIENTÍFICO: Framework de Investigación Avanzado")
    print("=" * 80)
    
    # 1. Listar neuronas disponibles
    print("\n1. Neuronas Disponibles:")
    print(f"   {NeuronRegistry.list_available()}")
    
    # 2. Crear modelo híbrido
    print("\n2. Creando Modelo Híbrido...")
    model = HybridResearchModel(
        input_size=128,
        hidden_size=256,
        output_size=10,
        neuron_types=['advanced_liquid', 'surprise_neuron']
    )
    
    info = model.get_model_info()
    print(f"   Total de parámetros: {info['total_parameters']:,}")
    print(f"   Número de tipos de neuronas: {len(info['neurons'])}")
    
    # 3. Test forward pass
    print("\n3. Test Forward Pass...")
    batch_size = 4
    x = torch.randn(batch_size, 128)
    
    output, states = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Number of states: {len(states)}")
    
    # 4. Analizar cada neurona
    print("\n4. Análisis de Neuronas:")
    for i, neuron in enumerate(model.neurons):
        info = neuron.get_info()
        print(f"\n   Neurona {i + 1}: {info['type']}")
        print(f"   - Parámetros: {info['parameters']:,}")
        print(f"   - Stateful: {info['stateful']}")
        print(f"   - Complejidad: {info['complexity']}")
        print(f"   - Propiedades: {', '.join(info['properties'])}")
    
    # 5. Análisis de sorpresa (si disponible)
    print("\n5. Análisis de Sorpresa:")
    if states[1] is not None and 'surprise' in states[1]:
        surprise = states[1]['surprise']
        print(f"   Surprise mean: {surprise.mean().item():.4f}")
        print(f"   Surprise std: {surprise.std().item():.4f}")
        print(f"   Surprise min: {surprise.min().item():.4f}")
        print(f"   Surprise max: {surprise.max().item():.4f}")
    
    # 6. Análisis de gradientes
    print("\n6. Análisis de Gradientes:")
    loss = output.sum()
    loss.backward()
    
    for i, neuron in enumerate(model.neurons):
        grad_flow = neuron.get_gradient_flow()
        if grad_flow:
            print(f"\n   Neurona {i + 1} gradient flow:")
            for name, norm in grad_flow.items():
                print(f"   - {name}: {norm:.6f}")
    
    # 7. Comparación de eficiencia
    print("\n7. Comparación de Eficiencia Computacional:")
    for i, neuron in enumerate(model.neurons):
        cost = neuron.get_computational_cost((batch_size, 128))
        print(f"\n   Neurona {i + 1}:")
        print(f"   - FLOPs: {cost['flops']:,}")
        print(f"   - Memory: {cost['memory']:,} bytes")
    
    # 8. Resumen
    print("\n" + "=" * 80)
    print("RESUMEN DEL EXPERIMENTO")
    print("=" * 80)
    print(f"✅ Modelo híbrido creado con {len(model.neurons)} tipos de neuronas")
    print(f"✅ Total de parámetros: {info['total_parameters']:,}")
    print(f"✅ Forward pass exitoso")
    print(f"✅ Análisis de gradientes completado")
    print(f"✅ Análisis de eficiencia completado")
    
    print("\n" + "=" * 80)
    print("CONCLUSIONES")
    print("=" * 80)
    print("1. El framework permite crear y combinar neuronas personalizadas")
    print("2. Cada neurona puede tener propiedades únicas (stateful, adaptive, etc.)")
    print("3. El sistema de registro permite intercambiar componentes fácilmente")
    print("4. El análisis automático facilita la investigación científica")
    print("5. La modularidad permite experimentación rápida")
    
    return model, states


# ============================================================================
# PARTE 4: COMPARACIÓN DE NEURONAS
# ============================================================================

def compare_neuron_types():
    """
    Comparar diferentes tipos de neuronas científicamente.
    """
    print("\n" + "=" * 80)
    print("COMPARACIÓN CIENTÍFICA DE TIPOS DE NEURONAS")
    print("=" * 80)
    
    neuron_types = NeuronRegistry.list_available()
    batch_size = 4
    input_size = 128
    hidden_size = 256
    
    results = {}
    
    for neuron_type in neuron_types:
        print(f"\nProbando: {neuron_type}")
        
        try:
            # Create neuron
            neuron = NeuronRegistry.create(
                neuron_type,
                input_size=input_size,
                hidden_size=hidden_size
            )
            
            # Test forward
            x = torch.randn(batch_size, input_size)
            output, state = neuron(x)
            
            # Get info
            info = neuron.get_info()
            
            # Measure time
            import time
            start = time.time()
            for _ in range(100):
                _, _ = neuron(x)
            elapsed = time.time() - start
            
            results[neuron_type] = {
                'parameters': info['parameters'],
                'stateful': info['stateful'],
                'complexity': info['complexity'],
                'time_100_iters': elapsed,
                'properties': info['properties']
            }
            
            print(f"  ✅ Exitoso")
            print(f"  - Parámetros: {info['parameters']:,}")
            print(f"  - Tiempo (100 iters): {elapsed:.4f}s")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results[neuron_type] = {'error': str(e)}
    
    # Print comparison table
    print("\n" + "=" * 80)
    print("TABLA DE COMPARACIÓN")
    print("=" * 80)
    print(f"{'Tipo':<20} {'Parámetros':<15} {'Stateful':<10} {'Tiempo (s)':<12}")
    print("-" * 80)
    
    for neuron_type, result in results.items():
        if 'error' not in result:
            print(
                f"{neuron_type:<20} "
                f"{result['parameters']:<15,} "
                f"{str(result['stateful']):<10} "
                f"{result['time_100_iters']:<12.4f}"
            )
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "🔬" * 40)
    print("FRAMEWORK CIENTÍFICO DE INVESTIGACIÓN AVANZADO")
    print("Demostración Completa")
    print("🔬" * 40)
    
    # Experimento principal
    model, states = run_scientific_experiment()
    
    # Comparación de neuronas
    comparison_results = compare_neuron_types()
    
    print("\n" + "=" * 80)
    print("✅ DEMOSTRACIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 80)
    print("\nEl framework está listo para:")
    print("1. Crear neuronas personalizadas")
    print("2. Experimentar con arquitecturas híbridas")
    print("3. Realizar análisis científicos rigurosos")
    print("4. Comparar componentes objetivamente")
    print("5. Publicar investigaciones reproducibles")
    
    print("\n" + "🚀" * 40)


if __name__ == "__main__":
    main()
