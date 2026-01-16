"""
PRUEBA RÁPIDA: Verificar que todo funciona

Este script verifica que todos los componentes están instalados
y funcionando correctamente antes de ejecutar el entrenamiento completo.
"""

import sys
import os

print("=" * 80)
print("VERIFICACIÓN DEL SISTEMA")
print("=" * 80)

# ============================================================================
# 1. VERIFICAR PYTHON
# ============================================================================

print("\n1. Verificando Python...")
print(f"   Versión: {sys.version}")
if sys.version_info < (3, 7):
    print("   ❌ ERROR: Se requiere Python 3.7 o superior")
    sys.exit(1)
print("   ✅ Python OK")

# ============================================================================
# 2. VERIFICAR DEPENDENCIAS
# ============================================================================

print("\n2. Verificando dependencias...")

dependencies = {
    'torch': 'PyTorch',
    'tqdm': 'Progress bars',
    'matplotlib': 'Visualización'
}

missing = []
for module, name in dependencies.items():
    try:
        __import__(module)
        print(f"   ✅ {name} ({module})")
    except ImportError:
        print(f"   ❌ {name} ({module}) - NO INSTALADO")
        missing.append(module)

if missing:
    print(f"\n   ❌ Faltan dependencias: {', '.join(missing)}")
    print(f"   Instalar con: pip install {' '.join(missing)}")
    sys.exit(1)

print("   ✅ Todas las dependencias instaladas")

# ============================================================================
# 3. VERIFICAR TORCH
# ============================================================================

print("\n3. Verificando PyTorch...")
import torch

print(f"   Versión: {torch.__version__}")
print(f"   CUDA disponible: {torch.cuda.is_available()}")
print(f"   Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

# Test básico
try:
    x = torch.randn(2, 3)
    y = torch.randn(3, 2)
    z = torch.matmul(x, y)
    print(f"   ✅ Operaciones básicas OK")
except Exception as e:
    print(f"   ❌ ERROR en operaciones: {e}")
    sys.exit(1)

# ============================================================================
# 4. VERIFICAR ESTRUCTURA DE ARCHIVOS
# ============================================================================

print("\n4. Verificando estructura de archivos...")

required_files = [
    'utils/tokenizer.py',
    'utils/dataset.py',
    'examples/tinyshakespeare_demo.py',
    'architectures/hybrid_llm.py',
    'core/ssm.py'
]

missing_files = []
for file in required_files:
    if os.path.exists(file):
        print(f"   ✅ {file}")
    else:
        print(f"   ❌ {file} - NO ENCONTRADO")
        missing_files.append(file)

if missing_files:
    print(f"\n   ❌ Faltan archivos: {len(missing_files)}")
    sys.exit(1)

print("   ✅ Todos los archivos presentes")

# ============================================================================
# 5. VERIFICAR IMPORTS
# ============================================================================

print("\n5. Verificando imports...")

try:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    from utils.tokenizer import CharTokenizer
    print("   ✅ CharTokenizer")
    
    from utils.dataset import TinyShakespeareDataset
    print("   ✅ TinyShakespeareDataset")
    
    # Test tokenizer
    tokenizer = CharTokenizer("Hello World")
    encoded = tokenizer.encode("Hello")
    decoded = tokenizer.decode(encoded)
    assert decoded == "Hello", "Tokenizer test failed"
    print("   ✅ Tokenizer funcional")
    
except Exception as e:
    print(f"   ❌ ERROR en imports: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 6. TEST RÁPIDO DE MODELO
# ============================================================================

print("\n6. Test rápido de modelo...")

try:
    import torch.nn as nn
    
    # Modelo mínimo
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(100, 32)
            self.linear = nn.Linear(32, 100)
        
        def forward(self, x):
            x = self.embed(x)
            x = self.linear(x)
            return x
    
    model = TinyModel()
    x = torch.randint(0, 100, (2, 10))
    y = model(x)
    
    assert y.shape == (2, 10, 100), "Model output shape incorrect"
    print(f"   ✅ Modelo de prueba OK")
    print(f"   ✅ Output shape: {y.shape}")
    
except Exception as e:
    print(f"   ❌ ERROR en modelo: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 7. VERIFICAR ESPACIO EN DISCO
# ============================================================================

print("\n7. Verificando espacio en disco...")

try:
    import shutil
    total, used, free = shutil.disk_usage(".")
    free_gb = free // (2**30)
    
    print(f"   Espacio libre: {free_gb} GB")
    
    if free_gb < 1:
        print("   ⚠️  ADVERTENCIA: Poco espacio en disco (<1 GB)")
    else:
        print("   ✅ Espacio suficiente")
        
except Exception as e:
    print(f"   ⚠️  No se pudo verificar espacio: {e}")

# ============================================================================
# 8. RESUMEN
# ============================================================================

print("\n" + "=" * 80)
print("RESUMEN DE VERIFICACIÓN")
print("=" * 80)

print("\n✅ SISTEMA LISTO PARA USAR")
print("\nPróximos pasos:")
print("1. Ejecutar demo completo:")
print("   python examples/tinyshakespeare_demo.py")
print("\n2. O ejecutar test de dataset:")
print("   python utils/dataset.py")
print("\n3. O ejecutar test de tokenizer:")
print("   python utils/tokenizer.py")

print("\n" + "=" * 80)
print("¡Todo listo! 🚀")
print("=" * 80)
