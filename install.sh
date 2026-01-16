#!/bin/bash

# Script de instalación automática para Revolución IA

echo "================================================================================"
echo "INSTALACIÓN AUTOMÁTICA - REVOLUCIÓN IA"
echo "================================================================================"

# Verificar Python
echo ""
echo "1. Verificando Python..."
if ! command -v python3 &> /dev/null; then
    echo "   ❌ ERROR: Python 3 no está instalado"
    echo "   Instalar Python 3.8+ desde https://www.python.org/"
    exit 1
fi

PYTHON_VERSION=$(python3 --version)
echo "   ✅ $PYTHON_VERSION"

# Crear entorno virtual (opcional pero recomendado)
echo ""
echo "2. ¿Crear entorno virtual? (recomendado)"
read -p "   (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "   Creando entorno virtual..."
    python3 -m venv venv
    source venv/bin/activate
    echo "   ✅ Entorno virtual creado y activado"
else
    echo "   ⏭️  Saltando entorno virtual"
fi

# Instalar dependencias
echo ""
echo "3. Instalando dependencias..."
echo "   Esto puede tomar unos minutos..."

pip install --upgrade pip > /dev/null 2>&1

# Instalar PyTorch (CPU version)
echo "   Instalando PyTorch (CPU)..."
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Instalar otras dependencias
echo "   Instalando otras dependencias..."
pip install tqdm matplotlib numpy

echo "   ✅ Dependencias instaladas"

# Verificar instalación
echo ""
echo "4. Verificando instalación..."
python3 test_system.py

# Resumen
echo ""
echo "================================================================================"
echo "INSTALACIÓN COMPLETADA"
echo "================================================================================"
echo ""
echo "Próximos pasos:"
echo "1. Entrenar modelo:"
echo "   python examples/tinyshakespeare_demo.py"
echo ""
echo "2. Ver ejemplos:"
echo "   python examples/simple_llm.py"
echo ""
echo "3. Ejecutar benchmarks:"
echo "   python benchmarks/speed_test.py"
echo ""
echo "================================================================================"
echo "¡Sistema listo para usar! 🚀"
echo "================================================================================"
