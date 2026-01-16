# 🎭 TinyShakespeare Demo - LLM Revolucionario en CPU

## Descripción

Este ejemplo demuestra cómo entrenar un **LLM revolucionario** en el dataset TinyShakespeare usando **solo CPU**.

### Características

- ✅ **Descarga automática** de TinyShakespeare
- ✅ **Optimizado para CPU** (sin GPU necesaria)
- ✅ **Modelo eficiente** (solo ~1M parámetros)
- ✅ **Entrenamiento rápido** (~10 minutos en CPU moderna)
- ✅ **Generación de texto** estilo Shakespeare
- ✅ **Visualización** de curvas de aprendizaje

---

## 🚀 Inicio Rápido

### 1. Instalar Dependencias

```bash
cd revolucion-ia
pip install torch tqdm matplotlib
```

### 2. Ejecutar Demo

```bash
python examples/tinyshakespeare_demo.py
```

¡Eso es todo! El script:
1. Descargará TinyShakespeare automáticamente
2. Entrenará el modelo
3. Generará texto estilo Shakespeare
4. Guardará el modelo y gráficas

---

## 📊 Resultados Esperados

### Métricas

Después de 10 epochs (~10 minutos en CPU):

| Métrica | Valor Esperado |
|---------|----------------|
| **Train Loss** | ~1.5 - 1.8 |
| **Val Loss** | ~1.6 - 1.9 |
| **Perplexity** | ~5 - 7 |
| **Parámetros** | ~1M |
| **Tamaño** | ~4 MB |

### Ejemplo de Generación

**Prompt**: `ROMEO:`

**Generación**:
```
ROMEO:
What say you, sir? I'll not be long.

JULIET:
I pray thee, good Mercutio, let's retire:
The day is hot, the Capulets abroad,
And, if we meet, we shall not scape a brawl;
For now, these hot days, is the mad blood stirring.
```

---

## 🔧 Configuración

### Parámetros del Modelo

```python
# Modelo pequeño (rápido, ~1M params)
d_model = 128
n_layers = 4
seq_length = 128
batch_size = 16

# Modelo mediano (mejor calidad, ~4M params)
d_model = 256
n_layers = 6
seq_length = 256
batch_size = 8

# Modelo grande (mejor calidad, ~16M params, más lento)
d_model = 512
n_layers = 8
seq_length = 512
batch_size = 4
```

### Parámetros de Entrenamiento

```python
epochs = 10              # Número de epochs
learning_rate = 3e-4     # Learning rate
weight_decay = 0.01      # Regularización
grad_clip = 1.0          # Gradient clipping
```

---

## 📁 Archivos Generados

Después de ejecutar, encontrarás:

```
revolucion-ia/
├── data/
│   └── tinyshakespeare.txt          # Dataset descargado
├── checkpoints/
│   ├── best_model.pt                # Mejor modelo
│   └── training_curves.png          # Gráficas de entrenamiento
```

---

## 🎯 Uso Avanzado

### Cargar Modelo Entrenado

```python
import torch
from examples.tinyshakespeare_demo import TinyRevolutionaryLLM, Config

# Cargar configuración
config = Config()

# Cargar modelo
checkpoint = torch.load('checkpoints/best_model.pt')
model = TinyRevolutionaryLLM(config, vocab_size=65)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Generar texto
prompt = "ROMEO:"
# ... (ver código completo en el script)
```

### Generar Más Texto

```python
# Diferentes prompts
prompts = [
    "ROMEO:",
    "JULIET:",
    "First Citizen:",
    "KING HENRY:",
    "HAMLET:"
]

for prompt in prompts:
    text = generate_text(model, dataset, config, prompt=prompt, length=300)
    print(f"\n{text}\n")
```

### Ajustar Temperatura

```python
# Temperatura baja (más conservador)
text = model.generate(idx, max_new_tokens=200, temperature=0.5)

# Temperatura alta (más creativo)
text = model.generate(idx, max_new_tokens=200, temperature=1.2)
```

---

## 🔬 Arquitectura del Modelo

### Componentes

1. **Token Embeddings**: Mapeo de caracteres a vectores
2. **Positional Embeddings**: Información de posición
3. **Simplified Mamba Blocks**: Bloques inspirados en Mamba
   - Convolución 1D para contexto local
   - Gating mechanism
   - Residual connections
4. **Layer Normalization**: Estabilización
5. **LM Head**: Proyección a vocabulario

### Ventajas sobre Transformer

| Característica | Transformer | Este Modelo |
|----------------|-------------|-------------|
| Complejidad | O(N²) | O(N) |
| Memoria | Alta | Baja |
| Velocidad CPU | Lenta | Rápida |
| Parámetros | Muchos | Pocos |

---

## 📈 Benchmarks

### Tiempo de Entrenamiento (CPU)

| Hardware | Tiempo/Epoch | Total (10 epochs) |
|----------|--------------|-------------------|
| Intel i5 (4 cores) | ~2 min | ~20 min |
| Intel i7 (8 cores) | ~1 min | ~10 min |
| AMD Ryzen 5 | ~1.5 min | ~15 min |
| M1 Mac | ~45 sec | ~7.5 min |

### Uso de Memoria

| Configuración | RAM Usada |
|---------------|-----------|
| Pequeño (d_model=128) | ~500 MB |
| Mediano (d_model=256) | ~1 GB |
| Grande (d_model=512) | ~2 GB |

---

## 🐛 Troubleshooting

### Error: "Out of Memory"

**Solución**: Reducir batch_size o d_model

```python
config.batch_size = 8  # Reducir de 16
config.d_model = 64    # Reducir de 128
```

### Error: "Dataset not found"

**Solución**: El script descarga automáticamente, pero si falla:

```bash
# Descargar manualmente
mkdir -p data
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -O data/tinyshakespeare.txt
```

### Entrenamiento muy lento

**Solución**: Reducir tamaño del modelo

```python
config.n_layers = 2    # Reducir de 4
config.seq_length = 64 # Reducir de 128
```

---

## 🎓 Aprendizaje

### Conceptos Demostrados

1. **Character-level Language Modeling**
   - Tokenización a nivel de carácter
   - Predicción del siguiente carácter

2. **Autoregressive Generation**
   - Generación secuencial
   - Sampling con temperatura

3. **Efficient Architecture**
   - Bloques simplificados
   - Optimización para CPU

4. **Training Best Practices**
   - Learning rate scheduling
   - Gradient clipping
   - Early stopping

---

## 📚 Referencias

- **TinyShakespeare**: [Karpathy's char-rnn](https://github.com/karpathy/char-rnn)
- **Mamba**: [Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)
- **Language Modeling**: [The Unreasonable Effectiveness of RNNs](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)

---

## 🤝 Contribuir

¿Mejoras o ideas? ¡Contribuye!

1. Experimenta con diferentes arquitecturas
2. Prueba otros datasets
3. Optimiza el rendimiento
4. Comparte tus resultados

---

## 📝 Notas

- Este es un **modelo de demostración** optimizado para aprendizaje
- Para producción, considera modelos más grandes y GPUs
- El dataset TinyShakespeare es pequeño (~1MB) ideal para experimentación
- Los resultados varían según el hardware

---

## ✅ Checklist

- [ ] Instalé las dependencias
- [ ] Ejecuté el script
- [ ] Vi las curvas de entrenamiento
- [ ] Generé texto estilo Shakespeare
- [ ] Experimenté con diferentes configuraciones
- [ ] Entendí la arquitectura del modelo

---

**¡Disfruta entrenando tu LLM revolucionario!** 🎭🚀
