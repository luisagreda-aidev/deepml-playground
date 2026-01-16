"""
DEMO COMPLETO: TinyShakespeare con CPU

Entrenamiento completo de un LLM revolucionario en TinyShakespeare
optimizado para CPU.

Este ejemplo demuestra:
1. Descarga automática de datos
2. Entrenamiento eficiente en CPU
3. Evaluación y métricas
4. Generación de texto
5. Comparación de arquitecturas
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import sys
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset import get_dataloaders
from architectures.hybrid_llm import RevolutionaryLLM


# ============================================================================
# CONFIGURACIÓN
# ============================================================================

class Config:
    """Configuración del experimento."""
    
    # Datos
    data_dir = "./data"
    seq_length = 128  # Reducido para CPU
    batch_size = 16   # Pequeño para CPU
    
    # Modelo (optimizado para CPU)
    d_model = 128     # Reducido de 512
    n_layers = 4      # Reducido de 12
    d_state = 8       # Reducido de 16
    d_conv = 4
    expand = 2
    dropout = 0.1
    
    # Entrenamiento
    epochs = 10
    learning_rate = 3e-4
    weight_decay = 0.01
    grad_clip = 1.0
    warmup_steps = 100
    
    # Evaluación
    eval_interval = 500
    eval_iters = 50
    generate_interval = 1000
    generate_length = 200
    
    # Sistema
    device = "cpu"
    seed = 42
    
    # Logging
    log_interval = 50
    save_dir = "./checkpoints"


# ============================================================================
# MODELO OPTIMIZADO PARA CPU
# ============================================================================

class TinyRevolutionaryLLM(nn.Module):
    """
    Versión optimizada del LLM revolucionario para CPU.
    
    Simplificaciones:
    - Solo Mamba blocks (más eficiente)
    - Modelo más pequeño
    - Sin operaciones complejas innecesarias
    """
    
    def __init__(self, config: Config, vocab_size: int):
        super().__init__()
        
        self.config = config
        self.vocab_size = vocab_size
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.pos_embedding = nn.Embedding(config.seq_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        
        # Simplified Mamba-like blocks (sin SSM complejo para CPU)
        self.blocks = nn.ModuleList([
            SimplifiedMambaBlock(config)
            for _ in range(config.n_layers)
        ])
        
        # Output
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False)
        
        # Tie embeddings
        self.lm_head.weight = self.token_embedding.weight
        
        # Initialize
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx):
        """Forward pass."""
        B, T = idx.shape
        
        # Embeddings
        tok_emb = self.token_embedding(idx)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.pos_embedding(pos)
        x = self.dropout(tok_emb + pos_emb)
        
        # Through blocks
        for block in self.blocks:
            x = block(x)
        
        # Output
        x = self.norm(x)
        logits = self.lm_head(x)
        
        return logits
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text.
        
        Args:
            idx: Starting tokens (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            
        Returns:
            Generated tokens (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop to seq_length
            idx_cond = idx if idx.size(1) <= self.config.seq_length else idx[:, -self.config.seq_length:]
            
            # Forward
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx


class SimplifiedMambaBlock(nn.Module):
    """
    Bloque simplificado inspirado en Mamba, optimizado para CPU.
    
    Usa convoluciones y gating en lugar de SSM complejo.
    """
    
    def __init__(self, config: Config):
        super().__init__()
        
        self.norm = nn.LayerNorm(config.d_model)
        
        # Convolución para contexto local
        self.conv = nn.Conv1d(
            config.d_model,
            config.d_model,
            kernel_size=config.d_conv,
            padding=config.d_conv - 1,
            groups=config.d_model
        )
        
        # Proyecciones
        self.proj_in = nn.Linear(config.d_model, config.d_model * config.expand * 2)
        self.proj_out = nn.Linear(config.d_model * config.expand, config.d_model)
        
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        """Forward pass."""
        residual = x
        x = self.norm(x)
        
        # Proyección y split
        x_proj = self.proj_in(x)
        x1, x2 = x_proj.chunk(2, dim=-1)
        
        # Convolución (contexto local)
        x1_t = x1.transpose(1, 2)
        x1_conv = self.conv(x1_t)[:, :, :x1_t.size(2)]
        x1 = x1_conv.transpose(1, 2)
        
        # Activación y gating
        x1 = F.silu(x1)
        x = x1 * torch.sigmoid(x2)
        
        # Proyección de salida
        x = self.proj_out(x)
        x = self.dropout(x)
        
        return x + residual


# ============================================================================
# ENTRENAMIENTO
# ============================================================================

def train_epoch(model, train_loader, optimizer, scheduler, config, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}")
    
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs = inputs.to(config.device)
        targets = targets.to(config.device)
        
        # Forward
        logits = model(inputs)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        # Update
        optimizer.step()
        scheduler.step()
        
        # Track
        total_loss += loss.item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.6f}'
        })
    
    return total_loss / len(train_loader)


@torch.no_grad()
def evaluate(model, val_loader, config):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    
    for inputs, targets in val_loader:
        inputs = inputs.to(config.device)
        targets = targets.to(config.device)
        
        logits = model(inputs)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        total_loss += loss.item()
    
    return total_loss / len(val_loader)


def generate_text(model, dataset, config, prompt="ROMEO:", length=200):
    """Generate text from model."""
    model.eval()
    
    # Encode prompt
    prompt_ids = [dataset.char_to_idx[ch] for ch in prompt if ch in dataset.char_to_idx]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=config.device)
    
    # Generate
    generated = model.generate(idx, max_new_tokens=length, temperature=0.8, top_k=50)
    
    # Decode
    generated_ids = generated[0].tolist()
    text = ''.join([dataset.idx_to_char[i] for i in generated_ids if i in dataset.idx_to_char])
    
    return text


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80)
    print("DEMO: TinyShakespeare con LLM Revolucionario (CPU)")
    print("=" * 80)
    
    # Config
    config = Config()
    
    # Set seed
    torch.manual_seed(config.seed)
    
    # Create directories
    os.makedirs(config.save_dir, exist_ok=True)
    
    # Load data
    print("\n1. Cargando datos...")
    train_loader, val_loader, vocab_size = get_dataloaders(
        data_dir=config.data_dir,
        seq_length=config.seq_length,
        batch_size=config.batch_size
    )
    
    # Create model
    print("\n2. Creando modelo...")
    model = TinyRevolutionaryLLM(config, vocab_size)
    model = model.to(config.device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parámetros: {n_params:,}")
    print(f"   Tamaño estimado: {n_params * 4 / 1024 / 1024:.2f} MB")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Scheduler
    total_steps = len(train_loader) * config.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=config.learning_rate * 0.1
    )
    
    # Training
    print("\n3. Entrenando...")
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    
    for epoch in range(config.epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, config, epoch)
        train_losses.append(train_loss)
        
        # Evaluate
        val_loss = evaluate(model, val_loader, config)
        val_losses.append(val_loss)
        
        # Perplexity
        train_ppl = torch.exp(torch.tensor(train_loss)).item()
        val_ppl = torch.exp(torch.tensor(val_loss)).item()
        
        print(f"\nEpoch {epoch + 1}/{config.epochs}:")
        print(f"  Train Loss: {train_loss:.4f} | Perplexity: {train_ppl:.2f}")
        print(f"  Val Loss: {val_loss:.4f} | Perplexity: {val_ppl:.2f}")
        
        # Generate sample
        if (epoch + 1) % 2 == 0:
            print("\n  Generando texto...")
            text = generate_text(model, train_loader.dataset, config, length=150)
            print(f"  {text[:150]}...")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(config.save_dir, 'best_model.pt'))
            print(f"  ✅ Mejor modelo guardado (val_loss: {val_loss:.4f})")
    
    # Plot results
    print("\n4. Resultados finales...")
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Progress')
    plt.grid(True)
    plt.savefig(os.path.join(config.save_dir, 'training_curves.png'))
    print(f"   Gráfica guardada en {config.save_dir}/training_curves.png")
    
    # Final generation
    print("\n5. Generación final de texto...")
    prompts = ["ROMEO:", "JULIET:", "First Citizen:"]
    
    for prompt in prompts:
        print(f"\n   Prompt: {prompt}")
        text = generate_text(model, train_loader.dataset, config, prompt=prompt, length=200)
        print(f"   {text}\n")
    
    # Summary
    print("\n" + "=" * 80)
    print("RESUMEN")
    print("=" * 80)
    print(f"✅ Entrenamiento completado en {config.epochs} epochs")
    print(f"✅ Mejor val loss: {best_val_loss:.4f}")
    print(f"✅ Mejor perplexity: {torch.exp(torch.tensor(best_val_loss)).item():.2f}")
    print(f"✅ Modelo guardado en {config.save_dir}/best_model.pt")
    print(f"✅ Parámetros del modelo: {n_params:,}")
    
    print("\n" + "=" * 80)
    print("¡Entrenamiento exitoso! 🎉")
    print("=" * 80)


if __name__ == "__main__":
    main()
