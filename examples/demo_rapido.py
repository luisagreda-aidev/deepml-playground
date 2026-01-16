"""
DEMO RÁPIDO: TinyShakespeare - Versión de prueba

Versión reducida para demostración rápida (2 epochs)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import sys
import os
import time
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.dataset import get_dataloaders


# ============================================================================
# CONFIGURACIÓN REDUCIDA PARA DEMO
# ============================================================================

class Config:
    """Configuración reducida para demo rápido."""
    
    # Datos
    data_dir = "./data"
    seq_length = 64      # Reducido para demo
    batch_size = 32      # Aumentado para demo
    
    # Modelo (muy pequeño para demo)
    d_model = 64         # Muy reducido
    n_layers = 2         # Solo 2 capas
    d_state = 8
    d_conv = 4
    expand = 2
    dropout = 0.1
    
    # Entrenamiento (muy corto para demo)
    epochs = 2           # Solo 2 epochs para demo
    learning_rate = 3e-4
    weight_decay = 0.01
    grad_clip = 1.0
    
    # Sistema
    device = "cpu"
    seed = 42
    
    # Logging
    log_interval = 50
    save_dir = "./checkpoints"


# ============================================================================
# MODELO SIMPLIFICADO
# ============================================================================

class SimpleLLM(nn.Module):
    """Modelo simplificado para demo rápido."""
    
    def __init__(self, config: Config, vocab_size: int):
        super().__init__()
        
        self.config = config
        self.vocab_size = vocab_size
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.pos_embedding = nn.Embedding(config.seq_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        
        # Simple blocks
        self.blocks = nn.ModuleList([
            SimpleBlock(config)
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
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx):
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
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.seq_length else idx[:, -self.config.seq_length:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx


class SimpleBlock(nn.Module):
    """Bloque simplificado."""
    
    def __init__(self, config: Config):
        super().__init__()
        
        self.norm = nn.LayerNorm(config.d_model)
        self.linear1 = nn.Linear(config.d_model, config.d_model * config.expand)
        self.linear2 = nn.Linear(config.d_model * config.expand, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = F.gelu(self.linear1(x))
        x = self.linear2(x)
        x = self.dropout(x)
        return x + residual


# ============================================================================
# ENTRENAMIENTO
# ============================================================================

def train_epoch(model, train_loader, optimizer, config, epoch):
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Limitar batches para demo
        if batch_idx >= 100:  # Solo 100 batches por epoch
            break
    
    return total_loss / min(len(train_loader), 100)


@torch.no_grad()
def evaluate(model, val_loader, config):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    n_batches = 0
    
    for inputs, targets in val_loader:
        inputs = inputs.to(config.device)
        targets = targets.to(config.device)
        
        logits = model(inputs)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        total_loss += loss.item()
        n_batches += 1
        
        # Limitar batches para demo
        if n_batches >= 20:
            break
    
    return total_loss / n_batches


def generate_text(model, dataset, config, prompt="ROMEO:", length=100):
    """Generate text from model."""
    model.eval()
    
    # Encode prompt
    prompt_ids = [dataset.char_to_idx[ch] for ch in prompt if ch in dataset.char_to_idx]
    if not prompt_ids:
        prompt_ids = [0]
    
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=config.device)
    
    # Generate
    generated = model.generate(idx, max_new_tokens=length, temperature=0.8, top_k=50)
    
    # Decode
    generated_ids = generated[0].tolist()
    text = ''.join([dataset.idx_to_char.get(i, '?') for i in generated_ids])
    
    return text


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80)
    print("DEMO RÁPIDO: TinyShakespeare (2 epochs)")
    print("=" * 80)
    
    # Config
    config = Config()
    torch.manual_seed(config.seed)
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
    model = SimpleLLM(config, vocab_size)
    model = model.to(config.device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parámetros: {n_params:,}")
    print(f"   Tamaño: {n_params * 4 / 1024 / 1024:.2f} MB")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Training
    print("\n3. Entrenando (2 epochs, ~100 batches cada uno)...")
    
    for epoch in range(config.epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, config, epoch)
        
        # Evaluate
        val_loss = evaluate(model, val_loader, config)
        
        # Perplexity
        train_ppl = torch.exp(torch.tensor(train_loss)).item()
        val_ppl = torch.exp(torch.tensor(val_loss)).item()
        
        print(f"\nEpoch {epoch + 1}/{config.epochs}:")
        print(f"  Train Loss: {train_loss:.4f} | Perplexity: {train_ppl:.2f}")
        print(f"  Val Loss: {val_loss:.4f} | Perplexity: {val_ppl:.2f}")
        
        # Generate sample
        print("\n  Generando texto...")
        text = generate_text(model, train_loader.dataset, config, length=100)
        print(f"  {text[:100]}...")
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
    }, os.path.join(config.save_dir, 'demo_model.pt'))
    
    print("\n" + "=" * 80)
    print("DEMO COMPLETADO")
    print("=" * 80)
    print(f"✅ Modelo entrenado en 2 epochs")
    print(f"✅ Parámetros: {n_params:,}")
    print(f"✅ Modelo guardado en {config.save_dir}/demo_model.pt")
    
    # Final generation
    print("\n4. Generación final:")
    prompts = ["ROMEO:", "JULIET:"]
    
    for prompt in prompts:
        print(f"\n   Prompt: {prompt}")
        text = generate_text(model, train_loader.dataset, config, prompt=prompt, length=150)
        print(f"   {text}\n")
    
    print("=" * 80)
    print("✅ ¡Demo exitoso! El sistema funciona correctamente.")
    print("=" * 80)


if __name__ == "__main__":
    main()
