"""
GPU Utilities - Optimización para GPU

Funciones para manejar GPU de forma eficiente.
"""

import torch
from typing import Optional, Union, List


class GPUManager:
    """
    Gestor de GPU para el framework.
    
    Features:
    - Auto-detección de GPU
    - Multi-GPU support
    - Mixed precision training
    - Memory management
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize GPU manager.
        
        Args:
            device: Device string ('cuda', 'cpu', 'cuda:0', etc.)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.is_cuda = self.device.type == 'cuda'
        
        if self.is_cuda:
            self.gpu_count = torch.cuda.device_count()
            self.gpu_name = torch.cuda.get_device_name(0)
            self.gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        else:
            self.gpu_count = 0
            self.gpu_name = "CPU"
            self.gpu_memory = 0
    
    def to_device(self, *tensors_or_models):
        """Move tensors or models to device."""
        results = []
        for item in tensors_or_models:
            if isinstance(item, (torch.Tensor, torch.nn.Module)):
                results.append(item.to(self.device))
            else:
                results.append(item)
        
        return results[0] if len(results) == 1 else results
    
    def get_memory_info(self) -> dict:
        """Get GPU memory information."""
        if not self.is_cuda:
            return {'allocated': 0, 'reserved': 0, 'free': 0}
        
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = self.gpu_memory
        free = total - allocated
        
        return {
            'allocated': allocated,
            'reserved': reserved,
            'free': free,
            'total': total
        }
    
    def clear_cache(self):
        """Clear GPU cache."""
        if self.is_cuda:
            torch.cuda.empty_cache()
    
    def get_info(self) -> dict:
        """Get GPU information."""
        info = {
            'device': str(self.device),
            'is_cuda': self.is_cuda,
            'gpu_count': self.gpu_count,
            'gpu_name': self.gpu_name,
            'gpu_memory_gb': self.gpu_memory
        }
        
        if self.is_cuda:
            info['memory'] = self.get_memory_info()
        
        return info
    
    def __repr__(self) -> str:
        """String representation."""
        if self.is_cuda:
            return (
                f"GPUManager(\n"
                f"  device={self.device},\n"
                f"  gpu_count={self.gpu_count},\n"
                f"  gpu_name={self.gpu_name},\n"
                f"  memory={self.gpu_memory:.2f}GB\n"
                f")"
            )
        else:
            return "GPUManager(device=cpu)"


def enable_mixed_precision() -> tuple:
    """
    Enable mixed precision training.
    
    Returns:
        (scaler, autocast_context)
    """
    if torch.cuda.is_available():
        scaler = torch.cuda.amp.GradScaler()
        autocast = torch.cuda.amp.autocast
        return scaler, autocast
    else:
        # Dummy scaler for CPU
        class DummyScaler:
            def scale(self, loss):
                return loss
            def step(self, optimizer):
                optimizer.step()
            def update(self):
                pass
        
        class DummyAutocast:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        
        return DummyScaler(), DummyAutocast


def optimize_for_gpu(model: torch.nn.Module, device: str = 'cuda') -> torch.nn.Module:
    """
    Optimize model for GPU.
    
    Args:
        model: Model to optimize
        device: Target device
        
    Returns:
        Optimized model
    """
    model = model.to(device)
    
    # Enable cudnn benchmarking for faster training
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
    
    return model


def get_optimal_batch_size(
    model: torch.nn.Module,
    input_shape: tuple,
    device: str = 'cuda',
    max_memory_fraction: float = 0.8
) -> int:
    """
    Find optimal batch size for GPU.
    
    Args:
        model: Model to test
        input_shape: Input shape (without batch dimension)
        device: Device to test on
        max_memory_fraction: Maximum fraction of GPU memory to use
        
    Returns:
        Optimal batch size
    """
    if device == 'cpu':
        return 32  # Default for CPU
    
    model = model.to(device)
    model.eval()
    
    # Get available memory
    total_memory = torch.cuda.get_device_properties(0).total_memory
    max_memory = total_memory * max_memory_fraction
    
    # Binary search for optimal batch size
    batch_size = 1
    max_batch = 1024
    
    while batch_size < max_batch:
        try:
            # Test with current batch size
            x = torch.randn(batch_size, *input_shape, device=device)
            with torch.no_grad():
                _ = model(x)
            
            # Check memory usage
            memory_used = torch.cuda.memory_allocated()
            if memory_used > max_memory:
                break
            
            # Double batch size
            batch_size *= 2
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                break
            raise e
        finally:
            torch.cuda.empty_cache()
    
    # Return half of the maximum that worked
    return max(1, batch_size // 2)


if __name__ == "__main__":
    print("Testing GPU Manager...")
    
    manager = GPUManager()
    print(f"\n{manager}")
    print(f"\nInfo: {manager.get_info()}")
    
    if manager.is_cuda:
        print(f"\nMemory: {manager.get_memory_info()}")
    
    print("\n✅ GPU Manager test passed!")
