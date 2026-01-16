"""Research Framework - Optimizers Module"""

from .base_optimizer import BaseOptimizer, OptimizerRegistry

try:
    from .deep_optimizer import DeepOptimizer
except ImportError:
    DeepOptimizer = None

try:
    from .meta_optimizer import MetaOptimizer
except ImportError:
    MetaOptimizer = None

try:
    from .adaptive_optimizer import AdaptiveOptimizer
except ImportError:
    AdaptiveOptimizer = None

__all__ = ['BaseOptimizer', 'OptimizerRegistry', 'DeepOptimizer', 'MetaOptimizer', 'AdaptiveOptimizer']
