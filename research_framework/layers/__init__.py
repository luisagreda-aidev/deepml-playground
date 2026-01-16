"""Research Framework - Layers Module"""

from .base_layer import BaseLayer, LayerRegistry

try:
    from .mamba_layer import MambaLayer
except ImportError:
    MambaLayer = None

try:
    from .hope_layer import HopeLayer
except ImportError:
    HopeLayer = None

try:
    from .titans_layer import TitansLayer
except ImportError:
    TitansLayer = None

try:
    from .mixture_experts import MixtureOfExpertsLayer
except ImportError:
    MixtureOfExpertsLayer = None

__all__ = ['BaseLayer', 'LayerRegistry', 'MambaLayer', 'HopeLayer', 'TitansLayer', 'MixtureOfExpertsLayer']
