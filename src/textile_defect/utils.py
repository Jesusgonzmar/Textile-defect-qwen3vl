"""Pequenas utilidades compartidas (torch se importa de forma perezosa, para
que este modulo tambien funcione en entornos sin GPU ni torch instalado,
como el pipeline de datos de las Fases 1-3)."""
from __future__ import annotations

import gc
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fija la semilla de Python, NumPy y (si esta instalado) PyTorch/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # entornos solo-datos no necesitan torch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_memory() -> None:
    """Recolector de basura + liberacion de cache de GPU, si hay una."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
