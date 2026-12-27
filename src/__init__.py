"""CampusMind AI core modules package.

Applies safe single-threaded BLAS/OpenMP environment variables before any
submodule imports NumPy, PyTorch, or Sentence Transformers.
"""

from src.config import configure_runtime_threading

configure_runtime_threading()
