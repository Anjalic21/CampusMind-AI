"""Offline embedding generation using Sentence Transformers (all-MiniLM-L6-v2).

Enforces strictly local model loading (no cloud APIs and no runtime downloads).
The model must be cached once locally before running fully offline.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from src.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    LOCAL_FILES_ONLY,
    TORCH_NUM_THREADS,
    configure_runtime_threading,
)

# Must run before importing numpy, torch, or sentence-transformers
configure_runtime_threading()

import numpy as np  # noqa: E402

from src.utils import get_logger  # noqa: E402

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class EmbeddingError(Exception):
    """Base exception for local embedding loading or encoding failures."""


class EmbeddingModelNotCachedError(EmbeddingError):
    """Raised when the embedding model is missing from the local cache."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _enforce_offline_env() -> None:
    """Set Hugging Face offline flags before importing sentence-transformers."""
    configure_runtime_threading()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _configure_torch_threads(num_threads: int = TORCH_NUM_THREADS) -> None:
    """Cap PyTorch CPU intra-op and inter-op threads safely on macOS."""
    if num_threads <= 0:
        raise ValueError("num_threads must be a positive integer.")

    try:
        import torch
    except ImportError:
        return

    try:
        torch.set_num_threads(num_threads)
    except Exception as exc:
        logger.warning("Could not set torch num_threads=%d: %s", num_threads, exc)

    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(num_threads)
        except RuntimeError as exc:
            # PyTorch raises RuntimeError if inter-op threads were already set
            # or after parallel work has begun; safe to ignore on repeated calls.
            logger.debug("Skipping torch set_num_interop_threads(%d): %s", num_threads, exc)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized contiguous float32 vectors without dividing by zero.

    When vectors are L2-normalized, dot product equals exact cosine similarity.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normalized = arr / safe_norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


# ---------------------------------------------------------------------------
# Embedding generator
# ---------------------------------------------------------------------------
class EmbeddingGenerator:
    """Lazy-loaded local embedding generator backed by Sentence Transformers."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str = EMBEDDING_DEVICE,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        local_files_only: bool = LOCAL_FILES_ONLY,
        embedding_dim: int = EMBEDDING_DIM,
        model: Optional[Any] = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self.embedding_dim = embedding_dim
        self._model: Optional[Any] = model

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying embedding model is already in memory."""
        return self._model is not None

    def load_model(self) -> Any:
        """Load the SentenceTransformer model strictly from local disk (cached singleton)."""
        if self._model is not None:
            return self._model

        if self.local_files_only:
            _enforce_offline_env()

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. Activate your virtual environment "
                "and run: pip install -r requirements.txt"
            ) from exc

        _configure_torch_threads(TORCH_NUM_THREADS)

        logger.info(
            "Loading local embedding model '%s' on device='%s' (local_files_only=%s)...",
            self.model_name,
            self.device,
            self.local_files_only,
        )

        try:
            model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=self.local_files_only,
            )
        except (OSError, FileNotFoundError, ValueError) as exc:
            logger.error("Failed to load local embedding model '%s': %s", self.model_name, exc)
            raise EmbeddingModelNotCachedError(
                f"Embedding model '{self.model_name}' was not found in the local cache. "
                "Cache it once while online using:\n"
                f"python -c \"from sentence_transformers import SentenceTransformer; "
                f"SentenceTransformer('{self.model_name}')\""
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error loading embedding model: %s", exc)
            raise EmbeddingError(
                f"Could not initialize local embedding model '{self.model_name}': {exc}"
            ) from exc

        detected_dim = None
        if hasattr(model, "get_sentence_embedding_dimension"):
            try:
                detected_dim = model.get_sentence_embedding_dimension()
            except Exception:
                detected_dim = None

        if isinstance(detected_dim, int) and detected_dim > 0:
            if detected_dim != self.embedding_dim:
                logger.warning(
                    "Model '%s' reported dimension %d (configured: %d). Updating to %d.",
                    self.model_name,
                    detected_dim,
                    self.embedding_dim,
                    detected_dim,
                )
            self.embedding_dim = detected_dim

        self._model = model
        logger.info("Local embedding model loaded (dim=%d).", self.embedding_dim)
        return self._model

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Encode a list of non-empty strings into a contiguous float32 matrix."""
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        cleaned_texts: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                raise TypeError(f"Expected string at index {idx}, got {type(item).__name__}.")
            stripped = item.strip()
            if not stripped:
                raise ValueError(f"Cannot embed empty or whitespace-only text at index {idx}.")
            cleaned_texts.append(stripped)

        model = self.load_model()

        try:
            raw_vectors = model.encode(
                cleaned_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
        except Exception as exc:
            logger.exception("Embedding generation failed: %s", exc)
            raise EmbeddingError(f"Failed to generate local embeddings: {exc}") from exc

        vectors = np.asarray(raw_vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] != len(cleaned_texts):
            raise EmbeddingError(
                f"Unexpected embedding shape {vectors.shape} for {len(cleaned_texts)} text(s)."
            )

        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError("Generated embeddings contain NaN or infinite values.")

        if normalize:
            vectors = l2_normalize(vectors)
        else:
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single user question into a normalized (1, dim) float32 array."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        return self.embed_texts([query.strip()], normalize=True)


# ---------------------------------------------------------------------------
# Module-level singleton helper
# ---------------------------------------------------------------------------
_default_generator: Optional[EmbeddingGenerator] = None


def get_embedding_generator() -> EmbeddingGenerator:
    """Return a shared EmbeddingGenerator instance configured from src.config."""
    global _default_generator
    if _default_generator is None:
        _default_generator = EmbeddingGenerator()
    return _default_generator
