"""Central configuration for CampusMind AI.

All paths, model identifiers, chunking rules, and retrieval settings live here
so the entire offline RAG pipeline can be tuned from a single file.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Threading / OpenMP stability settings (macOS Apple Silicon + PyTorch/NumPy)
# ---------------------------------------------------------------------------
# Keeps BLAS/OpenMP/PyTorch thread pools single-threaded on macOS arm64 to
# prevent oversubscription and crashes. Must be applied BEFORE importing
# numpy, torch, or sentence-transformers.
TORCH_NUM_THREADS: int = 1

THREAD_ENV_VARS: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def configure_runtime_threading(override: bool = False) -> None:
    """Apply safe single-threaded BLAS/OpenMP environment variables.

    Uses os.environ.setdefault() by default so explicit shell overrides remain
    respected while normal runs are automatically protected against macOS crashes.
    """
    for key, value in THREAD_ENV_VARS.items():
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)

# ---------------------------------------------------------------------------
# Directory & file paths (resolved relative to project root)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_PDFS_DIR: Path = DATA_DIR / "raw_pdfs"
VECTOR_STORE_DIR: Path = DATA_DIR / "vector_store"
LOGS_DIR: Path = DATA_DIR / "logs"

VECTOR_INDEX_PATH: Path = VECTOR_STORE_DIR / "embeddings.npy"
CHUNKS_METADATA_PATH: Path = VECTOR_STORE_DIR / "chunks_metadata.json"
MANIFEST_PATH: Path = VECTOR_STORE_DIR / "manifest.json"
QUERY_LOG_PATH: Path = LOGS_DIR / "query_logs.csv"
APP_LOG_PATH: Path = LOGS_DIR / "campusmind.log"

# ---------------------------------------------------------------------------
# Local LLM settings (Ollama running strictly on localhost)
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
OLLAMA_MODEL: str = "qwen2.5:1.5b"
OLLAMA_TIMEOUT_SECONDS: int = 120
OLLAMA_NUM_CTX: int = 2048
OLLAMA_TEMPERATURE: float = 0.1
OLLAMA_STREAM: bool = False  # Approved decision: non-streaming responses

# ---------------------------------------------------------------------------
# Local embedding settings (Sentence Transformers — offline after 1st download)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE: str = "cpu"  # Fast and reliable on Apple Silicon M4 (16 GB RAM)
EMBEDDING_BATCH_SIZE: int = 32
EMBEDDING_DIM: int = 384
LOCAL_FILES_ONLY: bool = True

# ---------------------------------------------------------------------------
# PDF extraction & chunking settings
# ---------------------------------------------------------------------------
# all-MiniLM-L6-v2 supports up to 256 wordpiece tokens (~900–1200 English chars).
# Keeping chunks at 700 chars (~100–130 words) prevents silent truncation.
CHUNK_SIZE: int = 700
CHUNK_OVERLAP: int = 120
MIN_CHUNK_CHARS: int = 40
MIN_PAGE_TEXT_CHARS: int = 10
MAX_PDF_SIZE_MB: int = 50
ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf",)

# ---------------------------------------------------------------------------
# Retrieval & RAG settings
# ---------------------------------------------------------------------------
DEFAULT_TOP_K: int = 4
MIN_SIMILARITY_SCORE: float = 0.25


def ensure_directories() -> None:
    """Create required runtime directories if they do not already exist."""
    for directory in (RAW_PDFS_DIR, VECTOR_STORE_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
