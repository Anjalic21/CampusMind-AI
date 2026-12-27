"""Local NumPy vector store with persisted metadata and document manifest.

Replaces FAISS to avoid macOS Apple Silicon duplicate libomp.dylib conflicts
between PyTorch and faiss-cpu wheels. Stores L2-normalized float32 embeddings
and computes exact cosine similarity locally using NumPy.

Persists three files inside data/vector_store/:
  - embeddings.npy       : 2D float32 NumPy matrix (num_chunks, dimension)
  - chunks_metadata.json : Per-chunk metadata (text, source_file, document_id,
                           file_hash, page_number, chunk_index, chunk_id)
  - manifest.json        : Document-level summary & SHA-256 duplicate tracking
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from src.config import (
    CHUNKS_METADATA_PATH,
    DEFAULT_TOP_K,
    EMBEDDING_DIM,
    MANIFEST_PATH,
    MIN_SIMILARITY_SCORE,
    VECTOR_INDEX_PATH,
    configure_runtime_threading,
)

# Must run before importing numpy (macOS OpenMP/BLAS stability)
configure_runtime_threading()

import numpy as np  # noqa: E402

from src.embeddings import l2_normalize  # noqa: E402
from src.pdf_processor import ProcessedPDF, TextChunk  # noqa: E402
from src.utils import get_logger  # noqa: E402

logger = get_logger(__name__)

_REQUIRED_METADATA_KEYS = (
    "chunk_id",
    "text",
    "source_file",
    "page_number",
    "file_hash",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class VectorStoreError(Exception):
    """Base exception for local vector store operations."""


class VectorStoreDimensionError(VectorStoreError):
    """Raised when embedding dimensions do not match the vector store."""


class VectorStoreCorruptionError(VectorStoreError):
    """Raised when persisted embeddings/metadata files are invalid or out of sync."""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    """A single retrieved PDF chunk with similarity score and full citation metadata."""

    score: float
    chunk_id: str
    text: str
    source_file: str
    document_id: str
    file_hash: str
    page_number: int  # 1-based page number
    chunk_index: int
    char_count: int

    def to_dict(self) -> dict[str, Union[str, int, float]]:
        """Convert search result to a JSON-serializable dictionary."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically using a temporary sibling file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    """Write a NumPy .npy array atomically without triggering auto-.npy renaming."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        # Passing an open binary file object prevents np.save() from appending ".npy"
        with tmp_path.open("wb") as file_obj:
            np.save(file_obj, array, allow_pickle=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _chunk_to_metadata(chunk: TextChunk) -> dict[str, Union[str, int]]:
    """Serialize a TextChunk while explicitly preserving document_id and page_number."""
    record = chunk.to_dict()
    # Explicit document_id alias alongside file_hash for downstream modules/analytics
    record["document_id"] = chunk.file_hash
    return record


# ---------------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------------
class NumPyVectorStore:
    """Persistent local NumPy vector store using exact cosine similarity."""

    def __init__(
        self,
        dimension: int = EMBEDDING_DIM,
        index_path: Union[Path, str] = VECTOR_INDEX_PATH,
        metadata_path: Union[Path, str] = CHUNKS_METADATA_PATH,
        manifest_path: Union[Path, str] = MANIFEST_PATH,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer.")

        self.dimension = dimension
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.manifest_path = Path(manifest_path)

        self._embeddings: np.ndarray = np.empty((0, self.dimension), dtype=np.float32)
        self._metadata: list[dict[str, Any]] = []
        self._manifest: dict[str, dict[str, Any]] = {}

    # -----------------------------------------------------------------------
    # Status properties
    # -----------------------------------------------------------------------
    @property
    def total_vectors(self) -> int:
        """Number of vectors currently stored in the index."""
        return int(self._embeddings.shape[0])

    @property
    def total_documents(self) -> int:
        """Number of unique PDF documents recorded in the manifest."""
        return len(self._manifest)

    @property
    def is_empty(self) -> bool:
        """Return True if the store contains no indexed vectors."""
        return self.total_vectors == 0

    @property
    def embeddings(self) -> np.ndarray:
        """Return a read-only copy of stored normalized float32 embeddings."""
        return self._embeddings.copy()

    @property
    def indexed_documents(self) -> list[dict[str, Any]]:
        """Return shallow copies of document manifest entries."""
        return [dict(doc) for doc in self._manifest.values()]

    @property
    def metadata(self) -> list[dict[str, Any]]:
        """Return shallow copies of stored chunk metadata entries."""
        return [dict(item) for item in self._metadata]

    def is_document_indexed(self, document_id: str) -> bool:
        """Return True if a document hash/ID is already indexed."""
        return document_id in self._manifest

    # -----------------------------------------------------------------------
    # Validation helpers
    # -----------------------------------------------------------------------
    def _validate_embeddings(self, embeddings: np.ndarray, expected_count: int) -> np.ndarray:
        """Validate shape, dimension, finiteness, and normalize vectors for cosine search."""
        try:
            arr = np.asarray(embeddings, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise VectorStoreDimensionError(f"Embeddings could not be converted to float32: {exc}") from exc

        if arr.ndim != 2:
            raise VectorStoreDimensionError(
                f"Expected 2D embedding matrix, got shape {arr.shape}."
            )
        if arr.shape[0] != expected_count:
            raise VectorStoreError(
                f"Embedding count ({arr.shape[0]}) does not match chunk count ({expected_count})."
            )
        if arr.shape[1] != self.dimension:
            raise VectorStoreDimensionError(
                f"Embedding dimension ({arr.shape[1]}) does not match index dimension ({self.dimension})."
            )
        if not np.all(np.isfinite(arr)):
            raise VectorStoreError("Embeddings contain NaN or infinite values.")

        normalized = l2_normalize(arr)
        if not np.all(np.isfinite(normalized)):
            raise VectorStoreError("Normalized embeddings contain NaN or infinite values.")
        return normalized

    def _rebuild_manifest_from_metadata(self) -> dict[str, dict[str, Any]]:
        """Fallback helper to reconstruct manifest entries from chunk metadata."""
        rebuilt: dict[str, dict[str, Any]] = {}
        for item in self._metadata:
            doc_id = str(item.get("document_id") or item["file_hash"])
            if doc_id not in rebuilt:
                rebuilt[doc_id] = {
                    "document_id": doc_id,
                    "file_hash": item["file_hash"],
                    "source_file": item["source_file"],
                    "chunk_count": 0,
                    "total_pages": None,
                    "pages_with_text": None,
                    "empty_pages": [],
                    "warnings": [],
                    "indexed_at": None,
                }
            rebuilt[doc_id]["chunk_count"] += 1
        return rebuilt

    # -----------------------------------------------------------------------
    # Write operations
    # -----------------------------------------------------------------------
    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: np.ndarray,
        total_pages: Optional[int] = None,
        pages_with_text: Optional[int] = None,
        empty_pages: Optional[list[int]] = None,
        warnings: Optional[list[str]] = None,
    ) -> int:
        """Add chunks and their matching normalized embeddings atomically."""
        if not chunks:
            return 0

        normalized_vecs = self._validate_embeddings(embeddings, expected_count=len(chunks))

        # Validate all metadata before mutating embeddings, metadata, or manifest
        new_records: list[dict[str, Union[str, int]]] = []
        grouped_counts: dict[str, dict[str, Any]] = {}

        for chunk in chunks:
            if chunk.page_number < 1:
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' has invalid page_number={chunk.page_number} "
                    "(must be 1-based)."
                )
            if not chunk.text or not chunk.text.strip():
                raise ValueError(f"Chunk '{chunk.chunk_id}' has empty text.")

            record = _chunk_to_metadata(chunk)
            new_records.append(record)

            doc_id = chunk.file_hash
            if doc_id not in grouped_counts:
                grouped_counts[doc_id] = {
                    "source_file": chunk.source_file,
                    "count": 0,
                }
            grouped_counts[doc_id]["count"] += 1

        # All validation passed — append matrix, metadata, and manifest
        if self._embeddings.shape[0] == 0:
            self._embeddings = np.ascontiguousarray(normalized_vecs.copy(), dtype=np.float32)
        else:
            self._embeddings = np.ascontiguousarray(
                np.vstack([self._embeddings, normalized_vecs]),
                dtype=np.float32,
            )

        self._metadata.extend(new_records)

        timestamp = datetime.now(timezone.utc).isoformat()
        single_doc_batch = len(grouped_counts) == 1

        for doc_id, info in grouped_counts.items():
            existing = self._manifest.get(doc_id)
            if existing is None:
                self._manifest[doc_id] = {
                    "document_id": doc_id,
                    "file_hash": doc_id,
                    "source_file": info["source_file"],
                    "chunk_count": info["count"],
                    "total_pages": total_pages if single_doc_batch else None,
                    "pages_with_text": pages_with_text if single_doc_batch else None,
                    "empty_pages": list(empty_pages or []) if single_doc_batch else [],
                    "warnings": list(warnings or []) if single_doc_batch else [],
                    "indexed_at": timestamp,
                }
            else:
                existing["chunk_count"] = int(existing.get("chunk_count", 0)) + info["count"]
                existing["indexed_at"] = timestamp

        logger.info(
            "Added %d vector(s) to NumPy vector store (total vectors=%d, total docs=%d).",
            len(chunks),
            self.total_vectors,
            self.total_documents,
        )
        return len(chunks)

    def add_processed_pdf(
        self,
        processed_pdf: ProcessedPDF,
        embeddings: np.ndarray,
        skip_duplicates: bool = True,
    ) -> int:
        """Index a Phase 1 ProcessedPDF object while preserving full document metadata."""
        if skip_duplicates and self.is_document_indexed(processed_pdf.file_hash):
            logger.info(
                "Skipping already-indexed PDF '%s' (hash=%s...).",
                processed_pdf.source_file,
                processed_pdf.file_hash[:8],
            )
            return 0

        if processed_pdf.is_scanned_or_empty or not processed_pdf.chunks:
            logger.warning(
                "Skipping '%s': no text chunks available to index.",
                processed_pdf.source_file,
            )
            return 0

        return self.add_chunks(
            chunks=processed_pdf.chunks,
            embeddings=embeddings,
            total_pages=processed_pdf.total_pages,
            pages_with_text=processed_pdf.pages_with_text,
            empty_pages=processed_pdf.empty_pages,
            warnings=processed_pdf.warnings,
        )

    # -----------------------------------------------------------------------
    # Search
    # -----------------------------------------------------------------------
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> list[SearchResult]:
        """Search for the top-K most similar chunks by exact cosine similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if self.is_empty:
            return []

        try:
            query_arr = np.asarray(query_embedding, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise VectorStoreDimensionError(
                f"Query embedding could not be converted to float32: {exc}"
            ) from exc

        if query_arr.ndim == 1:
            query_arr = query_arr.reshape(1, -1)
        if query_arr.shape != (1, self.dimension):
            raise VectorStoreDimensionError(
                f"Expected query embedding shape (1, {self.dimension}), got {query_arr.shape}."
            )
        if not np.all(np.isfinite(query_arr)):
            raise VectorStoreError("Query embedding contains NaN or infinite values.")

        normalized_query = l2_normalize(query_arr)
        if not np.all(np.isfinite(normalized_query)):
            raise VectorStoreError("Normalized query embedding contains NaN or infinite values.")

        k = min(top_k, self.total_vectors)

        try:
            # All rows and query are unit-normalized finite float32 values in [-1, 1].
            # Using elementwise multiply + float64 sum computes exact cosine similarity
            # with high numerical accuracy and avoids spurious macOS Accelerate (vecLib)
            # float32 matmul floating-point status warnings on Apple Silicon.
            scores = np.sum(
                self._embeddings * normalized_query[0],
                axis=1,
                dtype=np.float64,
            )
        except Exception as exc:
            logger.exception("NumPy cosine similarity search failed: %s", exc)
            raise VectorStoreError(f"Similarity search failed: {exc}") from exc

        if not np.all(np.isfinite(scores)):
            raise VectorStoreError("Similarity scores contain NaN or infinite values.")

        # Clamp minor float rounding drift (e.g., 1.0000001 -> 1.0)
        scores = np.clip(scores, -1.0, 1.0)

        # Stable descending sort so ties keep deterministic insertion order
        top_indices = np.argsort(-scores, kind="mergesort")[:k]

        results: list[SearchResult] = []
        for idx in top_indices.tolist():
            score = float(scores[idx])
            if score < min_score:
                continue

            item = self._metadata[idx]
            results.append(
                SearchResult(
                    score=score,
                    chunk_id=str(item["chunk_id"]),
                    text=str(item["text"]),
                    source_file=str(item["source_file"]),
                    document_id=str(item.get("document_id") or item["file_hash"]),
                    file_hash=str(item["file_hash"]),
                    page_number=int(item["page_number"]),
                    chunk_index=int(item.get("chunk_index", 0)),
                    char_count=int(item.get("char_count", len(str(item["text"])))),
                )
            )

        return results

    # -----------------------------------------------------------------------
    # Persistence (save / load / clear)
    # -----------------------------------------------------------------------
    def save(self) -> None:
        """Persist embeddings matrix, chunk metadata, and manifest atomically to disk."""
        if self._embeddings.shape[0] != len(self._metadata):
            raise VectorStoreCorruptionError(
                f"Cannot save inconsistent store: {self._embeddings.shape[0]} vectors vs "
                f"{len(self._metadata)} metadata records."
            )

        try:
            _atomic_write_npy(self.index_path, self._embeddings)
            _atomic_write_json(self.metadata_path, self._metadata)
            _atomic_write_json(self.manifest_path, self._manifest)
        except Exception as exc:
            logger.exception("Failed to save vector store: %s", exc)
            raise VectorStoreError(f"Could not save vector store to disk: {exc}") from exc

        logger.info(
            "Saved NumPy vector store (%d vectors, %d documents) to '%s'.",
            self.total_vectors,
            self.total_documents,
            self.index_path.parent,
        )

    def load(self) -> bool:
        """Load persisted embeddings matrix, metadata, and manifest from disk.

        Returns:
            True if an existing index was loaded, False if no saved index exists yet.
        """
        index_exists = self.index_path.exists()
        metadata_exists = self.metadata_path.exists()

        if not index_exists and not metadata_exists:
            logger.info("No saved vector store found at '%s'. Starting fresh.", self.index_path.parent)
            return False

        if index_exists != metadata_exists:
            raise VectorStoreCorruptionError(
                f"Incomplete vector store on disk: '{self.index_path.name}' and "
                f"'{self.metadata_path.name}' must both exist. Please clear and rebuild the index."
            )

        try:
            loaded_raw = np.load(self.index_path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            logger.error("Failed to read embeddings file '%s': %s", self.index_path, exc)
            raise VectorStoreCorruptionError(
                f"Could not read embeddings file '{self.index_path.name}': {exc}"
            ) from exc

        if not isinstance(loaded_raw, np.ndarray):
            raise VectorStoreCorruptionError(
                f"Embeddings file '{self.index_path.name}' does not contain a single NumPy array."
            )

        if not (
            np.issubdtype(loaded_raw.dtype, np.floating)
            or np.issubdtype(loaded_raw.dtype, np.integer)
        ):
            raise VectorStoreCorruptionError(
                f"Embeddings file '{self.index_path.name}' has non-numeric dtype '{loaded_raw.dtype}'."
            )

        if loaded_raw.ndim != 2:
            raise VectorStoreCorruptionError(
                f"Saved embeddings must be 2D, got shape {loaded_raw.shape}."
            )

        if loaded_raw.shape[1] != self.dimension:
            raise VectorStoreDimensionError(
                f"Saved embeddings dimension ({loaded_raw.shape[1]}) does not match expected "
                f"dimension ({self.dimension})."
            )

        loaded_embeddings = np.asarray(loaded_raw, dtype=np.float32)
        if not np.all(np.isfinite(loaded_embeddings)):
            raise VectorStoreCorruptionError(
                f"Saved embeddings file '{self.index_path.name}' contains NaN or infinite values."
            )

        loaded_embeddings = l2_normalize(loaded_embeddings)

        try:
            with self.metadata_path.open("r", encoding="utf-8") as file_obj:
                loaded_metadata = json.load(file_obj)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Failed to read metadata '%s': %s", self.metadata_path, exc)
            raise VectorStoreCorruptionError(
                f"Could not read metadata file '{self.metadata_path.name}': {exc}"
            ) from exc

        if not isinstance(loaded_metadata, list):
            raise VectorStoreCorruptionError("chunks_metadata.json must contain a JSON list.")

        if loaded_embeddings.shape[0] != len(loaded_metadata):
            raise VectorStoreCorruptionError(
                f"Vector store mismatch: {loaded_embeddings.shape[0]} vectors vs "
                f"{len(loaded_metadata)} metadata records."
            )

        for idx, item in enumerate(loaded_metadata):
            if not isinstance(item, dict):
                raise VectorStoreCorruptionError(f"Metadata entry {idx} is not a JSON object.")
            missing = [key for key in _REQUIRED_METADATA_KEYS if key not in item]
            if missing:
                raise VectorStoreCorruptionError(
                    f"Metadata entry {idx} is missing required key(s): {missing}"
                )
            if "document_id" not in item:
                item["document_id"] = item["file_hash"]

        loaded_manifest: dict[str, dict[str, Any]]
        if self.manifest_path.exists():
            try:
                with self.manifest_path.open("r", encoding="utf-8") as file_obj:
                    raw_manifest = json.load(file_obj)
                if not isinstance(raw_manifest, dict):
                    raise VectorStoreCorruptionError("manifest.json must contain a JSON object.")
                loaded_manifest = raw_manifest
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    "Could not read manifest '%s' (%s). Rebuilding manifest from metadata.",
                    self.manifest_path,
                    exc,
                )
                loaded_manifest = {}
        else:
            logger.warning("manifest.json missing; rebuilding manifest from chunk metadata.")
            loaded_manifest = {}

        self._embeddings = np.ascontiguousarray(loaded_embeddings, dtype=np.float32)
        self._metadata = loaded_metadata
        self._manifest = (
            loaded_manifest
            if (loaded_manifest or not loaded_metadata)
            else self._rebuild_manifest_from_metadata()
        )

        logger.info(
            "Loaded NumPy vector store (%d vectors, %d documents) from '%s'.",
            self.total_vectors,
            self.total_documents,
            self.index_path.parent,
        )
        return True

    def clear(self, delete_files: bool = True) -> None:
        """Clear all vectors, metadata, and manifest entries (approved Clear/Rebuild flow)."""
        self._embeddings = np.empty((0, self.dimension), dtype=np.float32)
        self._metadata = []
        self._manifest = {}

        if delete_files:
            for path in (self.index_path, self.metadata_path, self.manifest_path):
                if path.exists():
                    path.unlink(missing_ok=True)

        logger.info("Cleared NumPy vector store (delete_files=%s).", delete_files)
