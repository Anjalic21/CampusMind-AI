"""Unit tests for Phase 2 (local embeddings wrapper and NumPy vector store).

Uses deterministic fake embedding models for fast offline unit testing without
requiring a model download. A separate live-model smoke command is provided in
the phase instructions to verify the locally cached all-MiniLM-L6-v2 model.

Run from the project root with the virtual environment activated:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

# Configure safe BLAS/OpenMP threading before importing numpy or torch
from src import config as app_config

app_config.configure_runtime_threading()

import numpy as np  # noqa: E402

from src.pdf_processor import ProcessedPDF, TextChunk  # noqa: E402

from src.embeddings import (  # noqa: E402
    EmbeddingError,
    EmbeddingGenerator,
    _configure_torch_threads,
    l2_normalize,
)
from src.vector_store import (  # noqa: E402
    NumPyVectorStore,
    VectorStoreCorruptionError,
    VectorStoreDimensionError,
    VectorStoreError,
)


class _FakeSentenceModel:
    """Deterministic lightweight stand-in matching SentenceTransformer.encode()."""

    def __init__(self, dim: int = 4, return_nan: bool = False) -> None:
        self._dim = dim
        self._return_nan = return_nan
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        self.calls.append(list(texts))
        if self._return_nan:
            return np.full((len(texts), self._dim), np.nan, dtype=np.float32)

        rows: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            rows.append(
                [
                    1.0 if "attendance" in lower else 0.0,
                    1.0 if "library" in lower else 0.0,
                    1.0 if "exam" in lower else 0.0,
                    0.2,
                ]
            )
        arr = np.asarray(rows, dtype=np.float32)
        if normalize_embeddings:
            arr = l2_normalize(arr)
        return arr


class TestThreadingConfig(unittest.TestCase):
    """Verify safe single-threaded BLAS/OpenMP/PyTorch runtime settings."""

    def test_required_thread_env_vars_are_defined_and_applied(self) -> None:
        expected = {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        self.assertEqual(app_config.THREAD_ENV_VARS, expected)
        for key, value in expected.items():
            self.assertIn(key, os.environ)
            if os.environ[key] != value:
                self.assertEqual(app_config.THREAD_ENV_VARS[key], value)

    def test_configure_runtime_threading_setdefault_and_override(self) -> None:
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}, clear=True):
            app_config.configure_runtime_threading(override=False)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "4")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "1")
            self.assertEqual(os.environ["VECLIB_MAXIMUM_THREADS"], "1")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")

            app_config.configure_runtime_threading(override=True)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")

    def test_configure_torch_threads_sets_counts_and_handles_runtime_error(self) -> None:
        calls: list[tuple[str, int]] = []
        fake_torch = types.SimpleNamespace(
            set_num_threads=lambda n: calls.append(("intra", n)),
            set_num_interop_threads=lambda n: (_ for _ in ()).throw(
                RuntimeError("already initialized")
            ),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _configure_torch_threads(1)

        self.assertEqual(calls, [("intra", 1)])

        with self.assertRaises(ValueError):
            _configure_torch_threads(0)

    def test_faiss_is_not_imported_or_configured(self) -> None:
        self.assertNotIn("faiss", sys.modules)
        self.assertFalse(hasattr(app_config, "FAISS_INDEX_PATH"))
        self.assertFalse(hasattr(app_config, "FAISS_NUM_THREADS"))
        self.assertEqual(app_config.VECTOR_INDEX_PATH.name, "embeddings.npy")


class TestEmbeddings(unittest.TestCase):
    """Verify EmbeddingGenerator validation, normalization, and offline settings."""

    def test_l2_normalize_unit_norm_and_zero_safe(self) -> None:
        raw = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        normed = l2_normalize(raw)
        self.assertEqual(normed.dtype, np.float32)
        self.assertTrue(normed.flags["C_CONTIGUOUS"])
        self.assertAlmostEqual(float(np.linalg.norm(normed[0])), 1.0, places=5)
        self.assertEqual(float(np.linalg.norm(normed[1])), 0.0)

    def test_constructor_validation_and_offline_default(self) -> None:
        gen = EmbeddingGenerator()
        self.assertTrue(gen.local_files_only)
        self.assertEqual(gen.device, "cpu")
        self.assertEqual(gen.model_name, "sentence-transformers/all-MiniLM-L6-v2")
        self.assertFalse(gen.is_loaded)

        with self.assertRaises(ValueError):
            EmbeddingGenerator(batch_size=0)
        with self.assertRaises(ValueError):
            EmbeddingGenerator(embedding_dim=0)

    def test_embed_texts_and_query_with_fake_model(self) -> None:
        fake_model = _FakeSentenceModel(dim=4)
        gen = EmbeddingGenerator(embedding_dim=4, model=fake_model)

        empty = gen.embed_texts([])
        self.assertEqual(empty.shape, (0, 4))
        self.assertEqual(empty.dtype, np.float32)

        vecs = gen.embed_texts(["Attendance policy", "Library hours"])
        self.assertEqual(vecs.shape, (2, 4))
        self.assertEqual(vecs.dtype, np.float32)
        self.assertTrue(vecs.flags["C_CONTIGUOUS"])
        for row in vecs:
            self.assertAlmostEqual(float(np.linalg.norm(row)), 1.0, places=5)

        q_vec = gen.embed_query("  exam schedule  ")
        self.assertEqual(q_vec.shape, (1, 4))
        self.assertAlmostEqual(float(np.linalg.norm(q_vec[0])), 1.0, places=5)
        self.assertEqual(fake_model.calls[-1], ["exam schedule"])

    def test_embed_rejects_empty_and_non_string_inputs(self) -> None:
        gen = EmbeddingGenerator(embedding_dim=4, model=_FakeSentenceModel(dim=4))
        with self.assertRaises(ValueError):
            gen.embed_texts(["valid", "   "])
        with self.assertRaises(TypeError):
            gen.embed_texts(["valid", 123])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            gen.embed_query("   ")

    def test_embed_rejects_nan_vectors(self) -> None:
        gen = EmbeddingGenerator(embedding_dim=4, model=_FakeSentenceModel(dim=4, return_nan=True))
        with self.assertRaises(EmbeddingError):
            gen.embed_texts(["Attendance rule"])


class TestNumPyVectorStore(unittest.TestCase):
    """Verify NumPy cosine similarity search, metadata, persistence, and error handling."""

    def _make_store(self, tmp_dir: str, dim: int = 4) -> NumPyVectorStore:
        base = Path(tmp_dir)
        return NumPyVectorStore(
            dimension=dim,
            index_path=base / "embeddings.npy",
            metadata_path=base / "chunks_metadata.json",
            manifest_path=base / "manifest.json",
        )

    def _sample_chunks_and_vectors(self) -> tuple[list[TextChunk], np.ndarray]:
        doc_hash = "abc123def4567890"
        chunks = [
            TextChunk(
                chunk_id=f"{doc_hash[:8]}_p1_c0",
                text="Minimum attendance required is 75 percent.",
                source_file="Handbook.pdf",
                page_number=1,
                chunk_index=0,
                file_hash=doc_hash,
                char_count=42,
            ),
            TextChunk(
                chunk_id=f"{doc_hash[:8]}_p3_c0",
                text="The campus library stays open until 22:00.",
                source_file="Handbook.pdf",
                page_number=3,
                chunk_index=0,
                file_hash=doc_hash,
                char_count=42,
            ),
            TextChunk(
                chunk_id=f"{doc_hash[:8]}_p5_c1",
                text="Carry your ID card to every final exam.",
                source_file="Handbook.pdf",
                page_number=5,
                chunk_index=1,
                file_hash=doc_hash,
                char_count=39,
            ),
        ]
        gen = EmbeddingGenerator(embedding_dim=4, model=_FakeSentenceModel(dim=4))
        vectors = gen.embed_texts([c.text for c in chunks])
        return chunks, vectors

    def test_empty_store_search_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir)
            self.assertTrue(store.is_empty)
            self.assertEqual(store.total_vectors, 0)
            self.assertEqual(store.total_documents, 0)
            self.assertFalse(store.load())

            results = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            self.assertEqual(results, [])

            # Saving and reloading an empty store should succeed cleanly
            store.save()
            reloaded = self._make_store(tmp_dir)
            self.assertTrue(reloaded.load())
            self.assertTrue(reloaded.is_empty)

    def test_ranking_normalization_and_zero_vector_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir, dim=3)
            chunks = [
                TextChunk("d_p1_c0", "exact match", "A.pdf", 1, 0, "hashA", 11),
                TextChunk("d_p2_c0", "partial match", "B.pdf", 2, 0, "hashB", 13),
                TextChunk("d_p3_c0", "orthogonal doc", "C.pdf", 3, 0, "hashC", 14),
            ]
            # Deliberately unnormalized vectors with different magnitudes
            raw_vectors = np.array(
                [
                    [10.0, 0.0, 0.0],   # cosine 1.0 with [1, 0, 0]
                    [3.0, 4.0, 0.0],    # cosine 0.6 with [1, 0, 0]
                    [0.0, 0.0, 100.0],  # cosine 0.0 with [1, 0, 0]
                ],
                dtype=np.float32,
            )
            store.add_chunks(chunks, raw_vectors)

            # Stored embeddings must be unit-normalized
            stored = store.embeddings
            for row in stored:
                self.assertAlmostEqual(float(np.linalg.norm(row)), 1.0, places=5)

            # Unnormalized query vector should yield exact cosine ranking without warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                results = store.search(
                    np.array([5.0, 0.0, 0.0], dtype=np.float32),
                    top_k=3,
                    min_score=-1.0,
                )
            runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warnings, [])

            self.assertEqual([r.source_file for r in results], ["A.pdf", "B.pdf", "C.pdf"])
            self.assertAlmostEqual(results[0].score, 1.0, places=5)
            self.assertAlmostEqual(results[1].score, 0.6, places=5)
            self.assertAlmostEqual(results[2].score, 0.0, places=5)

            # min_score filters out orthogonal match
            filtered = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=3, min_score=0.5)
            self.assertEqual([r.source_file for r in filtered], ["A.pdf", "B.pdf"])

            # Zero query vector returns no NaN and filters cleanly under positive min_score
            zero_hits = store.search(np.zeros(3, dtype=np.float32), top_k=3, min_score=0.1)
            self.assertEqual(zero_hits, [])

    def test_add_search_and_metadata_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir)
            chunks, vectors = self._sample_chunks_and_vectors()
            gen = EmbeddingGenerator(embedding_dim=4, model=_FakeSentenceModel(dim=4))

            added = store.add_chunks(
                chunks,
                vectors,
                total_pages=5,
                pages_with_text=3,
                empty_pages=[2, 4],
            )
            self.assertEqual(added, 3)
            self.assertEqual(store.total_vectors, 3)
            self.assertEqual(store.total_documents, 1)

            results = store.search(gen.embed_query("library timings"), top_k=2, min_score=0.5)
            self.assertEqual(len(results), 1)
            top = results[0]
            self.assertEqual(top.source_file, "Handbook.pdf")
            self.assertEqual(top.page_number, 3)
            self.assertEqual(top.document_id, "abc123def4567890")
            self.assertEqual(top.file_hash, "abc123def4567890")
            self.assertIn("library", top.text.lower())
            self.assertAlmostEqual(top.score, 1.0, places=5)

            # Compatible with upcoming RAG pipeline serialization
            result_dict = top.to_dict()
            for key in (
                "score",
                "chunk_id",
                "text",
                "source_file",
                "document_id",
                "file_hash",
                "page_number",
                "chunk_index",
                "char_count",
            ):
                self.assertIn(key, result_dict)

    def test_save_load_roundtrip_atomic_files_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir)
            chunks, vectors = self._sample_chunks_and_vectors()
            gen = EmbeddingGenerator(embedding_dim=4, model=_FakeSentenceModel(dim=4))

            store.add_chunks(chunks, vectors, total_pages=5, pages_with_text=3)
            store.save()

            # Verify exact persisted filenames (no stray .tmp or .tmp.npy files)
            self.assertTrue(store.index_path.exists())
            self.assertTrue(store.metadata_path.exists())
            self.assertTrue(store.manifest_path.exists())
            self.assertEqual(list(Path(tmp_dir).glob("*.tmp*")), [])

            reloaded = self._make_store(tmp_dir)
            self.assertTrue(reloaded.load())
            self.assertEqual(reloaded.total_vectors, 3)
            self.assertEqual(reloaded.total_documents, 1)
            self.assertTrue(reloaded.is_document_indexed("abc123def4567890"))

            results = reloaded.search(gen.embed_query("final exam"), top_k=1, min_score=0.5)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].page_number, 5)
            self.assertEqual(results[0].chunk_index, 1)

            reloaded.clear(delete_files=True)
            self.assertTrue(reloaded.is_empty)
            self.assertEqual(reloaded.total_documents, 0)
            self.assertFalse(reloaded.index_path.exists())
            self.assertFalse(reloaded.metadata_path.exists())
            self.assertFalse(reloaded.manifest_path.exists())

    def test_add_processed_pdf_skips_duplicates_and_empty_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir)
            chunks, vectors = self._sample_chunks_and_vectors()
            pdf = ProcessedPDF(
                source_file="Handbook.pdf",
                file_path="/tmp/Handbook.pdf",
                file_hash="abc123def4567890",
                total_pages=5,
                pages_with_text=3,
                empty_pages=[2, 4],
                chunks=chunks,
                warnings=[],
                is_scanned_or_empty=False,
            )

            self.assertEqual(store.add_processed_pdf(pdf, vectors), 3)
            self.assertEqual(store.add_processed_pdf(pdf, vectors, skip_duplicates=True), 0)
            self.assertEqual(store.total_vectors, 3)

            scanned = ProcessedPDF(
                source_file="Scanned.pdf",
                file_path="/tmp/Scanned.pdf",
                file_hash="deadbeef00001111",
                total_pages=2,
                pages_with_text=0,
                empty_pages=[1, 2],
                chunks=[],
                warnings=["Scanned PDF"],
                is_scanned_or_empty=True,
            )
            self.assertEqual(
                store.add_processed_pdf(scanned, np.empty((0, 4), dtype=np.float32)),
                0,
            )
            self.assertEqual(store.total_documents, 1)

    def test_invalid_vectors_and_arguments_raise_without_mutating_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir, dim=4)
            chunks, vectors = self._sample_chunks_and_vectors()

            with self.assertRaises(VectorStoreDimensionError):
                store.add_chunks(chunks, np.ones((3, 8), dtype=np.float32))

            with self.assertRaises(VectorStoreDimensionError):
                store.add_chunks(chunks, np.ones((12,), dtype=np.float32))

            with self.assertRaises(VectorStoreError):
                store.add_chunks(chunks, vectors[:2])

            nan_vecs = vectors.copy()
            nan_vecs[0, 0] = np.nan
            with self.assertRaises(VectorStoreError):
                store.add_chunks(chunks, nan_vecs)

            inf_vecs = vectors.copy()
            inf_vecs[0, 0] = np.inf
            with self.assertRaises(VectorStoreError):
                store.add_chunks(chunks, inf_vecs)

            bad_chunk = TextChunk(
                chunk_id="bad_p0_c0",
                text="Invalid zero page number",
                source_file="Bad.pdf",
                page_number=0,
                chunk_index=0,
                file_hash="badhash",
                char_count=24,
            )
            with self.assertRaises(ValueError):
                store.add_chunks([bad_chunk], np.ones((1, 4), dtype=np.float32))

            self.assertTrue(store.is_empty)

            # Query validation after adding valid data
            store.add_chunks(chunks, vectors)
            with self.assertRaises(ValueError):
                store.search(np.ones(4, dtype=np.float32), top_k=0)
            with self.assertRaises(VectorStoreDimensionError):
                store.search(np.ones(8, dtype=np.float32))
            with self.assertRaises(VectorStoreError):
                store.search(np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32))

    def test_load_detects_corruption_and_rebuilds_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir)
            chunks, vectors = self._sample_chunks_and_vectors()
            store.add_chunks(chunks, vectors)
            store.save()

            # Missing manifest.json rebuilds gracefully from metadata
            store.manifest_path.unlink()
            reloaded = self._make_store(tmp_dir)
            self.assertTrue(reloaded.load())
            self.assertEqual(reloaded.total_documents, 1)

            # NaN inside persisted embeddings.npy raises corruption error
            corrupt_vecs = vectors.copy()
            corrupt_vecs[0, 0] = np.nan
            with store.index_path.open("wb") as file_obj:
                np.save(file_obj, corrupt_vecs, allow_pickle=False)
            with self.assertRaises(VectorStoreCorruptionError):
                self._make_store(tmp_dir).load()

            # Corrupted binary file raises corruption error
            store.index_path.write_bytes(b"not a valid npy file")
            with self.assertRaises(VectorStoreCorruptionError):
                self._make_store(tmp_dir).load()

            # Restore valid embeddings then truncate metadata -> mismatch error
            with store.index_path.open("wb") as file_obj:
                np.save(file_obj, vectors, allow_pickle=False)
            with store.metadata_path.open("w", encoding="utf-8") as file_obj:
                json.dump(store.metadata[:1], file_obj)
            with self.assertRaises(VectorStoreCorruptionError):
                self._make_store(tmp_dir).load()

            # Missing metadata alongside existing embeddings.npy -> corruption error
            store.metadata_path.unlink()
            with self.assertRaises(VectorStoreCorruptionError):
                self._make_store(tmp_dir).load()

    def test_load_detects_dimension_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = self._make_store(tmp_dir, dim=4)
            chunks, vectors = self._sample_chunks_and_vectors()
            store.add_chunks(chunks, vectors)
            store.save()

            wrong_dim = self._make_store(tmp_dir, dim=8)
            with self.assertRaises(VectorStoreDimensionError):
                wrong_dim.load()


if __name__ == "__main__":
    unittest.main()
