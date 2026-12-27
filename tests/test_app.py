"""Unit tests for Phase 5 app.py helper functions (no browser required).

Mocks Streamlit-dependent services and tests real PDF ingestion, duplicate
detection, persistence, clear/rebuild, formatting, and CSV export helpers.

Run from the project root with the virtual environment activated:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src import config as app_config

app_config.configure_runtime_threading()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymupdf  # noqa: E402

import app as campus_app  # noqa: E402
from src.embeddings import EmbeddingGenerator, l2_normalize  # noqa: E402
from src.metrics import CSV_COLUMNS  # noqa: E402
from src.vector_store import NumPyVectorStore  # noqa: E402


class _FakeEmbeddingModel:
    """Deterministic lightweight stand-in matching SentenceTransformer.encode()."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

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
        return l2_normalize(arr) if normalize_embeddings else arr


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestAppHelpers(unittest.TestCase):
    """Verify UI-independent helper workflows in app.py."""

    def _make_store_and_embedder(self, tmp_dir: str) -> tuple[NumPyVectorStore, EmbeddingGenerator]:
        base = Path(tmp_dir)
        store = NumPyVectorStore(
            dimension=4,
            index_path=base / "store" / "embeddings.npy",
            metadata_path=base / "store" / "chunks_metadata.json",
            manifest_path=base / "store" / "manifest.json",
        )
        gen = EmbeddingGenerator(embedding_dim=4, model=_FakeEmbeddingModel(dim=4))
        return store, gen

    def test_format_helpers_never_fabricate_missing_values(self) -> None:
        self.assertEqual(campus_app.format_metric_value(None, suffix="%"), "N/A")
        self.assertEqual(campus_app.format_metric_value(42.345, suffix="%", decimals=1), "42.3%")
        self.assertEqual(campus_app.format_duration(None), "N/A")
        self.assertEqual(campus_app.format_duration(0.25), "250 ms")
        self.assertEqual(campus_app.format_duration(1.85), "1.85 s")

    def test_save_uploaded_pdf_sanitizes_and_avoids_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dest = Path(tmp_dir) / "raw_pdfs"
            pdf1 = _make_pdf_bytes(["Minimum attendance is 75 percent."])
            pdf2 = _make_pdf_bytes(["Library opens at 8 AM every day."])

            path1, hash1, created1 = campus_app.save_uploaded_pdf("Handbook (2026).pdf", pdf1, dest)
            self.assertTrue(created1)
            self.assertEqual(path1.name, "Handbook_2026.pdf")

            # Same bytes reuse existing file without duplicating
            path1_dup, hash1_dup, created1_dup = campus_app.save_uploaded_pdf(
                "Handbook (2026).pdf", pdf1, dest
            )
            self.assertFalse(created1_dup)
            self.assertEqual(path1_dup, path1)
            self.assertEqual(hash1_dup, hash1)

            # Different bytes with same filename get a hash suffix instead of overwriting
            path2, hash2, created2 = campus_app.save_uploaded_pdf("Handbook (2026).pdf", pdf2, dest)
            self.assertTrue(created2)
            self.assertNotEqual(path2, path1)
            self.assertNotEqual(hash2, hash1)
            self.assertIn(hash2[:8], path2.name)

    def test_ingest_duplicate_validation_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir) / "raw_pdfs"
            store, gen = self._make_store_and_embedder(tmp_dir)

            valid_pdf = _make_pdf_bytes(
                [
                    "Attendance policy: 75 percent required.",
                    "",  # blank page 2
                    "Exam policy: bring student ID card.",
                ]
            )
            scanned_pdf = _make_pdf_bytes([""])

            progress_events: list[tuple[float, str]] = []
            results = campus_app.ingest_uploaded_pdfs(
                uploaded_items=[
                    ("Policy.pdf", valid_pdf),
                    ("Policy_copy.pdf", valid_pdf),  # duplicate content hash
                    ("notes.txt", b"not a pdf"),
                    ("empty.pdf", b""),
                    ("corrupt.pdf", b"broken pdf bytes"),
                    ("scanned.pdf", scanned_pdf),
                ],
                vector_store=store,
                embedding_generator=gen,
                raw_pdfs_dir=raw_dir,
                progress_callback=lambda frac, msg: progress_events.append((frac, msg)),
            )

            statuses = [item["status"] for item in results]
            self.assertEqual(
                statuses,
                ["indexed", "duplicate", "error", "error", "error", "warning"],
            )
            self.assertGreater(len(progress_events), 0)
            self.assertEqual(progress_events[-1][0], 1.0)

            # Invalid uploaded file should be cleaned up from raw_pdfs/
            saved_names = [p.name for p in campus_app.list_raw_pdf_files(raw_dir)]
            self.assertNotIn("corrupt.pdf", saved_names)
            self.assertIn("Policy.pdf", saved_names)

            # Verify persistence across a fresh NumPyVectorStore instance
            reloaded = NumPyVectorStore(
                dimension=4,
                index_path=store.index_path,
                metadata_path=store.metadata_path,
                manifest_path=store.manifest_path,
            )
            self.assertTrue(reloaded.load())
            self.assertEqual(reloaded.total_documents, 1)
            self.assertEqual(reloaded.total_vectors, 2)
            pages = sorted(item["page_number"] for item in reloaded.metadata)
            self.assertEqual(pages, [1, 3])  # 1-based page numbers preserved

    def test_rebuild_and_clear_all_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir) / "raw_pdfs"
            store, gen = self._make_store_and_embedder(tmp_dir)
            pdf_bytes = _make_pdf_bytes(["Library hours: 8 AM to 10 PM daily."])

            campus_app.ingest_uploaded_pdfs(
                uploaded_items=[("Library.pdf", pdf_bytes)],
                vector_store=store,
                embedding_generator=gen,
                raw_pdfs_dir=raw_dir,
            )
            self.assertEqual(store.total_documents, 1)
            self.assertEqual(len(campus_app.list_raw_pdf_files(raw_dir)), 1)

            # Rebuild keeps saved PDFs and re-indexes cleanly
            rebuild_results = campus_app.rebuild_index_from_disk(
                vector_store=store,
                embedding_generator=gen,
                raw_pdfs_dir=raw_dir,
            )
            self.assertEqual(len(rebuild_results), 1)
            self.assertEqual(rebuild_results[0]["status"], "indexed")
            self.assertEqual(store.total_documents, 1)

            # Clear all removes both index files and saved PDFs
            removed = campus_app.clear_all_data(
                vector_store=store,
                raw_pdfs_dir=raw_dir,
                delete_saved_pdfs=True,
            )
            self.assertEqual(removed, 1)
            self.assertTrue(store.is_empty)
            self.assertEqual(campus_app.list_raw_pdf_files(raw_dir), [])

    def test_build_analytics_export_bytes(self) -> None:
        df = pd.DataFrame(
            [{"question": "Q1?", "outcome": "answered", "response_time_s": 1.2}],
            columns=CSV_COLUMNS,
        )
        csv_bytes = campus_app.build_analytics_export_bytes(df)
        decoded = csv_bytes.decode("utf-8")
        self.assertIn("question", decoded)
        self.assertIn("Q1?", decoded)
        self.assertIn("answered", decoded)


if __name__ == "__main__":
    unittest.main()
