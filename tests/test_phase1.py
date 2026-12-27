"""Lightweight stdlib unit tests for Phase 1 (config, utils, pdf_processor).

Run from the project root with the virtual environment activated:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from src import config
from src.utils import (
    clean_text,
    compute_bytes_hash,
    compute_file_hash,
    sanitize_filename,
)

try:
    import pymupdf

    from src.pdf_processor import (
        CorruptedPDFError,
        PDFProcessingError,
        chunk_text,
        process_multiple_pdfs,
        process_pdf,
    )

    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False


class TestConfig(unittest.TestCase):
    """Verify core configuration invariants and offline-only defaults."""

    def test_ollama_base_url_is_plain_string(self) -> None:
        self.assertIsInstance(config.OLLAMA_BASE_URL, str)
        self.assertEqual(config.OLLAMA_BASE_URL, "http://127.0.0.1:11434")
        for forbidden in ("[", "]", "(", ")"):
            self.assertNotIn(forbidden, config.OLLAMA_BASE_URL)

    def test_offline_and_approved_defaults(self) -> None:
        self.assertFalse(config.OLLAMA_STREAM)
        self.assertTrue(config.LOCAL_FILES_ONLY)
        self.assertEqual(config.EMBEDDING_DEVICE, "cpu")
        self.assertGreater(config.CHUNK_SIZE, 0)
        self.assertGreaterEqual(config.CHUNK_OVERLAP, 0)
        self.assertLess(config.CHUNK_OVERLAP, config.CHUNK_SIZE)

    def test_paths_under_base_dir(self) -> None:
        self.assertTrue(config.RAW_PDFS_DIR.is_relative_to(config.BASE_DIR))
        self.assertTrue(config.VECTOR_STORE_DIR.is_relative_to(config.BASE_DIR))
        self.assertTrue(config.LOGS_DIR.is_relative_to(config.BASE_DIR))
        self.assertEqual(config.APP_LOG_PATH.parent, config.LOGS_DIR)


class TestUtils(unittest.TestCase):
    """Verify text cleanup, filename sanitization, and SHA-256 hashing."""

    def test_clean_text_normalizes_whitespace_and_hyphens(self) -> None:
        raw = "algo-\nrithm\x00\u200b   test\xa0line\r\n\r\n\r\nCS-\n101   syllabus  "
        expected = "algorithm test line\n\nCS-\n101 syllabus"
        self.assertEqual(clean_text(raw), expected)

    def test_clean_text_handles_empty_and_none(self) -> None:
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   \n\t  "), "")
        self.assertEqual(clean_text(None), "")  # type: ignore[arg-type]

    def test_sanitize_filename_paths_and_special_chars(self) -> None:
        self.assertEqual(
            sanitize_filename("../../CS 101 Syllabus (2026)!.pdf"),
            "CS_101_Syllabus_2026.pdf",
        )
        self.assertEqual(
            sanitize_filename("..\\..\\docs\\Midterm Notes.PDF"),
            "Midterm_Notes.pdf",
        )
        self.assertEqual(sanitize_filename(""), "document.pdf")
        self.assertEqual(sanitize_filename(None), "document.pdf")
        self.assertEqual(sanitize_filename("???.pdf"), "document.pdf")

    def test_sanitize_filename_truncates_long_stems(self) -> None:
        long_name = ("a" * 200) + ".pdf"
        sanitized = sanitize_filename(long_name)
        self.assertTrue(sanitized.endswith(".pdf"))
        self.assertEqual(len(Path(sanitized).stem), 120)

    def test_hashing_matches_sha256(self) -> None:
        payload = b"CampusMind AI offline test payload"
        expected = hashlib.sha256(payload).hexdigest()
        self.assertEqual(compute_bytes_hash(payload), expected)

        with tempfile.TemporaryDirectory() as tmp_dir:
            sample = Path(tmp_dir) / "sample.bin"
            sample.write_bytes(payload)
            self.assertEqual(compute_file_hash(sample), expected)

        with self.assertRaises(FileNotFoundError):
            compute_file_hash("/nonexistent/campusmind_missing.pdf")

        with self.assertRaises(TypeError):
            compute_bytes_hash("not bytes")  # type: ignore[arg-type]


@unittest.skipUnless(PYMUPDF_AVAILABLE, "pymupdf is not installed in this environment")
class TestChunking(unittest.TestCase):
    """Verify chunking boundaries, overlap, short trailing text, and termination."""

    def test_empty_and_short_pages(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n  "), [])
        self.assertEqual(chunk_text("Short"), [])  # Below default min_single_page_chars (10)
        short_notice = "Exam Date: May 12, 2027."
        self.assertEqual(chunk_text(short_notice), [short_notice])

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("Some sample text.", chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("Some sample text.", chunk_size=100, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            chunk_text("Some sample text.", chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            chunk_text("Some sample text.", chunk_size=100, chunk_overlap=10, min_chunk_chars=-5)

    def test_short_trailing_chunk_preserved_without_overlap(self) -> None:
        tail = "Room 204. Due!"  # 14 chars (< default MIN_CHUNK_CHARS=40)
        body = ("A" * 100) + tail
        chunks = chunk_text(body, chunk_size=100, chunk_overlap=0, min_chunk_chars=40)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0], "A" * 100)
        self.assertEqual(chunks[1], tail)

    def test_short_trailing_chunk_preserved_with_small_overlap(self) -> None:
        tail = "Submit by May 5."  # 16 chars
        body = ("B" * 100) + tail
        chunks = chunk_text(body, chunk_size=100, chunk_overlap=10, min_chunk_chars=40)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[1].endswith(tail))
        self.assertIn("B" * 10, chunks[1])  # Overlap preserved

    def test_overlap_carries_context_across_chunks(self) -> None:
        sentences = [
            f"Sentence {i:02d}: University attendance policy requires 75 percent presence."
            for i in range(1, 20)
        ]
        text = " ".join(sentences)
        chunks = chunk_text(text, chunk_size=260, chunk_overlap=70)
        self.assertGreater(len(chunks), 2)

        for idx in range(len(chunks) - 1):
            curr_words = chunks[idx].split()
            next_words = chunks[idx + 1].split()
            overlap_exists = any(
                curr_words[-k:] == next_words[:k]
                for k in range(1, min(len(curr_words), len(next_words)) + 1)
            )
            self.assertTrue(overlap_exists, f"Expected overlap between chunk {idx} and {idx + 1}")

        for chunk in chunks:
            self.assertLessEqual(len(chunk), 260)

    def test_no_skipped_text_on_unbroken_token_and_tiny_chunk_size(self) -> None:
        unbroken = "X" * 245
        chunks = chunk_text(unbroken, chunk_size=60, chunk_overlap=15)
        self.assertTrue(all(1 <= len(c) <= 60 for c in chunks))
        self.assertTrue(chunks[0].startswith("X" * 60))
        self.assertTrue(chunks[-1].endswith("X" * 15))

        # Edge case: chunk_size = 1 with spaces must terminate and preserve all chars
        tiny_chunks = chunk_text("a b c d e f", chunk_size=1, chunk_overlap=0, min_chunk_chars=40)
        self.assertEqual(tiny_chunks, ["a", "b", "c", "d", "e", "f"])

    def test_natural_boundary_preserves_every_sentence(self) -> None:
        sentences = [
            f"Fact {i}: Campus library closes at {18 + (i % 5)}:00 on weekdays."
            for i in range(1, 25)
        ]
        text = "\n\n".join(sentences)
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(chunks), 2)
        joined = "\n".join(chunks)
        for sentence in sentences:
            self.assertIn(sentence, joined)


@unittest.skipUnless(PYMUPDF_AVAILABLE, "pymupdf is not installed in this environment")
class TestPDFProcessing(unittest.TestCase):
    """End-to-end tests using temporary real PDFs created via PyMuPDF."""

    def _create_sample_pdf(self, pdf_path: Path) -> None:
        doc = pymupdf.open()

        # Page 1: concise text
        page1 = doc.new_page()
        page1.insert_text((72, 72), "Page one: Minimum attendance required is 75 percent.")

        # Page 2: intentionally blank (simulates image-only or empty page)
        doc.new_page()

        # Page 3: multi-chunk text ending with a short unique trailing passage
        page3 = doc.new_page()
        lines = [
            f"Rule {i}: Students must carry their university ID card during all exams."
            for i in range(1, 18)
        ]
        lines.append("Room 404. Final notice.")
        page3.insert_textbox(pymupdf.Rect(50, 50, 550, 780), "\n".join(lines), fontsize=10)

        doc.save(str(pdf_path))
        doc.close()

    def test_process_pdf_preserves_page_numbers_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "University Handbook (2026).pdf"
            self._create_sample_pdf(pdf_path)

            result = process_pdf(pdf_path, chunk_size=220, chunk_overlap=30)
            expected_hash = compute_file_hash(pdf_path)

            self.assertEqual(result.total_pages, 3)
            self.assertEqual(result.pages_with_text, 2)
            self.assertEqual(result.empty_pages, [2])
            self.assertFalse(result.is_scanned_or_empty)
            self.assertTrue(len(result.warnings) >= 1)
            self.assertEqual(result.file_hash, expected_hash)
            self.assertEqual(result.source_file, "University_Handbook_2026.pdf")

            # Verify 1-based page numbers (page 2 blank, so only 1 and 3 appear)
            page_numbers = {chunk.page_number for chunk in result.chunks}
            self.assertEqual(page_numbers, {1, 3})

            for chunk in result.chunks:
                self.assertEqual(chunk.source_file, "University_Handbook_2026.pdf")
                self.assertEqual(chunk.file_hash, expected_hash)
                self.assertGreaterEqual(chunk.page_number, 1)
                self.assertEqual(chunk.char_count, len(chunk.text))
                self.assertTrue(
                    chunk.chunk_id.startswith(f"{expected_hash[:8]}_p{chunk.page_number}_c")
                )
                as_dict = chunk.to_dict()
                self.assertIn("page_number", as_dict)
                self.assertIn("source_file", as_dict)
                self.assertIn("file_hash", as_dict)

            # Confirm short trailing passage on page 3 was preserved
            page3_text = " ".join(c.text for c in result.chunks if c.page_number == 3)
            self.assertIn("Room 404. Final notice.", page3_text)

    def test_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)

            with self.assertRaises(PDFProcessingError):
                process_pdf(tmp / "missing.pdf")

            txt_file = tmp / "notes.txt"
            txt_file.write_text("hello", encoding="utf-8")
            with self.assertRaises(PDFProcessingError):
                process_pdf(txt_file)

            empty_pdf = tmp / "empty.pdf"
            empty_pdf.write_bytes(b"")
            with self.assertRaises(CorruptedPDFError):
                process_pdf(empty_pdf)

            bad_pdf = tmp / "corrupted.pdf"
            bad_pdf.write_bytes(b"not a real pdf binary")
            with self.assertRaises(CorruptedPDFError):
                process_pdf(bad_pdf)

    def test_process_multiple_pdfs_isolates_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            valid_pdf = tmp / "valid.pdf"
            self._create_sample_pdf(valid_pdf)
            invalid_pdf = tmp / "broken.pdf"
            invalid_pdf.write_bytes(b"invalid")

            processed, errors = process_multiple_pdfs([valid_pdf, invalid_pdf])
            self.assertEqual(len(processed), 1)
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["file"], "broken.pdf")


if __name__ == "__main__":
    unittest.main()
