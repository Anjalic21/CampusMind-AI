"""PDF text extraction and page-preserving chunking using PyMuPDF.

Each page is extracted and chunked independently so every chunk retains its
exact 1-based page number for grounded citations throughout the RAG pipeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Union

try:
    import pymupdf
except ImportError as exc:  # pragma: no cover - depends on user environment
    raise ImportError(
        "PyMuPDF is not installed. Activate your virtual environment and run: "
        "pip install -r requirements.txt"
    ) from exc

from src.config import (
    ALLOWED_EXTENSIONS,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_PDF_SIZE_MB,
    MIN_CHUNK_CHARS,
    MIN_PAGE_TEXT_CHARS,
)
from src.utils import clean_text, compute_file_hash, get_logger, sanitize_filename

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class PDFProcessingError(Exception):
    """Base exception for errors during PDF validation or extraction."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a PDF is password-protected or encrypted."""


class CorruptedPDFError(PDFProcessingError):
    """Raised when a PDF cannot be opened or parsed by PyMuPDF."""


class FileSizeLimitError(PDFProcessingError):
    """Raised when a PDF exceeds the configured maximum file size."""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class PageContent:
    """Cleaned text extracted from a single PDF page."""

    source_file: str
    page_number: int  # 1-based page number
    text: str
    char_count: int


@dataclass
class TextChunk:
    """A single overlapping chunk linked strictly to one source file and page."""

    chunk_id: str
    text: str
    source_file: str
    page_number: int  # 1-based page number
    chunk_index: int  # 0-based index within the page
    file_hash: str
    char_count: int

    def to_dict(self) -> dict[str, Union[str, int]]:
        """Convert chunk metadata to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class ProcessedPDF:
    """Summary and extracted chunks produced for a single PDF document."""

    source_file: str
    file_path: str
    file_hash: str
    total_pages: int
    pages_with_text: int
    empty_pages: list[int] = field(default_factory=list)
    chunks: list[TextChunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_scanned_or_empty: bool = False


# ---------------------------------------------------------------------------
# Validation & extraction
# ---------------------------------------------------------------------------
def validate_pdf_file(
    file_path: Union[Path, str],
    max_size_mb: int = MAX_PDF_SIZE_MB,
) -> Path:
    """Validate that a path points to a readable, non-empty PDF within size limits."""
    if max_size_mb <= 0:
        raise ValueError("max_size_mb must be a positive integer.")

    path = Path(file_path)

    if not path.exists():
        raise PDFProcessingError(f"PDF file not found: {path}")
    if not path.is_file():
        raise PDFProcessingError(f"Path is not a file: {path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise PDFProcessingError(
            f"Unsupported file type '{path.suffix}' for '{path.name}'. Only PDF files are allowed."
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise CorruptedPDFError(f"PDF file '{path.name}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise FileSizeLimitError(
            f"PDF '{path.name}' is {size_mb:.1f} MB, exceeding the {max_size_mb} MB limit."
        )

    return path


def extract_pages_from_pdf(
    file_path: Union[Path, str],
    source_name: Optional[str] = None,
    min_page_text_chars: int = MIN_PAGE_TEXT_CHARS,
) -> tuple[list[PageContent], int, list[int]]:
    """Extract cleaned text page-by-page using PyMuPDF.

    Args:
        file_path: Path to the local PDF file.
        source_name: Display/citation filename (defaults to sanitized file name).
        min_page_text_chars: Minimum characters required for a page to count as text-bearing.

    Returns:
        (pages_with_content, total_pages, empty_page_numbers)
        All page numbers are 1-based.
    """
    path = validate_pdf_file(file_path)
    display_name = sanitize_filename(source_name) if source_name else sanitize_filename(path.name)

    pages: list[PageContent] = []
    empty_pages: list[int] = []

    try:
        with pymupdf.open(str(path)) as doc:
            if doc.is_encrypted:
                raise EncryptedPDFError(
                    f"PDF '{display_name}' is password-protected. Please upload an unlocked PDF."
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise CorruptedPDFError(f"PDF '{display_name}' contains 0 pages.")

            for page_idx in range(total_pages):
                page_number = page_idx + 1  # Strictly 1-based for citations
                page = doc[page_idx]
                raw_text = page.get_text("text")
                cleaned = clean_text(raw_text)

                if len(cleaned) < min_page_text_chars:
                    empty_pages.append(page_number)
                    continue

                pages.append(
                    PageContent(
                        source_file=display_name,
                        page_number=page_number,
                        text=cleaned,
                        char_count=len(cleaned),
                    )
                )

    except PDFProcessingError:
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        logger.error("Failed to read PDF '%s': %s", display_name, exc)
        raise CorruptedPDFError(
            f"Could not read '{display_name}'. The file may be corrupted or not a valid PDF."
        ) from exc
    except OSError as exc:
        logger.error("OS error reading PDF '%s': %s", display_name, exc)
        raise PDFProcessingError(f"Could not access file '{display_name}': {exc}") from exc

    return pages, total_pages, empty_pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def _find_natural_split(text: str, search_start: int, max_end: int) -> int:
    """Find a clean break point inside text[search_start:max_end].

    Prefers paragraph breaks, then sentence endings, then line breaks, then spaces.
    Falls back to max_end if no suitable boundary exists.
    """
    window = text[search_start:max_end]

    # 1. Paragraph break
    pos = window.rfind("\n\n")
    if pos != -1:
        return search_start + pos + 2

    # 2. Sentence ending
    best_sentence_end = -1
    for marker in (". ", "? ", "! ", ".\n", "?\n", "!\n"):
        pos = window.rfind(marker)
        if pos != -1:
            candidate = search_start + pos + len(marker)
            if candidate > best_sentence_end:
                best_sentence_end = candidate
    if best_sentence_end != -1:
        return best_sentence_end

    # 3. Single newline
    pos = window.rfind("\n")
    if pos != -1:
        return search_start + pos + 1

    # 4. Space
    pos = window.rfind(" ")
    if pos != -1:
        return search_start + pos + 1

    return max_end


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
    min_single_page_chars: int = MIN_PAGE_TEXT_CHARS,
) -> list[str]:
    """Split text into overlapping chunks while preserving all meaningful text.

    Guarantees:
    - Every emitted chunk has 1 <= len(chunk) <= chunk_size.
    - No uncovered non-whitespace text is skipped (including short trailing
      passages below min_chunk_chars).
    - Every loop iteration strictly advances the window start (cannot hang).
    - Chunks that contain only already-covered overlap text are not emitted.

    Args:
        text: Cleaned text from a single page.
        chunk_size: Maximum length of each chunk in characters.
        chunk_overlap: Approximate overlap between consecutive chunks in characters.
        min_chunk_chars: Kept for API compatibility; must be >= 0. Short trailing
            or boundary chunks containing new uncovered text are preserved rather
            than discarded.
        min_single_page_chars: Minimum length to keep when a page fits in a single chunk.

    Returns:
        List of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must be >= 0.")
    if min_single_page_chars < 0:
        raise ValueError("min_single_page_chars must be >= 0.")

    cleaned = clean_text(text)
    text_len = len(cleaned)
    if text_len == 0:
        return []

    # Short page fits in a single chunk (keep even brief factual slides/notices)
    if text_len <= chunk_size:
        return [cleaned] if text_len >= min_single_page_chars else []

    chunks: list[str] = []
    start = 0
    prev_end = 0  # Exclusive index of the end of the last emitted chunk

    while start < text_len:
        orig_start = start
        tentative_end = min(orig_start + chunk_size, text_len)

        if tentative_end < text_len:
            search_start = orig_start + (chunk_size // 2)
            if search_start < tentative_end:
                end = _find_natural_split(cleaned, search_start, tentative_end)
            else:
                end = tentative_end
            # Safety guard: keep end strictly inside (orig_start, tentative_end]
            if end <= orig_start or end > tentative_end:
                end = tentative_end
        else:
            end = text_len

        # Skip leading whitespace for this chunk without mutating orig_start
        piece_start = orig_start
        while piece_start < end and cleaned[piece_start].isspace():
            piece_start += 1

        # Emit chunk whenever it contains any uncovered non-whitespace text past prev_end.
        # This preserves short trailing passages (even when < min_chunk_chars) while
        # avoiding duplicate chunks made solely of overlap text.
        if piece_start < end and end > prev_end:
            new_start = max(piece_start, prev_end)
            if cleaned[new_start:end].strip():
                piece = cleaned[piece_start:end].strip()
                if piece:
                    chunks.append(piece)
                    prev_end = end

        if end >= text_len:
            break

        # Step backward by chunk_overlap to preserve context across boundaries
        next_start = max(end - chunk_overlap, orig_start + 1)

        # If next_start falls mid-word, move forward to the next whitespace boundary
        # while staying <= end so characters after `end` are never skipped.
        if (
            0 < next_start < text_len
            and next_start < end
            and not cleaned[next_start - 1].isspace()
        ):
            ws_pos = -1
            for idx in range(next_start, end):
                if cleaned[idx].isspace():
                    ws_pos = idx
                    break
            if ws_pos != -1:
                candidate = ws_pos + 1
                if candidate <= end:
                    next_start = candidate

        # Hard invariants:
        # 1. start > orig_start (strict forward progress -> cannot infinite-loop)
        # 2. start <= end       (no gap past end -> cannot skip uncovered text)
        start = min(max(next_start, orig_start + 1), end)

    return chunks


# ---------------------------------------------------------------------------
# High-level pipeline functions
# ---------------------------------------------------------------------------
def process_pdf(
    file_path: Union[Path, str],
    source_name: Optional[str] = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> ProcessedPDF:
    """Validate, extract, and chunk a single PDF while preserving page numbers."""
    path = validate_pdf_file(file_path)
    display_name = sanitize_filename(source_name) if source_name else sanitize_filename(path.name)
    file_hash = compute_file_hash(path)

    logger.info("Processing PDF '%s' (hash=%s...)", display_name, file_hash[:8])

    pages, total_pages, empty_pages = extract_pages_from_pdf(
        file_path=path,
        source_name=display_name,
    )

    warnings: list[str] = []
    chunks: list[TextChunk] = []

    for page in pages:
        page_chunks = chunk_text(
            text=page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_idx, chunk_str in enumerate(page_chunks):
            chunk_id = f"{file_hash[:8]}_p{page.page_number}_c{chunk_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_str,
                    source_file=display_name,
                    page_number=page.page_number,
                    chunk_index=chunk_idx,
                    file_hash=file_hash,
                    char_count=len(chunk_str),
                )
            )

    is_scanned_or_empty = len(chunks) == 0
    if is_scanned_or_empty:
        warnings.append(
            f"No extractable text found in '{display_name}'. "
            "It may be a scanned/image-only PDF (OCR is not supported in this version)."
        )
        logger.warning("%s", warnings[-1])
    elif empty_pages:
        preview = ", ".join(str(p) for p in empty_pages[:10])
        suffix = f" (+{len(empty_pages) - 10} more)" if len(empty_pages) > 10 else ""
        warnings.append(
            f"Skipped {len(empty_pages)} page(s) with little or no extractable text "
            f"in '{display_name}': page(s) {preview}{suffix}."
        )
        logger.warning("%s", warnings[-1])

    logger.info(
        "Finished '%s': %d/%d page(s) with text, %d chunk(s) created.",
        display_name,
        len(pages),
        total_pages,
        len(chunks),
    )

    return ProcessedPDF(
        source_file=display_name,
        file_path=str(path.resolve()),
        file_hash=file_hash,
        total_pages=total_pages,
        pages_with_text=len(pages),
        empty_pages=empty_pages,
        chunks=chunks,
        warnings=warnings,
        is_scanned_or_empty=is_scanned_or_empty,
    )


def process_multiple_pdfs(
    file_paths: list[Union[Path, str]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[list[ProcessedPDF], list[dict[str, str]]]:
    """Process multiple PDFs sequentially without letting one error stop the batch.

    Returns:
        (processed_pdfs, errors) where each error dict has 'file' and 'error'.
    """
    processed: list[ProcessedPDF] = []
    errors: list[dict[str, str]] = []

    for fp in file_paths:
        try:
            result = process_pdf(
                file_path=fp,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            processed.append(result)
        except PDFProcessingError as exc:
            name = Path(fp).name
            logger.error("Skipping '%s': %s", name, exc)
            errors.append({"file": name, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive batch guard
            name = Path(fp).name
            logger.exception("Unexpected error processing '%s': %s", name, exc)
            errors.append({"file": name, "error": f"Unexpected error: {exc}"})

    return processed, errors
