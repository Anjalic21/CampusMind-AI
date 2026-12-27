"""Utility helpers for CampusMind AI.

Provides consistent logging (console + local file), SHA-256 hashing for
duplicate PDF detection, filename sanitization, and PDF text cleanup.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Optional, Union

from src.config import APP_LOG_PATH, LOGS_DIR

_HASH_CHUNK_SIZE = 65536  # 64 KB blocks to keep RAM usage flat on large PDFs


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger that writes to console and data/logs/.

    Guards against adding duplicate handlers during repeated imports or
    Streamlit script reruns.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(APP_LOG_PATH, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("Could not open log file '%s': %s. Using console only.", APP_LOG_PATH, exc)

    return logger


def compute_file_hash(file_path: Union[Path, str]) -> str:
    """Compute the SHA-256 hex digest of a local file without loading it all into RAM."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found for hashing: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a regular file: {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as file_obj:
        while True:
            block = file_obj.read(_HASH_CHUNK_SIZE)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    """Compute the SHA-256 hex digest of raw bytes (e.g., uploaded PDF content)."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("Expected bytes or bytearray for hashing.")
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(filename: Optional[str]) -> str:
    """Make a filename safe for local storage while keeping its extension.

    Example:
        '../../CS 101 Syllabus (2026)!.pdf' -> 'CS_101_Syllabus_2026.pdf'
    """
    if not filename or not str(filename).strip():
        return "document.pdf"

    # Normalize Windows-style backslashes before taking the basename
    normalized_input = str(filename).strip().replace("\\", "/")
    raw_name = Path(normalized_input).name
    if not raw_name:
        return "document.pdf"

    stem = Path(raw_name).stem
    suffix = Path(raw_name).suffix.lower()

    # Replace whitespace with underscores and strip unsafe characters
    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"[^A-Za-z0-9._-]", "", stem)
    stem = re.sub(r"_+", "_", stem).strip("._-")

    if not stem:
        stem = "document"

    # Keep a clean length limit to avoid OS path issues
    stem = stem[:120]
    safe_suffix = suffix if re.fullmatch(r"\.[a-z0-9]{1,10}", suffix) else ".pdf"
    return f"{stem}{safe_suffix}"


def clean_text(text: str) -> str:
    """Normalize raw text extracted from PDFs while keeping paragraph breaks.

    Handles null bytes, non-breaking spaces, CRLF line endings, hyphenated
    line wraps (e.g., 'algo-\\nrithm' -> 'algorithm'), and excessive whitespace.
    """
    if not text or not isinstance(text, str):
        return ""

    # Remove null characters and normalize special spaces / line endings
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\xa0", " ").replace("\u200b", "")

    # Rejoin words hyphenated across line breaks (lowercase letters only to avoid
    # mangling intentional hyphenated codes or list items)
    cleaned = re.sub(r"([a-z])-\n([a-z])", r"\1\2", cleaned)

    # Collapse repeated horizontal whitespace on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Collapse 3 or more consecutive newlines down to a single paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
