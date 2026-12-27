"""Evaluation metrics logging and local resource monitoring for CampusMind AI.

Uses psutil to measure real process/system RAM and CPU usage and pandas to
persist, load, export, and summarize evaluation records as CSV.

Integrity rule: accuracy (`is_correct`) and hallucination (`hallucinated`)
labels default strictly to None and are NEVER fabricated when absent.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from src.config import QUERY_LOG_PATH, configure_runtime_threading

# Apply safe single-threaded BLAS/OpenMP defaults before pandas imports numpy
configure_runtime_threading()

import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from src.utils import get_logger  # noqa: E402

logger = get_logger(__name__)

VALID_OUTCOMES: tuple[str, ...] = ("answered", "not_found", "error")

CSV_COLUMNS: list[str] = [
    "timestamp",
    "question",
    "answer",
    "outcome",
    "status",
    "retrieval_time_s",
    "generation_time_s",
    "response_time_s",
    "process_ram_mb",
    "system_ram_percent",
    "cpu_percent",
    "num_retrieved_chunks",
    "num_sources",
    "top_similarity_score",
    "sources",
    "model",
    "prompt_eval_count",
    "eval_count",
    "is_correct",
    "hallucinated",
    "ground_truth",
    "notes",
    "error",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class MetricsError(Exception):
    """Base exception for evaluation logging, loading, or export failures."""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class ResourceSnapshot:
    """Real-time local resource usage snapshot captured via psutil."""

    timestamp: str
    process_ram_mb: Optional[float]
    system_ram_percent: Optional[float]
    system_ram_used_gb: Optional[float]
    system_ram_total_gb: Optional[float]
    cpu_percent: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        """Convert snapshot fields to a plain dictionary."""
        return asdict(self)


@dataclass
class EvaluationRecord:
    """Single logged question evaluation record with optional human/auto labels."""

    timestamp: str
    question: str
    answer: str
    outcome: str  # "answered" | "not_found" | "error"
    status: str
    retrieval_time_s: Optional[float] = None
    generation_time_s: Optional[float] = None
    response_time_s: Optional[float] = None
    process_ram_mb: Optional[float] = None
    system_ram_percent: Optional[float] = None
    cpu_percent: Optional[float] = None
    num_retrieved_chunks: int = 0
    num_sources: int = 0
    top_similarity_score: Optional[float] = None
    sources: str = ""
    model: Optional[str] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    is_correct: Optional[bool] = None
    hallucinated: Optional[bool] = None
    ground_truth: Optional[str] = None
    notes: Optional[str] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"Invalid outcome '{self.outcome}'. Expected one of {VALID_OUTCOMES}."
            )
        if self.is_correct is not None and not isinstance(self.is_correct, bool):
            raise TypeError("is_correct must be a bool or None.")
        if self.hallucinated is not None and not isinstance(self.hallucinated, bool):
            raise TypeError("hallucinated must be a bool or None.")

    def to_dict(self) -> dict[str, Any]:
        """Return record values ordered to match CSV_COLUMNS."""
        raw = asdict(self)
        return {col: raw.get(col) for col in CSV_COLUMNS}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def classify_outcome(status: Optional[str]) -> str:
    """Map a RAGResult status string to one of ('answered', 'not_found', 'error')."""
    if status == "answered":
        return "answered"
    if status == "not_found":
        return "not_found"
    return "error"


def _parse_optional_bool(value: Any) -> Optional[bool]:
    """Safely parse optional boolean labels loaded from CSV without inventing values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        return None

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("", "none", "nan", "null", "na"):
            return None
        if normalized in ("true", "1", "yes"):
            return True
        if normalized in ("false", "0", "no"):
            return False

    return None


def _safe_mean(series: pd.Series, decimals: int = 4) -> Optional[float]:
    """Return rounded mean of valid finite numeric values, or None if none exist."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric[numeric.notna()]
    if valid.empty:
        return None
    mean_val = float(valid.mean())
    if pd.isna(mean_val):
        return None
    return round(mean_val, decimals)


def _format_sources_column(sources: Any) -> str:
    """Format SourceCitation objects or dicts into a concise semicolon-separated string."""
    if not sources:
        return ""
    labels: list[str] = []
    for src in sources:
        label = getattr(src, "citation_label", None)
        if not label and isinstance(src, dict):
            label = src.get("citation_label")
        if not label:
            source_file = getattr(src, "source_file", None) or (
                src.get("source_file") if isinstance(src, dict) else None
            )
            page_number = getattr(src, "page_number", None) or (
                src.get("page_number") if isinstance(src, dict) else None
            )
            if source_file and page_number is not None:
                label = f"[{source_file}, Page {page_number}]"
        if label:
            labels.append(str(label))
    return "; ".join(labels)


def _extract_top_score(retrieved_chunks: Any) -> Optional[float]:
    """Extract highest similarity score from retrieved chunks without inventing a value."""
    if not retrieved_chunks:
        return None
    scores: list[float] = []
    for chunk in retrieved_chunks:
        score = getattr(chunk, "score", None)
        if score is None and isinstance(chunk, dict):
            score = chunk.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            scores.append(float(score))
    return round(max(scores), 4) if scores else None


def record_from_rag_result(
    rag_result: Any,
    resource_snapshot: Optional[ResourceSnapshot] = None,
    is_correct: Optional[bool] = None,
    hallucinated: Optional[bool] = None,
    ground_truth: Optional[str] = None,
    notes: Optional[str] = None,
) -> EvaluationRecord:
    """Build an EvaluationRecord from a Phase 3 RAGResult without inventing labels."""
    status = str(getattr(rag_result, "status", "error"))
    outcome = classify_outcome(status)
    retrieved_chunks = getattr(rag_result, "retrieved_chunks", []) or []
    sources = getattr(rag_result, "sources", []) or []

    retrieval_time = getattr(rag_result, "retrieval_time", None)
    generation_time = getattr(rag_result, "generation_time", None)
    total_time = getattr(rag_result, "total_time", None)

    return EvaluationRecord(
        timestamp=resource_snapshot.timestamp if resource_snapshot else _utc_now_iso(),
        question=str(getattr(rag_result, "question", "")),
        answer=str(getattr(rag_result, "answer", "")),
        outcome=outcome,
        status=status,
        retrieval_time_s=round(float(retrieval_time), 4) if retrieval_time is not None else None,
        generation_time_s=round(float(generation_time), 4) if generation_time is not None else None,
        response_time_s=round(float(total_time), 4) if total_time is not None else None,
        process_ram_mb=resource_snapshot.process_ram_mb if resource_snapshot else None,
        system_ram_percent=resource_snapshot.system_ram_percent if resource_snapshot else None,
        cpu_percent=resource_snapshot.cpu_percent if resource_snapshot else None,
        num_retrieved_chunks=len(retrieved_chunks),
        num_sources=len(sources),
        top_similarity_score=_extract_top_score(retrieved_chunks),
        sources=_format_sources_column(sources),
        model=getattr(rag_result, "model", None),
        prompt_eval_count=getattr(rag_result, "prompt_eval_count", None),
        eval_count=getattr(rag_result, "eval_count", None),
        is_correct=is_correct,
        hallucinated=hallucinated,
        ground_truth=ground_truth,
        notes=notes,
        error=getattr(rag_result, "error", None),
    )


def _empty_summary() -> dict[str, Any]:
    """Return a clean zero/None summary when no evaluation records exist."""
    return {
        "total_questions": 0,
        "answered_count": 0,
        "not_found_count": 0,
        "error_count": 0,
        "avg_response_time_s": None,
        "avg_retrieval_time_s": None,
        "avg_generation_time_s": None,
        "avg_process_ram_mb": None,
        "avg_system_ram_percent": None,
        "avg_cpu_percent": None,
        "accuracy_labeled_count": 0,
        "correct_count": 0,
        "accuracy": None,
        "accuracy_percent": None,
        "hallucination_labeled_count": 0,
        "hallucination_count": 0,
        "hallucination_rate": None,
        "hallucination_percent": None,
    }


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    """Write a DataFrame to CSV atomically using a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise MetricsError(f"Failed to write CSV file '{path}': {exc}") from exc


# ---------------------------------------------------------------------------
# MetricsTracker
# ---------------------------------------------------------------------------
class MetricsTracker:
    """Tracks local resource usage and manages CSV evaluation logs & summaries."""

    def __init__(
        self,
        log_path: Union[Path, str] = QUERY_LOG_PATH,
        psutil_module: Optional[Any] = None,
    ) -> None:
        self.log_path = Path(log_path)
        self._psutil = psutil_module if psutil_module is not None else psutil

    def capture_resources(self, cpu_interval: Optional[float] = None) -> ResourceSnapshot:
        """Capture a real RAM and CPU snapshot using psutil.

        Uses non-blocking cpu_percent(interval=None) by default so logging does
        not add artificial latency to queries.
        """
        timestamp = _utc_now_iso()
        process_ram_mb: Optional[float] = None
        system_ram_percent: Optional[float] = None
        system_ram_used_gb: Optional[float] = None
        system_ram_total_gb: Optional[float] = None
        cpu_percent: Optional[float] = None

        try:
            proc = self._psutil.Process()
            rss_bytes = proc.memory_info().rss
            process_ram_mb = round(float(rss_bytes) / (1024.0 * 1024.0), 2)
        except Exception as exc:
            logger.warning("Could not read process RAM via psutil: %s", exc)

        try:
            vm = self._psutil.virtual_memory()
            system_ram_percent = round(float(vm.percent), 2)
            system_ram_used_gb = round(float(vm.used) / (1024.0 ** 3), 2)
            system_ram_total_gb = round(float(vm.total) / (1024.0 ** 3), 2)
        except Exception as exc:
            logger.warning("Could not read system virtual memory via psutil: %s", exc)

        try:
            cpu_val = self._psutil.cpu_percent(interval=cpu_interval)
            cpu_percent = round(float(cpu_val), 2)
        except Exception as exc:
            logger.warning("Could not read CPU percentage via psutil: %s", exc)

        return ResourceSnapshot(
            timestamp=timestamp,
            process_ram_mb=process_ram_mb,
            system_ram_percent=system_ram_percent,
            system_ram_used_gb=system_ram_used_gb,
            system_ram_total_gb=system_ram_total_gb,
            cpu_percent=cpu_percent,
        )

    def log_record(self, record: EvaluationRecord) -> Path:
        """Append a single EvaluationRecord to the configured CSV file."""
        if not isinstance(record, EvaluationRecord):
            raise TypeError("record must be an EvaluationRecord instance.")

        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = (not self.log_path.exists()) or (self.log_path.stat().st_size == 0)
            row_df = pd.DataFrame([record.to_dict()], columns=CSV_COLUMNS)
            row_df.to_csv(
                self.log_path,
                mode="a",
                header=write_header,
                index=False,
                encoding="utf-8",
            )
        except OSError as exc:
            logger.error("Failed to append evaluation record to '%s': %s", self.log_path, exc)
            raise MetricsError(f"Could not write evaluation log '{self.log_path}': {exc}") from exc

        logger.info(
            "Logged evaluation record (outcome=%s, response_time=%s, path='%s').",
            record.outcome,
            record.response_time_s,
            self.log_path.name,
        )
        return self.log_path

    def log_rag_result(
        self,
        rag_result: Any,
        resource_snapshot: Optional[ResourceSnapshot] = None,
        is_correct: Optional[bool] = None,
        hallucinated: Optional[bool] = None,
        ground_truth: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> EvaluationRecord:
        """Capture resources (if omitted), build an EvaluationRecord, and append to CSV."""
        snapshot = resource_snapshot if resource_snapshot is not None else self.capture_resources()
        record = record_from_rag_result(
            rag_result=rag_result,
            resource_snapshot=snapshot,
            is_correct=is_correct,
            hallucinated=hallucinated,
            ground_truth=ground_truth,
            notes=notes,
        )
        self.log_record(record)
        return record

    def load_records(self, path: Optional[Union[Path, str]] = None) -> pd.DataFrame:
        """Load evaluation records from CSV into a normalized DataFrame.

        Returns an empty DataFrame with CSV_COLUMNS if the file does not exist
        or is empty. Never invents missing labels.
        """
        target = Path(path) if path is not None else self.log_path
        if not target.exists() or target.stat().st_size == 0:
            return pd.DataFrame(columns=CSV_COLUMNS)

        try:
            df = pd.read_csv(target, encoding="utf-8")
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=CSV_COLUMNS)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            logger.error("Failed to load evaluation CSV '%s': %s", target, exc)
            raise MetricsError(f"Could not read evaluation CSV '{target}': {exc}") from exc

        # Ensure all expected columns are present without inventing values
        for col in CSV_COLUMNS:
            if col not in df.columns:
                df[col] = None

        df = df[CSV_COLUMNS].copy()

        # Normalize optional boolean label columns safely (missing stays None)
        for bool_col in ("is_correct", "hallucinated"):
            df[bool_col] = df[bool_col].apply(_parse_optional_bool)

        return df

    def export_records(
        self,
        export_path: Union[Path, str],
        records: Optional[pd.DataFrame] = None,
    ) -> Path:
        """Export evaluation records to a CSV file atomically."""
        target = Path(export_path)
        df = self.load_records() if records is None else records.copy()

        for col in CSV_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df = df[CSV_COLUMNS]

        _atomic_write_csv(target, df)
        logger.info("Exported %d evaluation record(s) to '%s'.", len(df), target)
        return target.resolve()

    def compute_summary(self, records: Optional[pd.DataFrame] = None) -> dict[str, Any]:
        """Compute honest summary metrics from logged or supplied records.

        Returns None (never fabricated zeros or NaN) for accuracy or hallucination
        rate when no ground-truth labels exist, and None for averages when no valid
        measurements are available.
        """
        df = self.load_records() if records is None else records.copy()
        if df.empty:
            return _empty_summary()

        for col in CSV_COLUMNS:
            if col not in df.columns:
                df[col] = None

        total_questions = int(len(df))
        outcomes = df["outcome"].astype(str).str.strip().str.lower()
        answered_count = int((outcomes == "answered").sum())
        not_found_count = int((outcomes == "not_found").sum())
        error_count = int((outcomes == "error").sum())

        # Accuracy (only over explicitly labeled rows)
        correct_labels = [
            label
            for label in (_parse_optional_bool(v) for v in df["is_correct"].tolist())
            if label is not None
        ]
        accuracy_labeled_count = len(correct_labels)
        correct_count = sum(1 for label in correct_labels if label)
        accuracy = (
            round(correct_count / accuracy_labeled_count, 4)
            if accuracy_labeled_count > 0
            else None
        )
        accuracy_percent = round(accuracy * 100.0, 2) if accuracy is not None else None

        # Hallucination frequency (only over explicitly labeled rows)
        halluc_labels = [
            label
            for label in (_parse_optional_bool(v) for v in df["hallucinated"].tolist())
            if label is not None
        ]
        hallucination_labeled_count = len(halluc_labels)
        hallucination_count = sum(1 for label in halluc_labels if label)
        hallucination_rate = (
            round(hallucination_count / hallucination_labeled_count, 4)
            if hallucination_labeled_count > 0
            else None
        )
        hallucination_percent = (
            round(hallucination_rate * 100.0, 2) if hallucination_rate is not None else None
        )

        return {
            "total_questions": total_questions,
            "answered_count": answered_count,
            "not_found_count": not_found_count,
            "error_count": error_count,
            "avg_response_time_s": _safe_mean(df["response_time_s"]),
            "avg_retrieval_time_s": _safe_mean(df["retrieval_time_s"]),
            "avg_generation_time_s": _safe_mean(df["generation_time_s"]),
            "avg_process_ram_mb": _safe_mean(df["process_ram_mb"], decimals=2),
            "avg_system_ram_percent": _safe_mean(df["system_ram_percent"], decimals=2),
            "avg_cpu_percent": _safe_mean(df["cpu_percent"], decimals=2),
            "accuracy_labeled_count": accuracy_labeled_count,
            "correct_count": correct_count,
            "accuracy": accuracy,
            "accuracy_percent": accuracy_percent,
            "hallucination_labeled_count": hallucination_labeled_count,
            "hallucination_count": hallucination_count,
            "hallucination_rate": hallucination_rate,
            "hallucination_percent": hallucination_percent,
        }

    def clear_logs(self) -> None:
        """Delete the configured CSV log file if it exists."""
        if self.log_path.exists():
            self.log_path.unlink(missing_ok=True)
            logger.info("Cleared evaluation log file '%s'.", self.log_path)
