"""Offline unit tests for Phase 4 (evaluation metrics and psutil monitoring).

Uses mocked psutil objects and temporary CSV files only — no side effects on
data/logs/ and no network/LLM calls.

Run from the project root with the virtual environment activated:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from typing import Optional

from src import config as app_config

app_config.configure_runtime_threading()

import pandas as pd  # noqa: E402

from src.metrics import (  # noqa: E402
    CSV_COLUMNS,
    EvaluationRecord,
    MetricsError,
    MetricsTracker,
    classify_outcome,
    record_from_rag_result,
)


# ---------------------------------------------------------------------------
# Lightweight fakes
# ---------------------------------------------------------------------------
class _FakeProcess:
    def __init__(self, rss_bytes: int) -> None:
        self._rss_bytes = rss_bytes

    def memory_info(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(rss=self._rss_bytes)


class _FakePsutil:
    def __init__(
        self,
        rss_mb: float = 512.0,
        vm_percent: float = 48.5,
        vm_used_gb: float = 7.76,
        vm_total_gb: float = 16.0,
        cpu_percent: float = 22.4,
        fail_cpu: bool = False,
    ) -> None:
        self._rss_bytes = int(rss_mb * 1024 * 1024)
        self._vm_percent = vm_percent
        self._vm_used = int(vm_used_gb * (1024 ** 3))
        self._vm_total = int(vm_total_gb * (1024 ** 3))
        self._cpu_percent = cpu_percent
        self._fail_cpu = fail_cpu
        self.cpu_intervals: list[Optional[float]] = []

    def Process(self) -> _FakeProcess:
        return _FakeProcess(self._rss_bytes)

    def virtual_memory(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            percent=self._vm_percent,
            used=self._vm_used,
            total=self._vm_total,
        )

    def cpu_percent(self, interval: Optional[float] = None) -> float:
        self.cpu_intervals.append(interval)
        if self._fail_cpu:
            raise OSError("simulated psutil cpu error")
        return self._cpu_percent


def _make_fake_rag_result(
    question: str = "What is the attendance rule?",
    answer: str = "Minimum attendance is 75% [Handbook.pdf, Page 2].",
    status: str = "answered",
    retrieval_time: float = 0.05,
    generation_time: float = 1.15,
    total_time: float = 1.20,
    error: Optional[str] = None,
) -> types.SimpleNamespace:
    sources = (
        [
            types.SimpleNamespace(
                citation_label="[Handbook.pdf, Page 2]",
                source_file="Handbook.pdf",
                page_number=2,
            )
        ]
        if status == "answered"
        else []
    )
    chunks = (
        [types.SimpleNamespace(score=0.8765)]
        if status in ("answered", "not_found")
        else []
    )
    return types.SimpleNamespace(
        question=question,
        answer=answer,
        status=status,
        sources=sources,
        retrieved_chunks=chunks,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        total_time=total_time,
        model="qwen2.5:1.5b",
        prompt_eval_count=100,
        eval_count=20,
        error=error,
    )


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
class TestMetricsHelpers(unittest.TestCase):
    """Verify outcome classification and EvaluationRecord validation."""

    def test_classify_outcome_mappings(self) -> None:
        self.assertEqual(classify_outcome("answered"), "answered")
        self.assertEqual(classify_outcome("not_found"), "not_found")
        self.assertEqual(classify_outcome("empty_question"), "error")
        self.assertEqual(classify_outcome("empty_store"), "error")
        self.assertEqual(classify_outcome("retrieval_error"), "error")
        self.assertEqual(classify_outcome("llm_error"), "error")
        self.assertEqual(classify_outcome("unknown_status"), "error")

    def test_evaluation_record_validation_and_no_invented_labels(self) -> None:
        rec = EvaluationRecord(
            timestamp="2026-12-27T12:00:00+00:00",
            question="Q?",
            answer="A",
            outcome="answered",
            status="answered",
        )
        self.assertIsNone(rec.is_correct)
        self.assertIsNone(rec.hallucinated)
        self.assertEqual(list(rec.to_dict().keys()), CSV_COLUMNS)

        with self.assertRaises(ValueError):
            EvaluationRecord(
                timestamp="2026-12-27T12:00:00+00:00",
                question="Q?",
                answer="A",
                outcome="invalid_outcome",
                status="answered",
            )

        with self.assertRaises(TypeError):
            EvaluationRecord(
                timestamp="2026-12-27T12:00:00+00:00",
                question="Q?",
                answer="A",
                outcome="answered",
                status="answered",
                is_correct="yes",  # type: ignore[arg-type]
            )

        with self.assertRaises(TypeError):
            EvaluationRecord(
                timestamp="2026-12-27T12:00:00+00:00",
                question="Q?",
                answer="A",
                outcome="answered",
                status="answered",
                hallucinated=1,  # type: ignore[arg-type]
            )


class TestMetricsTracker(unittest.TestCase):
    """Verify psutil snapshots, CSV logging/loading/export, and summary math."""

    def test_capture_resources_with_mocked_psutil(self) -> None:
        fake_ps = _FakePsutil(rss_mb=400.0, vm_percent=52.5, vm_used_gb=8.4, vm_total_gb=16.0, cpu_percent=18.25)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tracker = MetricsTracker(log_path=Path(tmp_dir) / "logs.csv", psutil_module=fake_ps)
            snap = tracker.capture_resources()

            self.assertAlmostEqual(snap.process_ram_mb or 0.0, 400.0, places=2)
            self.assertAlmostEqual(snap.system_ram_percent or 0.0, 52.5, places=2)
            self.assertAlmostEqual(snap.system_ram_used_gb or 0.0, 8.4, places=2)
            self.assertAlmostEqual(snap.system_ram_total_gb or 0.0, 16.0, places=2)
            self.assertAlmostEqual(snap.cpu_percent or 0.0, 18.25, places=2)
            self.assertEqual(fake_ps.cpu_intervals, [None])

    def test_capture_resources_handles_psutil_failure(self) -> None:
        fake_ps = _FakePsutil(fail_cpu=True)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tracker = MetricsTracker(log_path=Path(tmp_dir) / "logs.csv", psutil_module=fake_ps)
            snap = tracker.capture_resources()
            self.assertIsNotNone(snap.process_ram_mb)
            self.assertIsNone(snap.cpu_percent)

    def test_empty_dataset_load_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tracker = MetricsTracker(log_path=Path(tmp_dir) / "missing.csv", psutil_module=_FakePsutil())
            df = tracker.load_records()
            self.assertTrue(df.empty)
            self.assertEqual(list(df.columns), CSV_COLUMNS)

            summary = tracker.compute_summary()
            self.assertEqual(summary["total_questions"], 0)
            self.assertEqual(summary["answered_count"], 0)
            self.assertEqual(summary["not_found_count"], 0)
            self.assertEqual(summary["error_count"], 0)
            self.assertIsNone(summary["accuracy"])
            self.assertIsNone(summary["hallucination_rate"])
            self.assertIsNone(summary["avg_response_time_s"])
            self.assertIsNone(summary["avg_process_ram_mb"])
            self.assertIsNone(summary["avg_cpu_percent"])

    def test_log_load_export_and_preserve_unlabeled_values(self) -> None:
        fake_ps = _FakePsutil(rss_mb=300.0, vm_percent=40.0, cpu_percent=10.0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "eval.csv"
            export_path = Path(tmp_dir) / "exported" / "eval_export.csv"
            tracker = MetricsTracker(log_path=log_path, psutil_module=fake_ps)

            # Log unlabeled RAG result — accuracy & hallucination MUST stay None
            r1 = _make_fake_rag_result(status="answered", total_time=1.0)
            rec1 = tracker.log_rag_result(r1)
            self.assertIsNone(rec1.is_correct)
            self.assertIsNone(rec1.hallucinated)
            self.assertEqual(rec1.sources, "[Handbook.pdf, Page 2]")
            self.assertAlmostEqual(rec1.top_similarity_score or 0.0, 0.8765, places=4)

            loaded = tracker.load_records()
            self.assertEqual(len(loaded), 1)
            self.assertIsNone(loaded.loc[0, "is_correct"])
            self.assertIsNone(loaded.loc[0, "hallucinated"])

            summary = tracker.compute_summary(loaded)
            self.assertEqual(summary["total_questions"], 1)
            self.assertEqual(summary["accuracy_labeled_count"], 0)
            self.assertIsNone(summary["accuracy"])
            self.assertEqual(summary["hallucination_labeled_count"], 0)
            self.assertIsNone(summary["hallucination_rate"])

            # Export and reload exported file
            saved_export = tracker.export_records(export_path)
            self.assertTrue(saved_export.exists())
            self.assertEqual(list(export_path.parent.glob("*.tmp")), [])
            reloaded_export = tracker.load_records(export_path)
            self.assertEqual(len(reloaded_export), 1)
            self.assertEqual(reloaded_export.loc[0, "question"], "What is the attendance rule?")

    def test_summary_metrics_with_mixed_outcomes_and_partial_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "eval.csv"
            tracker = MetricsTracker(log_path=log_path, psutil_module=_FakePsutil())

            # Row 1: answered, correct=True, hallucinated=False
            r1 = record_from_rag_result(
                _make_fake_rag_result(status="answered", retrieval_time=0.1, generation_time=0.9, total_time=1.0),
                resource_snapshot=MetricsTracker(psutil_module=_FakePsutil(rss_mb=300.0, vm_percent=40.0, cpu_percent=10.0)).capture_resources(),
                is_correct=True,
                hallucinated=False,
            )
            # Row 2: answered, correct=False, hallucinated=True
            r2 = record_from_rag_result(
                _make_fake_rag_result(status="answered", retrieval_time=0.2, generation_time=1.8, total_time=2.0),
                resource_snapshot=MetricsTracker(psutil_module=_FakePsutil(rss_mb=500.0, vm_percent=60.0, cpu_percent=30.0)).capture_resources(),
                is_correct=False,
                hallucinated=True,
            )
            # Row 3: not_found, correct=True, hallucinated=False
            r3 = record_from_rag_result(
                _make_fake_rag_result(status="not_found", answer="Not found.", retrieval_time=0.3, generation_time=0.0, total_time=0.3),
                resource_snapshot=MetricsTracker(psutil_module=_FakePsutil(rss_mb=400.0, vm_percent=50.0, cpu_percent=20.0)).capture_resources(),
                is_correct=True,
                hallucinated=False,
            )
            # Row 4: error, UNLABELED (must NOT enter accuracy or hallucination denominators!)
            r4 = record_from_rag_result(
                _make_fake_rag_result(status="llm_error", answer="Err", retrieval_time=0.0, generation_time=0.0, total_time=0.7, error="Ollama down"),
                resource_snapshot=MetricsTracker(psutil_module=_FakePsutil(rss_mb=400.0, vm_percent=50.0, cpu_percent=20.0)).capture_resources(),
                is_correct=None,
                hallucinated=None,
            )

            for rec in (r1, r2, r3, r4):
                tracker.log_record(rec)

            summary = tracker.compute_summary()
            self.assertEqual(summary["total_questions"], 4)
            self.assertEqual(summary["answered_count"], 2)
            self.assertEqual(summary["not_found_count"], 1)
            self.assertEqual(summary["error_count"], 1)

            # Averages over all 4 rows
            self.assertAlmostEqual(summary["avg_response_time_s"], 1.0, places=4)
            self.assertAlmostEqual(summary["avg_process_ram_mb"], 400.0, places=2)
            self.assertAlmostEqual(summary["avg_system_ram_percent"], 50.0, places=2)
            self.assertAlmostEqual(summary["avg_cpu_percent"], 20.0, places=2)

            # Accuracy over 3 labeled rows: 2 / 3
            self.assertEqual(summary["accuracy_labeled_count"], 3)
            self.assertEqual(summary["correct_count"], 2)
            self.assertAlmostEqual(summary["accuracy"], round(2 / 3, 4), places=4)
            self.assertAlmostEqual(summary["accuracy_percent"], 66.67, places=2)

            # Hallucination rate over 3 labeled rows: 1 / 3
            self.assertEqual(summary["hallucination_labeled_count"], 3)
            self.assertEqual(summary["hallucination_count"], 1)
            self.assertAlmostEqual(summary["hallucination_rate"], round(1 / 3, 4), places=4)
            self.assertAlmostEqual(summary["hallucination_percent"], 33.33, places=2)

    def test_handles_missing_columns_and_corrupt_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            partial_csv = Path(tmp_dir) / "partial.csv"
            pd.DataFrame(
                [
                    {"question": "Q1", "outcome": "answered", "response_time_s": 1.5},
                    {"question": "Q2", "outcome": "not_found", "response_time_s": None},
                ]
            ).to_csv(partial_csv, index=False)

            tracker = MetricsTracker(log_path=partial_csv, psutil_module=_FakePsutil())
            df = tracker.load_records()
            self.assertEqual(len(df), 2)
            self.assertEqual(list(df.columns), CSV_COLUMNS)

            summary = tracker.compute_summary(df)
            self.assertEqual(summary["total_questions"], 2)
            self.assertAlmostEqual(summary["avg_response_time_s"], 1.5, places=4)
            self.assertIsNone(summary["accuracy"])
            self.assertIsNone(summary["hallucination_rate"])
            self.assertIsNone(summary["avg_process_ram_mb"])

            # Clear removes file cleanly
            tracker.clear_logs()
            self.assertFalse(partial_csv.exists())

            # Unreadable/binary CSV raises MetricsError
            bad_csv = Path(tmp_dir) / "bad.csv"
            bad_csv.write_bytes(b"\xff\xfe\x00\x00invalid")
            with self.assertRaises(MetricsError):
                tracker.load_records(bad_csv)


if __name__ == "__main__":
    unittest.main()
