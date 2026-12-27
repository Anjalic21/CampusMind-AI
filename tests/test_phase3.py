"""Unit tests for Phase 3 (local Ollama client and grounded RAG pipeline).

All tests use mocks/fakes and run 100% offline with NO running Ollama server
and NO network calls.

Run from the project root with the virtual environment activated:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

import requests

# Configure safe BLAS/OpenMP threading before importing numpy or embedding helpers
from src import config as app_config

app_config.configure_runtime_threading()

import numpy as np  # noqa: E402

from src.embeddings import EmbeddingError, EmbeddingGenerator, l2_normalize  # noqa: E402
from src.llm_client import (  # noqa: E402
    LLMResponse,
    OllamaClient,
    OllamaConnectionError,
    OllamaModelError,
    OllamaResponseError,
)
from src.pdf_processor import TextChunk  # noqa: E402
from src.rag_pipeline import (  # noqa: E402
    EMPTY_INDEX_MESSAGE,
    EMPTY_QUESTION_MESSAGE,
    NOT_FOUND_MESSAGE,
    RAGPipeline,
    RAGResult,
    _find_ungrounded_citations,
    format_citation,
)
from src.vector_store import NumPyVectorStore  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes / test doubles (zero network, zero model downloads)
# ---------------------------------------------------------------------------
class _FakeHTTPResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        text: str = "",
        json_error: Optional[Exception] = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self._json_error = json_error

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


class _FakeSession:
    """Records HTTP calls and returns scripted responses or exceptions."""

    def __init__(
        self,
        post_response: Optional[_FakeHTTPResponse] = None,
        get_response: Optional[_FakeHTTPResponse] = None,
        post_exception: Optional[Exception] = None,
        get_exception: Optional[Exception] = None,
    ) -> None:
        self.post_response = post_response
        self.get_response = get_response
        self.post_exception = post_exception
        self.get_exception = get_exception
        self.post_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []

    def post(self, url: str, json: Any = None, timeout: int = 120) -> _FakeHTTPResponse:
        self.post_calls.append({"url": url, "json": json, "timeout": timeout})
        if self.post_exception is not None:
            raise self.post_exception
        assert self.post_response is not None
        return self.post_response

    def get(self, url: str, timeout: int = 5) -> _FakeHTTPResponse:
        self.get_calls.append({"url": url, "timeout": timeout})
        if self.get_exception is not None:
            raise self.get_exception
        assert self.get_response is not None
        return self.get_response


class _FakeEmbeddingModel:
    """Deterministic keyword projection matching SentenceTransformer.encode()."""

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
                    1.0 if "hostel" in lower else 0.0,
                ]
            )
        arr = np.asarray(rows, dtype=np.float32)
        return l2_normalize(arr) if normalize_embeddings else arr


class _FakeLLMClient:
    """Minimal stand-in matching OllamaClient.chat()."""

    def __init__(
        self,
        reply: str = "Answer [Handbook.pdf, Page 2]",
        error: Optional[Exception] = None,
        model: str = "qwen2.5:1.5b",
    ) -> None:
        self.reply = reply
        self.error = error
        self.model = model
        self.calls: list[dict[str, Optional[str]]] = []

    def chat(
        self,
        user_message: str,
        system_message: Optional[str] = None,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
    ) -> LLMResponse:
        self.calls.append({"user_message": user_message, "system_message": system_message})
        if self.error is not None:
            raise self.error
        return LLMResponse(
            content=self.reply,
            model=self.model,
            generation_time=0.05,
            prompt_eval_count=120,
            eval_count=24,
            done_reason="stop",
        )


# ---------------------------------------------------------------------------
# OllamaClient tests
# ---------------------------------------------------------------------------
class TestOllamaClient(unittest.TestCase):
    """Verify local-only OllamaClient requests, responses, and error handling."""

    def test_config_uses_exact_qwen_model_tag(self) -> None:
        self.assertEqual(app_config.OLLAMA_MODEL, "qwen2.5:1.5b")
        self.assertEqual(app_config.OLLAMA_BASE_URL, "http://127.0.0.1:11434")
        self.assertFalse(app_config.OLLAMA_STREAM)

    def test_rejects_non_local_urls_and_streaming(self) -> None:
        with self.assertRaises(ValueError):
            OllamaClient(base_url="https://api.openai.com/v1")
        with self.assertRaises(ValueError):
            OllamaClient(base_url="http://example.com:11434")
        with self.assertRaises(ValueError):
            OllamaClient(stream=True)
        with self.assertRaises(ValueError):
            OllamaClient(timeout=0)

    def test_successful_chat_response(self) -> None:
        fake_response = _FakeHTTPResponse(
            status_code=200,
            json_data={
                "model": "qwen2.5:1.5b",
                "message": {
                    "role": "assistant",
                    "content": "  Minimum attendance is 75%. [Handbook.pdf, Page 2]  ",
                },
                "prompt_eval_count": 90,
                "eval_count": 15,
                "done_reason": "stop",
            },
        )
        session = _FakeSession(post_response=fake_response)
        client = OllamaClient(session=session)

        result = client.chat(
            user_message="What is the attendance rule?",
            system_message="Answer strictly from context.",
        )

        self.assertEqual(result.content, "Minimum attendance is 75%. [Handbook.pdf, Page 2]")
        self.assertEqual(result.model, "qwen2.5:1.5b")
        self.assertEqual(result.prompt_eval_count, 90)
        self.assertEqual(result.eval_count, 15)
        self.assertEqual(result.done_reason, "stop")
        self.assertGreaterEqual(result.generation_time, 0.0)

        self.assertEqual(len(session.post_calls), 1)
        call = session.post_calls[0]
        self.assertEqual(call["url"], "http://127.0.0.1:11434/api/chat")
        self.assertEqual(call["json"]["model"], "qwen2.5:1.5b")
        self.assertFalse(call["json"]["stream"])
        self.assertEqual(call["json"]["messages"][0]["role"], "system")
        self.assertEqual(call["json"]["messages"][1]["role"], "user")

    def test_connection_failure_and_timeout(self) -> None:
        conn_session = _FakeSession(
            post_exception=requests.exceptions.ConnectionError("connection refused"),
            get_exception=requests.exceptions.ConnectionError("connection refused"),
        )
        conn_client = OllamaClient(session=conn_session)
        with self.assertRaises(OllamaConnectionError):
            conn_client.chat("Hello")

        health = conn_client.health_check()
        self.assertFalse(health["reachable"])
        self.assertFalse(health["model_available"])

        timeout_session = _FakeSession(
            post_exception=requests.exceptions.Timeout("timed out"),
        )
        timeout_client = OllamaClient(timeout=5, session=timeout_session)
        with self.assertRaises(OllamaConnectionError):
            timeout_client.chat("Hello")

    def test_http_and_invalid_responses(self) -> None:
        # 404 model missing
        client_404 = OllamaClient(
            session=_FakeSession(
                post_response=_FakeHTTPResponse(
                    status_code=404,
                    json_data={"error": "model 'qwen2.5:1.5b' not found"},
                )
            )
        )
        with self.assertRaises(OllamaModelError):
            client_404.chat("Hello")

        # 500 server failure
        client_500 = OllamaClient(
            session=_FakeSession(
                post_response=_FakeHTTPResponse(status_code=500, text="internal failure")
            )
        )
        with self.assertRaises(OllamaResponseError):
            client_500.chat("Hello")

        # Invalid JSON
        client_bad_json = OllamaClient(
            session=_FakeSession(
                post_response=_FakeHTTPResponse(
                    status_code=200,
                    json_error=json.JSONDecodeError("Expecting value", "{", 0),
                )
            )
        )
        with self.assertRaises(OllamaResponseError):
            client_bad_json.chat("Hello")

        # 200 payload with explicit error field
        client_err_field = OllamaClient(
            session=_FakeSession(
                post_response=_FakeHTTPResponse(
                    status_code=200,
                    json_data={"error": "out of memory"},
                )
            )
        )
        with self.assertRaises(OllamaModelError):
            client_err_field.chat("Hello")

        # Missing message or empty content
        for payload in ({}, {"message": {}}, {"message": {"content": "   "}}):
            client_missing = OllamaClient(
                session=_FakeSession(
                    post_response=_FakeHTTPResponse(status_code=200, json_data=payload)
                )
            )
            with self.assertRaises(OllamaResponseError):
                client_missing.chat("Hello")

    def test_health_check_detects_installed_model(self) -> None:
        session = _FakeSession(
            get_response=_FakeHTTPResponse(
                status_code=200,
                json_data={"models": [{"name": "qwen2.5:1.5b"}]},
            )
        )
        health = OllamaClient(session=session).health_check()
        self.assertTrue(health["reachable"])
        self.assertTrue(health["model_available"])
        self.assertEqual(health["available_models"], ["qwen2.5:1.5b"])
        self.assertIsNone(health["error"])


# ---------------------------------------------------------------------------
# RAGPipeline tests
# ---------------------------------------------------------------------------
class TestRAGPipeline(unittest.TestCase):
    """Verify grounded retrieval, citations, abstention, and error handling."""

    def _build_populated_store(self, tmp_dir: str) -> tuple[NumPyVectorStore, EmbeddingGenerator]:
        base = Path(tmp_dir)
        gen = EmbeddingGenerator(embedding_dim=4, model=_FakeEmbeddingModel(dim=4))
        store = NumPyVectorStore(
            dimension=4,
            index_path=base / "embeddings.npy",
            metadata_path=base / "chunks_metadata.json",
            manifest_path=base / "manifest.json",
        )
        chunks = [
            TextChunk(
                chunk_id="doc1_p2_c0",
                text="Students must maintain at least 75% attendance in all lectures.",
                source_file="Handbook.pdf",
                page_number=2,
                chunk_index=0,
                file_hash="hash_handbook_001",
                char_count=63,
            ),
            TextChunk(
                chunk_id="doc2_p4_c0",
                text="The central library opens at 8 AM and closes at 10 PM daily.",
                source_file="Campus_Guide.pdf",
                page_number=4,
                chunk_index=0,
                file_hash="hash_guide_002",
                char_count=60,
            ),
        ]
        vecs = gen.embed_texts([c.text for c in chunks])
        store.add_chunks(chunks, vecs)
        return store, gen

    def test_successful_retrieval_answer_and_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store, gen = self._build_populated_store(tmp_dir)
            llm = _FakeLLMClient(
                reply="The library closes at 10 PM daily [Campus_Guide.pdf, Page 4]."
            )
            pipeline = RAGPipeline(
                embedding_generator=gen,
                vector_store=store,
                llm_client=llm,
                top_k=2,
                min_score=0.5,
            )

            result = pipeline.answer_question("What time does the library close?")

            self.assertIsInstance(result, RAGResult)
            self.assertEqual(result.status, "answered")
            self.assertTrue(result.found_answer)
            self.assertIsNone(result.error)
            self.assertEqual(
                result.answer,
                "The library closes at 10 PM daily [Campus_Guide.pdf, Page 4].",
            )
            self.assertEqual(len(result.retrieved_chunks), 1)
            self.assertEqual(len(result.sources), 1)

            source = result.sources[0]
            self.assertEqual(source.source_file, "Campus_Guide.pdf")
            self.assertEqual(source.page_number, 4)
            self.assertEqual(source.citation_label, "[Campus_Guide.pdf, Page 4]")
            self.assertIn("library opens at 8 AM", source.excerpt)
            self.assertAlmostEqual(source.score, 1.0, places=5)

            self.assertGreaterEqual(result.retrieval_time, 0.0)
            self.assertAlmostEqual(result.generation_time, 0.05, places=4)
            self.assertGreaterEqual(result.total_time, 0.0)
            self.assertEqual(result.model, "qwen2.5:1.5b")

            # Verify prompt included exact citation label & grounded system rules
            self.assertEqual(len(llm.calls), 1)
            sent_user = llm.calls[0]["user_message"] or ""
            sent_sys = llm.calls[0]["system_message"] or ""
            self.assertIn("[Campus_Guide.pdf, Page 4]", sent_user)
            self.assertIn("ONLY", sent_sys)
            self.assertIn(NOT_FOUND_MESSAGE, sent_sys)

            # Verify JSON-friendly dict schema
            as_dict = result.to_dict()
            for key in (
                "answer",
                "sources",
                "retrieval_time",
                "generation_time",
                "total_time",
                "retrieved_chunks",
            ):
                self.assertIn(key, as_dict)

    def test_unanswerable_question_no_matching_chunks_skips_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store, gen = self._build_populated_store(tmp_dir)
            llm = _FakeLLMClient()
            pipeline = RAGPipeline(
                embedding_generator=gen,
                vector_store=store,
                llm_client=llm,
                min_score=0.5,
            )

            # "hostel" is orthogonal to both indexed passages (score 0.0 < 0.5)
            result = pipeline.answer_question("What is the hostel curfew?")

            self.assertEqual(result.status, "not_found")
            self.assertFalse(result.found_answer)
            self.assertEqual(result.answer, NOT_FOUND_MESSAGE)
            self.assertEqual(result.sources, [])
            self.assertEqual(result.retrieved_chunks, [])
            self.assertEqual(result.generation_time, 0.0)
            self.assertEqual(len(llm.calls), 0)

    def test_unanswerable_question_when_llm_abstains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store, gen = self._build_populated_store(tmp_dir)
            llm = _FakeLLMClient(reply=NOT_FOUND_MESSAGE)
            pipeline = RAGPipeline(
                embedding_generator=gen,
                vector_store=store,
                llm_client=llm,
                min_score=0.5,
            )

            result = pipeline.answer_question("Who is the head of the library?")

            self.assertEqual(result.status, "not_found")
            self.assertFalse(result.found_answer)
            self.assertEqual(result.answer, NOT_FOUND_MESSAGE)
            # Do not attach misleading citations when the model abstains
            self.assertEqual(result.sources, [])
            self.assertEqual(len(result.retrieved_chunks), 1)
            self.assertEqual(len(llm.calls), 1)

    def test_empty_question_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store, gen = self._build_populated_store(tmp_dir)
            llm = _FakeLLMClient()
            pipeline = RAGPipeline(embedding_generator=gen, vector_store=store, llm_client=llm)

            for bad_q in ("", "   \n\t  ", None):
                result = pipeline.answer_question(bad_q)
                self.assertEqual(result.status, "empty_question")
                self.assertFalse(result.found_answer)
                self.assertEqual(result.answer, EMPTY_QUESTION_MESSAGE)
                self.assertEqual(result.sources, [])
                self.assertEqual(result.retrieved_chunks, [])

            self.assertEqual(len(llm.calls), 0)

    def test_empty_vector_store_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            empty_store = NumPyVectorStore(
                dimension=4,
                index_path=base / "embeddings.npy",
                metadata_path=base / "chunks_metadata.json",
                manifest_path=base / "manifest.json",
            )
            gen = EmbeddingGenerator(embedding_dim=4, model=_FakeEmbeddingModel(dim=4))
            llm = _FakeLLMClient()
            pipeline = RAGPipeline(embedding_generator=gen, vector_store=empty_store, llm_client=llm)

            result = pipeline.answer_question("What is the attendance policy?")

            self.assertEqual(result.status, "empty_store")
            self.assertFalse(result.found_answer)
            self.assertEqual(result.answer, EMPTY_INDEX_MESSAGE)
            self.assertEqual(result.sources, [])
            self.assertEqual(result.retrieved_chunks, [])
            self.assertEqual(len(llm.calls), 0)

    def test_retrieval_and_ollama_errors_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store, gen = self._build_populated_store(tmp_dir)

            # Ollama failure
            failing_llm = _FakeLLMClient(error=OllamaConnectionError("server down"))
            rag_llm_fail = RAGPipeline(
                embedding_generator=gen,
                vector_store=store,
                llm_client=failing_llm,
                min_score=0.5,
            )
            res_llm = rag_llm_fail.answer_question("What is the attendance rule?")
            self.assertEqual(res_llm.status, "llm_error")
            self.assertFalse(res_llm.found_answer)
            self.assertIn("server down", res_llm.error or "")
            self.assertEqual(res_llm.sources, [])
            self.assertEqual(len(res_llm.retrieved_chunks), 1)

            # Retrieval failure
            class _BrokenEmbedder:
                def embed_query(self, query: str) -> np.ndarray:
                    raise EmbeddingError("model not cached")

            rag_ret_fail = RAGPipeline(
                embedding_generator=_BrokenEmbedder(),  # type: ignore[arg-type]
                vector_store=store,
                llm_client=_FakeLLMClient(),
            )
            res_ret = rag_ret_fail.answer_question("What is the attendance rule?")
            self.assertEqual(res_ret.status, "retrieval_error")
            self.assertFalse(res_ret.found_answer)
            self.assertIn("model not cached", res_ret.error or "")
            self.assertEqual(res_ret.sources, [])

    def test_ungrounded_citation_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store, gen = self._build_populated_store(tmp_dir)
            hits = store.search(gen.embed_query("attendance"), top_k=1, min_score=0.5)
            self.assertEqual(format_citation("Handbook.pdf", 2), "[Handbook.pdf, Page 2]")
            self.assertEqual(
                _find_ungrounded_citations("Rule is 75% [Handbook.pdf, Page 2].", hits),
                [],
            )
            self.assertEqual(
                _find_ungrounded_citations(
                    "Rule [Handbook.pdf, Page 2] and [Fake.pdf, Page 99].",
                    hits,
                ),
                ["[Fake.pdf, Page 99]"],
            )


if __name__ == "__main__":
    unittest.main()
