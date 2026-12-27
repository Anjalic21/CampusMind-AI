"""Single-turn grounded RAG pipeline for CampusMind AI.

Integrates the local EmbeddingGenerator, NumPyVectorStore, and local OllamaClient
to answer university PDF questions strictly from retrieved passages with exact
inline citations like [Handbook.pdf, Page 2].
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from src.config import DEFAULT_TOP_K, MIN_SIMILARITY_SCORE
from src.embeddings import EmbeddingError, EmbeddingGenerator, get_embedding_generator
from src.llm_client import OllamaClient, OllamaError
from src.utils import get_logger
from src.vector_store import NumPyVectorStore, SearchResult, VectorStoreError

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# User-facing messages & grounded system prompt
# ---------------------------------------------------------------------------
NOT_FOUND_MESSAGE = "The answer could not be found in the uploaded documents."
EMPTY_QUESTION_MESSAGE = "Please enter a non-empty question."
EMPTY_INDEX_MESSAGE = (
    "No documents are indexed yet. Please upload and process at least one PDF "
    "before asking a question."
)

SYSTEM_PROMPT = (
    "You are CampusMind AI, a strictly grounded university PDF question-answering assistant.\n"
    "Follow these rules strictly:\n"
    "1. Answer ONLY using facts explicitly stated in the provided Context passages.\n"
    "2. Do NOT use outside knowledge, assumptions, or speculation.\n"
    "3. Include an inline citation after every factual statement using the exact label "
    "given in the Context, formatted like [Handbook.pdf, Page 2].\n"
    "4. Never invent filenames, page numbers, quotations, or citations.\n"
    "5. If the Context does not contain enough information to answer the question, "
    f'respond ONLY with: "{NOT_FOUND_MESSAGE}"'
)

_CITATION_PATTERN = re.compile(r"\[[^\[\],\n]+,\s*Page\s+\d+\]")

_ABSTENTION_PHRASES = (
    "could not be found in the uploaded documents",
    "not found in the uploaded documents",
    "not mentioned in the provided context",
    "not contained in the provided context",
    "context does not contain",
    "does not provide enough information",
    "cannot answer this question based on the provided",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class SourceCitation:
    """Citation metadata derived strictly from a retrieved PDF chunk."""

    source_file: str
    page_number: int  # 1-based page number
    document_id: str
    chunk_id: str
    score: float
    excerpt: str
    citation_label: str

    def to_dict(self) -> dict[str, Any]:
        """Convert citation metadata to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class RAGResult:
    """Structured output returned by RAGPipeline.answer_question()."""

    question: str
    answer: str
    sources: list[SourceCitation] = field(default_factory=list)
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    total_time: float = 0.0
    retrieved_chunks: list[SearchResult] = field(default_factory=list)
    found_answer: bool = False
    status: str = "answered"  # answered|not_found|empty_question|empty_store|retrieval_error|llm_error
    error: Optional[str] = None
    model: Optional[str] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert RAG result to a JSON-serializable dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [src.to_dict() for src in self.sources],
            "retrieval_time": self.retrieval_time,
            "generation_time": self.generation_time,
            "total_time": self.total_time,
            "retrieved_chunks": [chunk.to_dict() for chunk in self.retrieved_chunks],
            "found_answer": self.found_answer,
            "status": self.status,
            "error": self.error,
            "model": self.model,
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
        }


# ---------------------------------------------------------------------------
# Prompt & citation helpers
# ---------------------------------------------------------------------------
def format_citation(source_file: str, page_number: int) -> str:
    """Format an exact inline source citation string."""
    return f"[{source_file}, Page {page_number}]"


def _make_excerpt(text: str, max_chars: int = 240) -> str:
    """Create a concise verbatim excerpt from a retrieved chunk."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max_chars - 3].rstrip() + "..."


def _build_sources(chunks: list[SearchResult]) -> list[SourceCitation]:
    """Build SourceCitation objects directly from retrieved SearchResult entries."""
    sources: list[SourceCitation] = []
    for chunk in chunks:
        sources.append(
            SourceCitation(
                source_file=chunk.source_file,
                page_number=chunk.page_number,
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                score=float(chunk.score),
                excerpt=_make_excerpt(chunk.text),
                citation_label=format_citation(chunk.source_file, chunk.page_number),
            )
        )
    return sources


def build_context_block(chunks: list[SearchResult]) -> str:
    """Format retrieved chunks with explicit citation headers for the LLM prompt."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        label = format_citation(chunk.source_file, chunk.page_number)
        blocks.append(
            f"Passage {idx} — Source: {label} (Similarity: {chunk.score:.3f})\n"
            f"{chunk.text.strip()}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, context_block: str) -> str:
    """Assemble the single-turn grounded user prompt containing only retrieved context."""
    return (
        "Context:\n"
        f"{context_block}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Instructions: Answer using ONLY the Context above. Cite exact source labels "
        "like [Filename.pdf, Page 2]. If the Context does not contain the answer, say: "
        f'"{NOT_FOUND_MESSAGE}"'
    )


def _is_abstention(answer: str) -> bool:
    """Detect whether the LLM explicitly abstained due to missing document context."""
    normalized = " ".join(answer.lower().split())
    return any(phrase in normalized for phrase in _ABSTENTION_PHRASES)


def _find_ungrounded_citations(answer: str, retrieved_chunks: list[SearchResult]) -> list[str]:
    """Identify any [Filename, Page N] citations not present in retrieved_chunks."""
    allowed = {
        format_citation(chunk.source_file, chunk.page_number).lower()
        for chunk in retrieved_chunks
    }
    found = _CITATION_PATTERN.findall(answer)
    invalid: list[str] = []
    for label in found:
        if label.lower() not in allowed and label not in invalid:
            invalid.append(label)
    return invalid


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------
class RAGPipeline:
    """Single-turn grounded Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        vector_store: Optional[NumPyVectorStore] = None,
        llm_client: Optional[OllamaClient] = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not (-1.0 <= min_score <= 1.0):
            raise ValueError("min_score must be between -1.0 and 1.0.")

        self.embedding_generator = (
            embedding_generator if embedding_generator is not None else get_embedding_generator()
        )
        self.vector_store = vector_store if vector_store is not None else NumPyVectorStore()
        self.llm_client = llm_client if llm_client is not None else OllamaClient()
        self.top_k = top_k
        self.min_score = min_score

    def answer_question(
        self,
        question: Optional[str],
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RAGResult:
        """Answer a natural-language question using only indexed university PDF chunks.

        Single-turn by design: previous chat history is never injected into the prompt.
        Handles empty questions, empty stores, retrieval errors, and Ollama errors
        gracefully without raising unhandled exceptions.
        """
        overall_start = time.perf_counter()

        # 1. Validate question
        if not isinstance(question, str) or not question.strip():
            return RAGResult(
                question="" if question is None else str(question),
                answer=EMPTY_QUESTION_MESSAGE,
                sources=[],
                retrieval_time=0.0,
                generation_time=0.0,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=[],
                found_answer=False,
                status="empty_question",
            )

        clean_question = question.strip()
        eff_top_k = self.top_k if top_k is None else top_k
        eff_min_score = self.min_score if min_score is None else min_score

        if eff_top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not (-1.0 <= eff_min_score <= 1.0):
            raise ValueError("min_score must be between -1.0 and 1.0.")

        # 2. Guard against empty vector store (avoid unnecessary embedding / LLM calls)
        if self.vector_store.is_empty:
            logger.info("RAG query skipped: vector store is empty.")
            return RAGResult(
                question=clean_question,
                answer=EMPTY_INDEX_MESSAGE,
                sources=[],
                retrieval_time=0.0,
                generation_time=0.0,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=[],
                found_answer=False,
                status="empty_store",
            )

        # 3. Local embedding + NumPy cosine similarity retrieval
        retrieval_start = time.perf_counter()
        try:
            query_embedding = self.embedding_generator.embed_query(clean_question)
            retrieved_chunks = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=eff_top_k,
                min_score=eff_min_score,
            )
        except (EmbeddingError, VectorStoreError, ValueError, TypeError) as exc:
            retrieval_time = time.perf_counter() - retrieval_start
            logger.error("Retrieval failed for question '%s': %s", clean_question[:80], exc)
            return RAGResult(
                question=clean_question,
                answer=f"Could not retrieve document context: {exc}",
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=0.0,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=[],
                found_answer=False,
                status="retrieval_error",
                error=str(exc),
            )
        except Exception as exc:
            retrieval_time = time.perf_counter() - retrieval_start
            logger.exception("Unexpected retrieval failure: %s", exc)
            return RAGResult(
                question=clean_question,
                answer=f"An unexpected error occurred during retrieval: {exc}",
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=0.0,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=[],
                found_answer=False,
                status="retrieval_error",
                error=str(exc),
            )

        retrieval_time = time.perf_counter() - retrieval_start

        # 4. Abstain cleanly when no chunks clear the similarity threshold
        if not retrieved_chunks:
            logger.info(
                "No relevant chunks found (min_score=%.2f) for question '%s'. Abstaining.",
                eff_min_score,
                clean_question[:80],
            )
            return RAGResult(
                question=clean_question,
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=0.0,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=[],
                found_answer=False,
                status="not_found",
            )

        # 5. Build grounded prompt and invoke local Ollama
        context_block = build_context_block(retrieved_chunks)
        user_prompt = build_user_prompt(clean_question, context_block)

        gen_start = time.perf_counter()
        try:
            llm_response = self.llm_client.chat(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
            )
        except (OllamaError, ValueError, TypeError) as exc:
            generation_time = time.perf_counter() - gen_start
            logger.error("LLM generation failed for question '%s': %s", clean_question[:80], exc)
            return RAGResult(
                question=clean_question,
                answer=f"Could not generate an answer from local Ollama: {exc}",
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=retrieved_chunks,
                found_answer=False,
                status="llm_error",
                error=str(exc),
            )
        except Exception as exc:
            generation_time = time.perf_counter() - gen_start
            logger.exception("Unexpected LLM generation failure: %s", exc)
            return RAGResult(
                question=clean_question,
                answer=f"An unexpected error occurred while generating the answer: {exc}",
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=retrieved_chunks,
                found_answer=False,
                status="llm_error",
                error=str(exc),
            )

        # Use OllamaClient's measured duration (fallback to wrapper timer if absent)
        generation_time = float(
            llm_response.generation_time
            if llm_response.generation_time >= 0.0
            else (time.perf_counter() - gen_start)
        )
        answer_text = llm_response.content.strip()

        # 6. Handle explicit model abstention vs. grounded answer
        if _is_abstention(answer_text):
            logger.info("LLM abstained on question '%s'.", clean_question[:80])
            return RAGResult(
                question=clean_question,
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                total_time=time.perf_counter() - overall_start,
                retrieved_chunks=retrieved_chunks,
                found_answer=False,
                status="not_found",
                model=llm_response.model,
                prompt_eval_count=llm_response.prompt_eval_count,
                eval_count=llm_response.eval_count,
            )

        invalid_citations = _find_ungrounded_citations(answer_text, retrieved_chunks)
        if invalid_citations:
            logger.warning(
                "Answer contained citation label(s) not matching retrieved chunks: %s",
                invalid_citations,
            )

        sources = _build_sources(retrieved_chunks)
        total_time = time.perf_counter() - overall_start

        logger.info(
            "RAG answer generated (status=answered, chunks=%d, retrieval=%.3fs, gen=%.3fs, total=%.3fs).",
            len(retrieved_chunks),
            retrieval_time,
            generation_time,
            total_time,
        )

        return RAGResult(
            question=clean_question,
            answer=answer_text,
            sources=sources,
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            total_time=total_time,
            retrieved_chunks=retrieved_chunks,
            found_answer=True,
            status="answered",
            model=llm_response.model,
            prompt_eval_count=llm_response.prompt_eval_count,
            eval_count=llm_response.eval_count,
        )
