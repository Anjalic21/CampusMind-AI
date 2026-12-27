"""CampusMind AI — Offline University PDF Question-Answering Assistant.

Main Streamlit entry point integrating Phases 1–4:
  - Phase 1: PDF validation, extraction, and page-preserving chunking
  - Phase 2: Local Sentence Transformers embeddings & NumPy cosine vector store
  - Phase 3: Local Ollama (qwen2.5:1.5b) single-turn grounded RAG pipeline
  - Phase 4: psutil resource monitoring & Pandas CSV evaluation analytics

Run locally from the project root:
    streamlit run app.py
"""

from __future__ import annotations

# Apply safe single-threaded BLAS/OpenMP defaults BEFORE importing streamlit,
# pandas, numpy, torch, or sentence-transformers (macOS Apple Silicon stability).
from src.config import (
    DEFAULT_TOP_K,
    MIN_SIMILARITY_SCORE,
    OLLAMA_MODEL,
    RAW_PDFS_DIR,
    configure_runtime_threading,
    ensure_directories,
)

configure_runtime_threading()

from pathlib import Path  # noqa: E402
from typing import Any, Callable, Optional  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.embeddings import (  # noqa: E402
    EmbeddingError,
    EmbeddingGenerator,
    get_embedding_generator,
)
from src.llm_client import OllamaClient  # noqa: E402
from src.metrics import (  # noqa: E402
    MetricsError,
    MetricsTracker,
    ResourceSnapshot,
)
from src.pdf_processor import (  # noqa: E402
    PDFProcessingError,
    process_pdf,
)
from src.rag_pipeline import (  # noqa: E402
    NOT_FOUND_MESSAGE,
    RAGPipeline,
)
from src.utils import (  # noqa: E402
    compute_bytes_hash,
    get_logger,
    sanitize_filename,
)
from src.vector_store import (  # noqa: E402
    NumPyVectorStore,
    VectorStoreError,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pure helper functions (UI-independent and directly unit-testable)
# ---------------------------------------------------------------------------
def format_metric_value(
    value: Optional[float],
    suffix: str = "",
    decimals: int = 2,
    missing: str = "N/A",
) -> str:
    """Format a numeric metric honestly without substituting zeros for missing values."""
    if value is None:
        return missing
    return f"{value:.{decimals}f}{suffix}"


def format_duration(seconds: Optional[float]) -> str:
    """Format elapsed duration cleanly in ms or seconds."""
    if seconds is None:
        return "N/A"
    if seconds < 1.0:
        return f"{seconds * 1000.0:.0f} ms"
    return f"{seconds:.2f} s"


def list_raw_pdf_files(raw_pdfs_dir: Path = RAW_PDFS_DIR) -> list[Path]:
    """Return sorted list of PDF files stored locally in raw_pdfs_dir."""
    if not raw_pdfs_dir.exists():
        return []
    return sorted(
        path
        for path in raw_pdfs_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def save_uploaded_pdf(
    original_filename: str,
    raw_bytes: bytes,
    dest_dir: Path = RAW_PDFS_DIR,
) -> tuple[Path, str, bool]:
    """Save uploaded PDF bytes locally with a sanitized filename.

    Prevents overwriting a different PDF that shares the same sanitized name by
    appending a short SHA-256 suffix when needed.

    Returns:
        (saved_path, sha256_hash, created_new_file)
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(original_filename)
    file_hash = compute_bytes_hash(raw_bytes)
    target_path = dest_dir / safe_name

    if target_path.exists():
        existing_hash = compute_bytes_hash(target_path.read_bytes())
        if existing_hash == file_hash:
            return target_path, file_hash, False
        target_path = dest_dir / f"{Path(safe_name).stem}_{file_hash[:8]}.pdf"

    target_path.write_bytes(raw_bytes)
    return target_path, file_hash, True


def ingest_uploaded_pdfs(
    uploaded_items: list[tuple[str, bytes]],
    vector_store: NumPyVectorStore,
    embedding_generator: EmbeddingGenerator,
    raw_pdfs_dir: Path = RAW_PDFS_DIR,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> list[dict[str, Any]]:
    """Validate, extract, embed, index, and persist one or more uploaded PDFs.

    Each entry in uploaded_items is (original_filename, raw_bytes).
    """
    results: list[dict[str, Any]] = []
    if not uploaded_items:
        return results

    total = len(uploaded_items)
    any_added = False

    for idx, (original_name, raw_bytes) in enumerate(uploaded_items, start=1):
        display_name = sanitize_filename(original_name)
        if progress_callback is not None:
            progress_callback((idx - 1) / total, f"Processing {display_name} ({idx}/{total})...")

        if not raw_bytes:
            results.append(
                {
                    "file": display_name,
                    "status": "error",
                    "pages": 0,
                    "chunks": 0,
                    "warnings": [],
                    "message": "Uploaded file is empty (0 bytes).",
                }
            )
            continue

        if Path(str(original_name).strip()).suffix.lower() != ".pdf":
            results.append(
                {
                    "file": display_name,
                    "status": "error",
                    "pages": 0,
                    "chunks": 0,
                    "warnings": [],
                    "message": "Only PDF files (.pdf) are supported.",
                }
            )
            continue

        file_hash = compute_bytes_hash(raw_bytes)
        if vector_store.is_document_indexed(file_hash):
            results.append(
                {
                    "file": display_name,
                    "status": "duplicate",
                    "pages": 0,
                    "chunks": 0,
                    "warnings": [],
                    "message": "Duplicate document detected (SHA-256 already indexed). Skipped.",
                }
            )
            continue

        saved_path: Optional[Path] = None
        created_new = False
        try:
            saved_path, file_hash, created_new = save_uploaded_pdf(
                original_filename=original_name,
                raw_bytes=raw_bytes,
                dest_dir=raw_pdfs_dir,
            )
            processed = process_pdf(file_path=saved_path, source_name=original_name)
        except PDFProcessingError as exc:
            if created_new and saved_path is not None and saved_path.exists():
                saved_path.unlink(missing_ok=True)
            results.append(
                {
                    "file": display_name,
                    "status": "error",
                    "pages": 0,
                    "chunks": 0,
                    "warnings": [],
                    "message": str(exc),
                }
            )
            continue
        except Exception as exc:
            if created_new and saved_path is not None and saved_path.exists():
                saved_path.unlink(missing_ok=True)
            logger.exception("Unexpected PDF ingestion failure for '%s': %s", display_name, exc)
            results.append(
                {
                    "file": display_name,
                    "status": "error",
                    "pages": 0,
                    "chunks": 0,
                    "warnings": [],
                    "message": f"Unexpected error: {exc}",
                }
            )
            continue

        if processed.is_scanned_or_empty or not processed.chunks:
            results.append(
                {
                    "file": processed.source_file,
                    "status": "warning",
                    "pages": processed.total_pages,
                    "chunks": 0,
                    "warnings": processed.warnings,
                    "message": (
                        processed.warnings[0]
                        if processed.warnings
                        else "No extractable text found in this PDF."
                    ),
                }
            )
            continue

        try:
            embeddings = embedding_generator.embed_texts(
                [chunk.text for chunk in processed.chunks]
            )
            added = vector_store.add_processed_pdf(
                processed_pdf=processed,
                embeddings=embeddings,
                skip_duplicates=True,
            )
        except (EmbeddingError, VectorStoreError, ValueError, TypeError) as exc:
            logger.error("Indexing failed for '%s': %s", processed.source_file, exc)
            results.append(
                {
                    "file": processed.source_file,
                    "status": "error",
                    "pages": processed.total_pages,
                    "chunks": 0,
                    "warnings": processed.warnings,
                    "message": str(exc),
                }
            )
            continue

        if added > 0:
            any_added = True
            results.append(
                {
                    "file": processed.source_file,
                    "status": "indexed",
                    "pages": processed.total_pages,
                    "chunks": added,
                    "warnings": processed.warnings,
                    "message": f"Indexed {added} chunk(s) across {processed.pages_with_text}/{processed.total_pages} page(s).",
                }
            )
        else:
            results.append(
                {
                    "file": processed.source_file,
                    "status": "duplicate",
                    "pages": processed.total_pages,
                    "chunks": 0,
                    "warnings": processed.warnings,
                    "message": "Duplicate document skipped.",
                }
            )

    if any_added:
        try:
            vector_store.save()
        except VectorStoreError as exc:
            logger.error("Failed to save vector store after ingestion: %s", exc)
            results.append(
                {
                    "file": "vector_store",
                    "status": "error",
                    "pages": 0,
                    "chunks": 0,
                    "warnings": [],
                    "message": f"Indexed in memory but failed to save to disk: {exc}",
                }
            )

    if progress_callback is not None:
        progress_callback(1.0, "Processing complete.")

    return results


def rebuild_index_from_disk(
    vector_store: NumPyVectorStore,
    embedding_generator: EmbeddingGenerator,
    raw_pdfs_dir: Path = RAW_PDFS_DIR,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> list[dict[str, Any]]:
    """Clear the vector store and re-index all saved PDFs in raw_pdfs_dir."""
    pdf_paths = list_raw_pdf_files(raw_pdfs_dir)
    vector_store.clear(delete_files=True)
    if not pdf_paths:
        return []

    items = [(path.name, path.read_bytes()) for path in pdf_paths]
    return ingest_uploaded_pdfs(
        uploaded_items=items,
        vector_store=vector_store,
        embedding_generator=embedding_generator,
        raw_pdfs_dir=raw_pdfs_dir,
        progress_callback=progress_callback,
    )


def clear_all_data(
    vector_store: NumPyVectorStore,
    raw_pdfs_dir: Path = RAW_PDFS_DIR,
    delete_saved_pdfs: bool = True,
) -> int:
    """Clear the persisted vector store and optionally delete stored PDF files."""
    vector_store.clear(delete_files=True)
    removed_pdfs = 0
    if delete_saved_pdfs:
        for pdf_path in list_raw_pdf_files(raw_pdfs_dir):
            pdf_path.unlink(missing_ok=True)
            removed_pdfs += 1
    return removed_pdfs


def build_analytics_export_bytes(df: pd.DataFrame) -> bytes:
    """Serialize an evaluation DataFrame cleanly to UTF-8 CSV bytes."""
    return df.to_csv(index=False, encoding="utf-8").encode("utf-8")


# ---------------------------------------------------------------------------
# Cached local resources (avoid reloading models across Streamlit reruns)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_embedding_generator() -> EmbeddingGenerator:
    return get_embedding_generator()


@st.cache_resource(show_spinner=False)
def get_cached_ollama_client() -> OllamaClient:
    return OllamaClient()


@st.cache_resource(show_spinner=False)
def get_cached_metrics_tracker() -> MetricsTracker:
    return MetricsTracker()


@st.cache_resource(show_spinner=False)
def get_cached_vector_store_bundle() -> dict[str, Any]:
    """Load persisted NumPyVectorStore once and surface any corruption cleanly."""
    store = NumPyVectorStore()
    load_error: Optional[str] = None
    try:
        store.load()
    except VectorStoreError as exc:
        logger.error("Failed to load persisted vector store: %s", exc)
        load_error = str(exc)
    return {"store": store, "load_error": load_error}


# ---------------------------------------------------------------------------
# Styling (local system fonts only — zero external CDNs)
# ---------------------------------------------------------------------------
_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    h1, h2, h3 {
        color: #F8FAFC !important;
    }
    .cm-hero {
        background: linear-gradient(135deg, #16324F 0%, #1F4E79 100%);
        color: #FFFFFF;
        padding: 1.6rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid #2D4F73;
    }
    .cm-hero h1 {
        color: #FFFFFF !important;
        font-size: 1.85rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .cm-hero p {
        color: #E2E8F0;
        font-size: 0.98rem;
        margin: 0 0 0.8rem 0;
        line-height: 1.5;
    }
    .cm-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.78rem;
        margin-right: 0.4rem;
        margin-top: 0.2rem;
    }
    .cm-card {
        background: #162032;
        color: #E2E8F0;
        border: 1px solid #2B3B52;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .cm-status-online {
        color: #86EFAC;
        background: rgba(34, 197, 94, 0.16);
        border: 1px solid rgba(74, 222, 128, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }
    .cm-status-offline {
        color: #FCA5A5;
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(248, 113, 113, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }
    .cm-status-warn {
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
    }
    .cm-section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #F1F5F9;
        margin: 1.1rem 0 0.65rem 0;
        letter-spacing: -0.01em;
    }
    .cm-sidebar-brand {
        font-size: 1.3rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.1rem;
    }
    .cm-sidebar-sub {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-bottom: 0.8rem;
    }
    .cm-meta-note {
        font-size: 0.82rem;
        color: #94A3B8;
    }
    [data-testid="stMetric"] {
        background-color: #162032;
        border: 1px solid #2B3B52;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] label {
        color: #CBD5E1 !important;
        font-weight: 500;
        opacity: 1 !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #F8FAFC !important;
        font-weight: 700;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] div {
        color: #94A3B8 !important;
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stCaptionContainer {
        color: #CBD5E1;
    }
</style>
"""


def _init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "ollama_health" not in st.session_state:
        st.session_state["ollama_health"] = None
    if "last_ingest_results" not in st.session_state:
        st.session_state["last_ingest_results"] = []


def _get_ollama_health(client: OllamaClient, force_refresh: bool = False) -> dict[str, Any]:
    if force_refresh or st.session_state["ollama_health"] is None:
        st.session_state["ollama_health"] = client.health_check()
    return st.session_state["ollama_health"]


def _render_sidebar(
    store: NumPyVectorStore,
    ollama_client: OllamaClient,
    metrics_tracker: MetricsTracker,
) -> tuple[str, int, float]:
    with st.sidebar:
        st.markdown('<div class="cm-sidebar-brand">CampusMind AI</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="cm-sidebar-sub">Offline University PDF Assistant</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigation",
            options=["Dashboard", "Document Library", "Ask CampusMind", "System Analytics"],
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Retrieval Settings**")
        top_k = st.slider(
            "Top-K Passages",
            min_value=1,
            max_value=8,
            value=DEFAULT_TOP_K,
            help="Maximum number of PDF passages retrieved per question.",
        )
        min_score = st.slider(
            "Minimum Similarity",
            min_value=0.0,
            max_value=0.8,
            value=MIN_SIMILARITY_SCORE,
            step=0.05,
            help="Passages below this cosine similarity score are filtered out.",
        )

        st.divider()
        st.markdown("**Local System Status**")

        if st.button("Refresh LLM Status", use_container_width=True):
            health = _get_ollama_health(ollama_client, force_refresh=True)
        else:
            health = _get_ollama_health(ollama_client, force_refresh=False)

        if health.get("reachable") and health.get("model_available"):
            st.markdown(
                f'<span class="cm-status-online">LLM Online · {OLLAMA_MODEL}</span>',
                unsafe_allow_html=True,
            )
        elif health.get("reachable"):
            st.markdown(
                '<span class="cm-status-warn">Ollama Up · Model Missing</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="cm-status-offline">Ollama Offline</span>',
                unsafe_allow_html=True,
            )

        snap: ResourceSnapshot = metrics_tracker.capture_resources()
        st.caption(
            f"Indexed: **{store.total_documents}** PDF(s) · **{store.total_vectors}** chunk(s)"
        )
        ram_text = format_metric_value(snap.system_ram_percent, suffix="%", decimals=1)
        rss_text = format_metric_value(snap.process_ram_mb, suffix=" MB", decimals=0)
        st.caption(f"System RAM: **{ram_text}** · App RSS: **{rss_text}**")
        st.caption("100% Local · Zero Cloud APIs")

    return page, top_k, min_score


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------
def _render_dashboard(
    store: NumPyVectorStore,
    ollama_health: dict[str, Any],
    metrics_tracker: MetricsTracker,
) -> None:
    st.markdown(
        f"""
        <div class="cm-hero">
            <h1>CampusMind AI</h1>
            <p>
                A fully offline, local Retrieval-Augmented Generation (RAG) assistant for
                university syllabi, handbooks, lecture notes, and exam policies — with exact
                source citations and zero cloud API calls.
            </p>
            <span class="cm-badge">PyMuPDF</span>
            <span class="cm-badge">all-MiniLM-L6-v2 (CPU)</span>
            <span class="cm-badge">NumPy Cosine Store</span>
            <span class="cm-badge">Ollama · {OLLAMA_MODEL}</span>
            <span class="cm-badge">127.0.0.1 Only</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    snapshot = metrics_tracker.capture_resources()
    try:
        records_df = metrics_tracker.load_records()
        summary = metrics_tracker.compute_summary(records_df)
    except MetricsError as exc:
        st.warning(f"Could not read evaluation logs: {exc}")
        records_df = pd.DataFrame()
        summary = metrics_tracker.compute_summary(records_df)

    if ollama_health.get("reachable") and ollama_health.get("model_available"):
        llm_status_label = "Online"
    elif ollama_health.get("reachable"):
        llm_status_label = "Model Missing"
    else:
        llm_status_label = "Offline"

    ram_delta = (
        f"App {snapshot.process_ram_mb:.0f} MB"
        if snapshot.process_ram_mb is not None
        else None
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Uploaded Documents", str(store.total_documents))
    col2.metric("Indexed Chunks", str(store.total_vectors))
    col3.metric("Local LLM Status", llm_status_label)
    col4.metric(
        "System RAM Usage",
        format_metric_value(snapshot.system_ram_percent, suffix="%", decimals=1),
        delta=ram_delta,
        delta_color="off",
    )

    st.markdown('<div class="cm-section-title">Recent Query Statistics</div>', unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total Questions", str(summary["total_questions"]))
    q2.metric("Answered", str(summary["answered_count"]))
    q3.metric("Not Found", str(summary["not_found_count"]))
    q4.metric("Avg Response Time", format_duration(summary["avg_response_time_s"]))

    if not ollama_health.get("reachable"):
        st.warning(
            f"Local Ollama server is not reachable. Start it in Terminal with `ollama serve` "
            f"and ensure `{OLLAMA_MODEL}` is available."
        )
    elif not ollama_health.get("model_available"):
        st.warning(
            f"Ollama is running, but model `{OLLAMA_MODEL}` was not found locally. "
            f"Pull it with `ollama pull {OLLAMA_MODEL}`."
        )

    if store.is_empty:
        st.info(
            "No documents are indexed yet. Open **Document Library** in the sidebar to upload "
            "your university PDFs and build the local knowledge base."
        )
    elif records_df.empty:
        st.info(
            "Your documents are indexed and ready. Open **Ask CampusMind** in the sidebar to "
            "ask your first question."
        )
    else:
        st.markdown('<div class="cm-section-title">Latest Queries</div>', unsafe_allow_html=True)
        display_cols = [
            "timestamp",
            "question",
            "outcome",
            "response_time_s",
            "num_sources",
            "top_similarity_score",
        ]
        recent = records_df[display_cols].tail(5).iloc[::-1].copy()
        recent.columns = [
            "Timestamp (UTC)",
            "Question",
            "Outcome",
            "Response (s)",
            "Sources",
            "Top Score",
        ]
        st.dataframe(recent, use_container_width=True, hide_index=True)


def _render_ingest_results(results: list[dict[str, Any]]) -> None:
    if not results:
        return
    st.markdown('<div class="cm-section-title">Last Processing Results</div>', unsafe_allow_html=True)
    for item in results:
        status = item["status"]
        msg = f"**{item['file']}** — {item['message']}"
        if status == "indexed":
            st.success(msg)
        elif status == "duplicate":
            st.info(msg)
        elif status == "warning":
            st.warning(msg)
        else:
            st.error(msg)
        for warning_text in item.get("warnings", []):
            if warning_text != item["message"]:
                st.caption(f"Warning: {warning_text}")


def _render_document_library(
    store: NumPyVectorStore,
    embedding_generator: EmbeddingGenerator,
) -> None:
    st.title("Document Library")
    st.write(
        "Upload one or more university PDFs to extract page-numbered text, generate local "
        "embeddings (`all-MiniLM-L6-v2`), and persist them to the NumPy vector store."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Duplicate files are automatically skipped using SHA-256 content hashing.",
    )

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        process_clicked = st.button(
            "Process & Index PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )
    with col_info:
        if uploaded_files:
            st.caption(f"{len(uploaded_files)} file(s) selected for processing.")
        else:
            st.caption("Select PDF files above to add them to your local index.")

    if process_clicked and uploaded_files:
        progress_bar = st.progress(0.0, text="Preparing PDF ingestion...")

        def _update_progress(fraction: float, text: str) -> None:
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=text)

        payloads = [(f.name, f.getvalue()) for f in uploaded_files]
        results = ingest_uploaded_pdfs(
            uploaded_items=payloads,
            vector_store=store,
            embedding_generator=embedding_generator,
            raw_pdfs_dir=RAW_PDFS_DIR,
            progress_callback=_update_progress,
        )
        st.session_state["last_ingest_results"] = results
        progress_bar.empty()
        st.rerun()

    _render_ingest_results(st.session_state["last_ingest_results"])

    st.divider()
    st.markdown('<div class="cm-section-title">Indexed Documents</div>', unsafe_allow_html=True)

    docs = store.indexed_documents
    if not docs:
        st.info("No PDFs are currently indexed.")
    else:
        rows = []
        for doc in docs:
            empty_pages = doc.get("empty_pages") or []
            rows.append(
                {
                    "Document": doc.get("source_file", "Unknown"),
                    "Pages": doc.get("total_pages"),
                    "Text Pages": doc.get("pages_with_text"),
                    "Chunks": doc.get("chunk_count", 0),
                    "Blank/Skipped Pages": ", ".join(str(p) for p in empty_pages) if empty_pages else "None",
                    "Indexed (UTC)": str(doc.get("indexed_at") or "")[:19].replace("T", " "),
                    "ID": str(doc.get("document_id") or "")[:12],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    saved_pdfs = list_raw_pdf_files(RAW_PDFS_DIR)
    st.caption(
        f"Saved PDF files in `data/raw_pdfs/`: **{len(saved_pdfs)}** · "
        f"Total indexed vectors: **{store.total_vectors}**"
    )

    st.divider()
    st.markdown('<div class="cm-section-title">Clear / Rebuild All</div>', unsafe_allow_html=True)
    st.caption(
        "Individual PDF deletion is intentionally disabled in this version. "
        "Use the controls below to rebuild from saved PDFs or clear the entire index."
    )

    confirm_clear = st.checkbox(
        "I confirm I want to clear or rebuild the entire vector index."
    )
    delete_pdfs_option = st.checkbox(
        "Also delete uploaded PDF files from data/raw_pdfs/ when clearing",
        value=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Rebuild Index from Saved PDFs",
            use_container_width=True,
            disabled=not (confirm_clear and saved_pdfs),
        ):
            progress_bar = st.progress(0.0, text="Rebuilding index...")

            def _rebuild_progress(fraction: float, text: str) -> None:
                progress_bar.progress(min(max(fraction, 0.0), 1.0), text=text)

            results = rebuild_index_from_disk(
                vector_store=store,
                embedding_generator=embedding_generator,
                raw_pdfs_dir=RAW_PDFS_DIR,
                progress_callback=_rebuild_progress,
            )
            st.session_state["last_ingest_results"] = results
            progress_bar.empty()
            st.success("Rebuild complete.")
            st.rerun()

    with c2:
        if st.button(
            "Clear All Data",
            use_container_width=True,
            disabled=not confirm_clear,
        ):
            removed = clear_all_data(
                vector_store=store,
                raw_pdfs_dir=RAW_PDFS_DIR,
                delete_saved_pdfs=delete_pdfs_option,
            )
            st.session_state["last_ingest_results"] = []
            st.session_state["chat_history"] = []
            st.success(f"Vector index cleared. Removed {removed} saved PDF file(s).")
            st.rerun()


def _render_sources_expander(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources & Citations ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            label = src.get("citation_label") or f"[{src.get('source_file')}, Page {src.get('page_number')}]"
            score = src.get("score")
            score_str = f"{float(score):.3f}" if isinstance(score, (int, float)) else "N/A"
            st.markdown(f"**{idx}. {label}** · Relevance: `{score_str}`")
            excerpt = src.get("excerpt", "")
            if excerpt:
                st.caption(excerpt)


def _render_qa_page(
    store: NumPyVectorStore,
    embedding_generator: EmbeddingGenerator,
    ollama_client: OllamaClient,
    metrics_tracker: MetricsTracker,
    ollama_health: dict[str, Any],
    top_k: int,
    min_score: float,
) -> None:
    header_col, btn_col = st.columns([4, 1])
    with header_col:
        st.title("Ask CampusMind")
        st.caption(
            "Single-turn grounded Q&A — each question is answered independently using only "
            "your indexed PDFs. Previous chat messages are displayed visually and never sent to the LLM."
        )
    with btn_col:
        st.write("")
        if st.button("Clear Chat View", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    if store.is_empty:
        st.info(
            "No documents are indexed yet. Upload and process at least one PDF in "
            "**Document Library** before asking questions."
        )
    elif not ollama_health.get("reachable"):
        st.error(
            "Local Ollama is not reachable at `http://127.0.0.1:11434`. "
            "Start it with `ollama serve` and click **Refresh LLM Status** in the sidebar."
        )
    elif not ollama_health.get("model_available"):
        st.warning(
            f"Ollama is running, but model `{OLLAMA_MODEL}` is not available locally. "
            f"Run `ollama pull {OLLAMA_MODEL}`."
        )

    # Render existing visual chat history
    for message in st.session_state["chat_history"]:
        role = message["role"]
        with st.chat_message(role):
            if role == "user":
                st.markdown(message["content"])
            else:
                status = message.get("status", "answered")
                if status == "not_found":
                    st.warning(message["content"])
                elif status in ("llm_error", "retrieval_error", "empty_store", "empty_question"):
                    st.error(message["content"])
                else:
                    st.markdown(message["content"])

                st.caption(
                    f"Retrieval: {format_duration(message.get('retrieval_time'))} · "
                    f"Generation: {format_duration(message.get('generation_time'))} · "
                    f"Total: {format_duration(message.get('total_time'))}"
                )
                _render_sources_expander(message.get("sources", []))

    question = st.chat_input(
        "Ask a question about your uploaded university PDFs...",
        disabled=store.is_empty,
    )

    if question is not None:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        pipeline = RAGPipeline(
            embedding_generator=embedding_generator,
            vector_store=store,
            llm_client=ollama_client,
            top_k=top_k,
            min_score=min_score,
        )

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating local answer..."):
                rag_result = pipeline.answer_question(
                    question=question,
                    top_k=top_k,
                    min_score=min_score,
                )

            # Log real metrics & resource snapshot safely (never blocks answering)
            try:
                metrics_tracker.log_rag_result(rag_result)
            except MetricsError as exc:
                logger.warning("Failed to log query metrics: %s", exc)
                st.caption(f"Note: Could not save query metrics to CSV ({exc}).")

            # Refresh cached Ollama status if an LLM error occurred
            if rag_result.status == "llm_error":
                st.session_state["ollama_health"] = None

            if rag_result.status == "not_found":
                st.warning(rag_result.answer or NOT_FOUND_MESSAGE)
            elif rag_result.status in ("llm_error", "retrieval_error", "empty_store", "empty_question"):
                st.error(rag_result.answer)
            else:
                st.markdown(rag_result.answer)

            st.caption(
                f"Retrieval: {format_duration(rag_result.retrieval_time)} · "
                f"Generation: {format_duration(rag_result.generation_time)} · "
                f"Total: {format_duration(rag_result.total_time)}"
            )
            sources_dicts = [src.to_dict() for src in rag_result.sources]
            _render_sources_expander(sources_dicts)

        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": rag_result.answer,
                "status": rag_result.status,
                "retrieval_time": rag_result.retrieval_time,
                "generation_time": rag_result.generation_time,
                "total_time": rag_result.total_time,
                "sources": sources_dicts,
            }
        )


def _render_analytics_page(metrics_tracker: MetricsTracker) -> None:
    st.title("System Analytics")
    st.caption(
        "Real local resource snapshots from `psutil` and evaluation logs stored in "
        "`data/logs/query_logs.csv`. Accuracy and hallucination rates are shown only "
        "when ground-truth labels exist."
    )

    snapshot = metrics_tracker.capture_resources()
    st.markdown('<div class="cm-section-title">Current Resource Usage</div>', unsafe_allow_html=True)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("CPU Usage", format_metric_value(snapshot.cpu_percent, suffix="%", decimals=1))
    r2.metric(
        "System RAM Usage",
        format_metric_value(snapshot.system_ram_percent, suffix="%", decimals=1),
    )
    r3.metric(
        "App Process RAM",
        format_metric_value(snapshot.process_ram_mb, suffix=" MB", decimals=1),
    )
    if snapshot.system_ram_used_gb is not None and snapshot.system_ram_total_gb is not None:
        ram_cap = f"{snapshot.system_ram_used_gb:.1f} / {snapshot.system_ram_total_gb:.1f} GB"
    else:
        ram_cap = "N/A"
    r4.metric("RAM Capacity Used", ram_cap)

    try:
        df = metrics_tracker.load_records()
        summary = metrics_tracker.compute_summary(df)
    except MetricsError as exc:
        st.error(f"Could not load evaluation logs: {exc}")
        return

    st.divider()
    st.markdown('<div class="cm-section-title">Evaluation Summary</div>', unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Questions", str(summary["total_questions"]))
    s2.metric("Answered", str(summary["answered_count"]))
    s3.metric("Unanswered (Not Found)", str(summary["not_found_count"]))
    s4.metric("Errors", str(summary["error_count"]))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Avg Response Time", format_duration(summary["avg_response_time_s"]))
    m2.metric(
        "Avg RAM (Process)",
        format_metric_value(summary["avg_process_ram_mb"], suffix=" MB", decimals=1),
    )
    m3.metric(
        "Avg CPU Usage",
        format_metric_value(summary["avg_cpu_percent"], suffix="%", decimals=1),
    )

    if summary["accuracy_labeled_count"] > 0 and summary["accuracy_percent"] is not None:
        m4.metric(
            "Accuracy",
            f"{summary['accuracy_percent']:.1f}%",
            delta=f"{summary['correct_count']}/{summary['accuracy_labeled_count']} labeled",
            delta_color="off",
        )
    else:
        m4.metric("Accuracy", "N/A", delta="No labels yet", delta_color="off")

    if (
        summary["hallucination_labeled_count"] > 0
        and summary["hallucination_percent"] is not None
    ):
        m5.metric(
            "Hallucination Rate",
            f"{summary['hallucination_percent']:.1f}%",
            delta=f"{summary['hallucination_count']}/{summary['hallucination_labeled_count']} labeled",
            delta_color="off",
        )
    else:
        m5.metric("Hallucination Rate", "N/A", delta="No labels yet", delta_color="off")

    if df.empty:
        st.info(
            "No query metrics have been logged yet. Ask a question in **Ask CampusMind** "
            "to populate evaluation analytics."
        )
        return

    st.divider()
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown('<div class="cm-section-title">Query Outcomes</div>', unsafe_allow_html=True)
        outcome_df = pd.DataFrame(
            {
                "Count": [
                    summary["answered_count"],
                    summary["not_found_count"],
                    summary["error_count"],
                ]
            },
            index=["Answered", "Not Found", "Error"],
        )
        st.bar_chart(outcome_df, color="#1F4E79")

    with chart_col2:
        st.markdown(
            '<div class="cm-section-title">Response Latency (seconds)</div>',
            unsafe_allow_html=True,
        )
        latency_df = df[["retrieval_time_s", "generation_time_s", "response_time_s"]].apply(
            pd.to_numeric, errors="coerce"
        )
        latency_df.columns = ["Retrieval (s)", "Generation (s)", "Total (s)"]
        st.line_chart(latency_df)

    st.divider()
    st.markdown('<div class="cm-section-title">Evaluation Log History</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

    exp_col, clr_col = st.columns([1, 2])
    with exp_col:
        st.download_button(
            label="Export Evaluation CSV",
            data=build_analytics_export_bytes(df),
            file_name="campusmind_evaluation_logs.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with clr_col:
        with st.expander("Clear Evaluation Logs"):
            confirm_log_clear = st.checkbox("Confirm deleting data/logs/query_logs.csv")
            if st.button("Delete Evaluation CSV", disabled=not confirm_log_clear):
                metrics_tracker.clear_logs()
                st.success("Evaluation log file cleared.")
                st.rerun()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="CampusMind AI — Offline University PDF Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    ensure_directories()
    _init_session_state()

    embedding_generator = get_cached_embedding_generator()
    ollama_client = get_cached_ollama_client()
    metrics_tracker = get_cached_metrics_tracker()
    store_bundle = get_cached_vector_store_bundle()
    vector_store: NumPyVectorStore = store_bundle["store"]
    store_load_error: Optional[str] = store_bundle["load_error"]

    page, top_k, min_score = _render_sidebar(vector_store, ollama_client, metrics_tracker)

    if store_load_error:
        st.error(
            f"Saved vector store could not be loaded: {store_load_error}. "
            "Use **Clear Corrupted Index** below to reset."
        )
        if st.button("Clear Corrupted Index"):
            vector_store.clear(delete_files=True)
            store_bundle["load_error"] = None
            st.success("Corrupted index cleared. Please re-upload your PDFs in Document Library.")
            st.rerun()

    ollama_health = _get_ollama_health(ollama_client, force_refresh=False)

    if page == "Dashboard":
        _render_dashboard(vector_store, ollama_health, metrics_tracker)
    elif page == "Document Library":
        _render_document_library(vector_store, embedding_generator)
    elif page == "Ask CampusMind":
        _render_qa_page(
            store=vector_store,
            embedding_generator=embedding_generator,
            ollama_client=ollama_client,
            metrics_tracker=metrics_tracker,
            ollama_health=ollama_health,
            top_k=top_k,
            min_score=min_score,
        )
    elif page == "System Analytics":
        _render_analytics_page(metrics_tracker)


if __name__ == "__main__":
    main()
