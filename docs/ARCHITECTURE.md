# CampusMind AI — System Architecture

This document describes the technical design, data flow, offline guarantees, and module responsibilities of **CampusMind AI**.

## 1. High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph UI ["Streamlit Web UI (app.py · 127.0.0.1:8501)"]
        Nav["Sidebar Navigation & Retrieval Controls"]
        Dash["Dashboard View"]
        Lib["Document Library View"]
        QA["Ask CampusMind (Chat UI)"]
        Ana["System Analytics View"]
    end

    subgraph Ingestion ["1. PDF Ingestion Pipeline"]
        Raw["data/raw_pdfs/*.pdf"]
        Proc["src/pdf_processor.py<br/>PyMuPDF + Overlapping Chunker"]
        Utils["src/utils.py<br/>SHA-256 · Sanitize · Clean · Log"]
    end

    subgraph Vector ["2. Offline Embeddings & Vector Store"]
        Emb["src/embeddings.py<br/>all-MiniLM-L6-v2 (CPU, Offline)"]
        Store["src/vector_store.py<br/>NumPyVectorStore (Cosine Similarity)"]
        Disk["data/vector_store/<br/>embeddings.npy · chunks_metadata.json · manifest.json"]
    end

    subgraph RAG ["3. Single-Turn Grounded RAG"]
        Pipe["src/rag_pipeline.py<br/>Prompt Builder · Abstention · Citation Check"]
        LLM["src/llm_client.py<br/>OllamaClient (localhost only, stream=False)"]
        Ollama["Ollama Server (127.0.0.1:11434)<br/>Model: qwen2.5:1.5b"]
    end

    subgraph Monitor ["4. Monitoring & Evaluation"]
        Metrics["src/metrics.py<br/>psutil + pandas"]
        CSV["data/logs/query_logs.csv"]
    end

    Lib --> Raw
    Raw --> Proc
    Proc --> Utils
    Proc --> Emb
    Emb --> Store
    Store <--> Disk

    QA --> Pipe
    Pipe --> Emb
    Pipe --> Store
    Pipe --> LLM
    LLM --> Ollama

    QA --> Metrics
    Metrics <--> CSV
    Dash --> Store
    Dash --> Metrics
    Dash --> LLM
    Ana --> Metrics
```

---

## 2. Configuration & Threading Safety (`src/__init__.py`, `src/config.py`)

### Centralized Settings
`src/config.py` resolves all paths relative to `BASE_DIR = Path(__file__).resolve().parent.parent` and holds every tunable parameter:

| Setting | Value | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Localhost-only inference endpoint |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Exact local Ollama model tag |
| `OLLAMA_NUM_CTX` | `2048` | Context window sized for 16 GB RAM |
| `OLLAMA_TEMPERATURE` | `0.1` | Low temperature for factual answers |
| `OLLAMA_STREAM` | `False` | Non-streaming response mode |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Offline embedding model |
| `EMBEDDING_DEVICE` | `cpu` | Reliable inference on Apple Silicon M4 |
| `EMBEDDING_BATCH_SIZE` | `32` | Memory-friendly batch encoding |
| `EMBEDDING_DIM` | `384` | Output vector dimension |
| `LOCAL_FILES_ONLY` | `True` | Blocks runtime downloads |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `120` chars | Fits safely inside MiniLM's 256-token window |
| `MIN_PAGE_TEXT_CHARS` | `10` | Flags blank/image-only pages |
| `MAX_PDF_SIZE_MB` | `50` | Upload safety limit |
| `DEFAULT_TOP_K` | `4` | Default retrieved passages |
| `MIN_SIMILARITY_SCORE` | `0.25` | Minimum cosine similarity gate |

### Single-Threaded BLAS/OpenMP Initialization
To prevent native thread oversubscription on macOS Apple Silicon, `src/__init__.py` calls `configure_runtime_threading()` before any submodule imports `numpy`, `pandas`, `torch`, or `sentence-transformers`:
- `OMP_NUM_THREADS=1`
- `MKL_NUM_THREADS=1`
- `VECLIB_MAXIMUM_THREADS=1`
- `OPENBLAS_NUM_THREADS=1`
- `TOKENIZERS_PARALLELISM=false`

`os.environ.setdefault()` is used by default so explicit shell overrides remain respected. Inside `src/embeddings.py`, `_configure_torch_threads(1)` also caps PyTorch intra-op/inter-op thread counts safely (catching `RuntimeError` if inter-op threads were already initialized).

---

## 3. PDF Ingestion Pipeline (`src/utils.py`, `src/pdf_processor.py`)

1. **Filename Sanitization & Hashing (`src/utils.py`):**
   - `sanitize_filename()` normalizes Windows/POSIX path separators, strips directory traversal, replaces whitespace/unsafe characters, truncates overly long stems (120 chars), and preserves extensions.
   - `compute_file_hash()` / `compute_bytes_hash()` stream SHA-256 digests in 64 KB blocks to keep RAM flat on large PDFs.
   - `clean_text()` removes null bytes (`\x00`) and zero-width characters (`\u200b`), normalizes non-breaking spaces and line endings, rejoins lowercase hyphenated line wraps (`algo-\nrithm` → `algorithm`), collapses excess horizontal whitespace, and preserves paragraph breaks (`\n\n`).
2. **Validation (`validate_pdf_file()`):**
   - Rejects missing paths, non-files, non-`.pdf` extensions, 0-byte files, and PDFs exceeding `MAX_PDF_SIZE_MB`.
3. **Page-by-Page Extraction (`extract_pages_from_pdf()`):**
   - Opens files with `with pymupdf.open(str(path)) as doc:` so handles close cleanly even on failure.
   - Detects encrypted/password-protected PDFs (`EncryptedPDFError`) and 0-page/corrupted PDFs (`CorruptedPDFError`).
   - Uses default reading-order `page.get_text("text")` (avoids `sort=True` scrambling multi-column academic layouts).
   - Strictly assigns **1-based `page_number = page_idx + 1`**.
   - Tracks pages below `MIN_PAGE_TEXT_CHARS` in `empty_pages`; if all pages lack text, marks `is_scanned_or_empty=True` with a clear warning explaining OCR is not supported.
4. **Page-Independent Overlapping Chunking (`chunk_text()`):**
   - Chunks **each page independently** so every chunk maps unambiguously to a single `page_number`.
   - Prefers natural boundaries inside the second half of the window: paragraph break (`\n\n`) → sentence end (`. `, `? `, `! `, `.\n`, `?\n`, `!\n`) → single newline (`\n`) → space (` `).
   - Tracks `prev_end` and emits any window containing uncovered non-whitespace text — guaranteeing **short trailing passages are never silently discarded** while duplicate overlap-only chunks are skipped.
   - Enforces strict loop invariants (`orig_start < next_start <= end`) to prevent both infinite loops and skipped characters.
   - Builds deterministic `chunk_id` values formatted as `<hash8>_p<page_number>_c<chunk_index>`.

---

## 4. Offline Embedding Generation (`src/embeddings.py`)

- **Lazy Offline Loading:** `EmbeddingGenerator.load_model()` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` **before** lazily importing `sentence_transformers`. It instantiates `SentenceTransformer(model_name, device="cpu", local_files_only=True)`.
- **Error Handling:** Raises `EmbeddingModelNotCachedError` with the exact one-time download command if the model is absent from the local Hugging Face cache.
- **Input & Output Guarantees:**
  - Rejects non-string or empty/whitespace-only inputs.
  - Converts outputs to C-contiguous `float32` 2D arrays.
  - Checks `np.all(np.isfinite(vectors))` to reject `NaN`/`Inf`.
  - Applies zero-vector-safe `l2_normalize()` so inner products equal exact cosine similarity.
- **Singleton Helper:** `get_embedding_generator()` shares one instance across requests so the model stays resident in memory.

---

## 5. Vector Storage & Similarity Search (`src/vector_store.py`)

### Why NumPy Replaced FAISS
During macOS Apple Silicon testing, the `pip` environment contained **three separate `libomp.dylib` runtimes** under `torch`, `scikit-learn`, and `faiss-cpu`. Loading PyTorch and FAISS into the same process triggered `OMP: Error #15` in either import order when OpenMP thread controls initialized. Replacing FAISS with exact NumPy cosine similarity eliminated the conflict completely with zero external dependencies and no `KMP_DUPLICATE_LIB_OK` workaround.

### Persisted Files (`data/vector_store/`)
| File | Format | Contents |
| --- | --- | --- |
| `embeddings.npy` | Binary NumPy array (`float32`, `allow_pickle=False`) | Shape `(num_chunks, 384)` L2-normalized vectors |
| `chunks_metadata.json` | UTF-8 JSON list | `chunk_id`, `text`, `source_file`, `document_id`, `file_hash`, 1-based `page_number`, `chunk_index`, `char_count` |
| `manifest.json` | UTF-8 JSON object | Per-document SHA-256 hash, filename, page counts, chunk count, empty pages, warnings, UTC timestamp |

All writes are atomic using temporary sibling files and `os.replace()`. For `.npy` files, `_atomic_write_npy()` passes an open binary file object to `np.save()` so NumPy writes cleanly to `.tmp` instead of appending an extra `.npy` suffix.

### Cosine Similarity Computation
```python
scores = np.sum(self._embeddings * normalized_query[0], axis=1, dtype=np.float64)
```
- Uses elementwise multiply + `float64` sum reduction to avoid spurious macOS Apple Silicon Accelerate (`vecLib`) float32 `matmul` floating-point status warnings while maintaining high numerical accuracy without duplicating the matrix in float64.
- Verifies `np.all(np.isfinite(scores))`, clamps rounding drift to `[-1.0, 1.0]`, and sorts descending stably (`np.argsort(-scores, kind="mergesort")[:k]`).
- Filters out results with `score < min_score` and returns `SearchResult` dataclasses.

### Integrity & Reload Validation
On `load()`, `NumPyVectorStore` verifies:
- Both `embeddings.npy` and `chunks_metadata.json` exist (or neither exists for a fresh start).
- Numeric dtype, 2D shape, expected dimension, finite values, and exact vector/metadata row count match.
- Required metadata keys exist on every entry.
- If `manifest.json` is missing or unreadable, it logs a warning and rebuilds document entries from `chunks_metadata.json`.

---

## 6. Local LLM Integration (`src/llm_client.py`)

- **Localhost Enforcement:** `_validate_local_base_url()` permits only `http`/`https` schemes targeting `127.0.0.1`, `localhost`, or `::1`, raising `ValueError` for any external host.
- **Request Contract:** Sends non-streaming (`stream: False`) `POST http://127.0.0.1:11434/api/chat` requests with `model: "qwen2.5:1.5b"`, `system` + `user` messages, `temperature: 0.1`, and `num_ctx: 2048`.
- **Health Check:** `GET /api/tags` verifies whether Ollama is reachable and whether `qwen2.5:1.5b` is installed locally.
- **Error Classification:**
  - `OllamaConnectionError`: refused connection or request timeout.
  - `OllamaModelError`: HTTP 404 (model missing) or JSON `"error"` payload.
  - `OllamaResponseError`: non-200 HTTP status, invalid JSON, missing `message` object, or empty content.
- **Timing & Token Counts:** Measures wall-clock `generation_time` with `time.perf_counter()` and passes through `prompt_eval_count` / `eval_count` only when Ollama returns integers (never fabricated).

---

## 7. Retrieval, Citation Handling & Abstention (`src/rag_pipeline.py`)

### Single-Turn Grounded Flow
```mermaid
sequenceDiagram
    participant U as Student (Streamlit UI)
    participant P as RAGPipeline
    participant E as EmbeddingGenerator
    participant V as NumPyVectorStore
    participant L as OllamaClient (qwen2.5:1.5b)
    participant M as MetricsTracker

    U->>P: answer_question(question, top_k, min_score)
    alt Empty question or empty vector store
        P-->>U: RAGResult (empty_question / empty_store)
    else Valid query & indexed docs
        P->>E: embed_query(question)
        E-->>P: (1, 384) normalized float32
        P->>V: search(query_vec, top_k, min_score)
        V-->>P: retrieved_chunks (sorted SearchResult list)
        alt No chunks >= min_score
            P-->>U: RAGResult (status="not_found", sources=[])
        else Relevant chunks found
            P->>L: chat(user_prompt with [File, Page N], SYSTEM_PROMPT)
            L-->>P: LLMResponse (content, generation_time, tokens)
            P->>P: Check abstention & validate [File, Page N] labels
            P-->>U: RAGResult (answer, sources, timings, retrieved_chunks)
        end
    end
    U->>M: log_rag_result(rag_result)
```

### Grounding Guarantees
- **Single-turn only:** Previous chat messages are displayed visually in Streamlit session state and never passed into `SYSTEM_PROMPT` or `user_prompt`.
- **Exact citation headers:** Each retrieved chunk is labeled `Passage i — Source: [source_file, Page page_number] (Similarity: 0.xxx)`.
- **Explicit abstention:** If zero chunks clear `min_score`, Ollama is skipped entirely. If Ollama responds with abstention wording (e.g., `"The answer could not be found in the uploaded documents."`), `RAGResult` sets `status="not_found"`, `found_answer=False`, and `sources=[]` so misleading citations are not displayed.
- **Ungrounded citation audit:** `_find_ungrounded_citations()` scans the answer for `[Filename, Page N]` labels and logs a warning if any do not match the retrieved chunks.

---

## 8. Evaluation Metrics & Resource Monitoring (`src/metrics.py`)

- **Resource Snapshots (`psutil`):** Captures process RSS (`process_ram_mb`), system memory percentage/GB, and non-blocking CPU percentage (`cpu_percent(interval=None)`). Individual sensor failures degrade cleanly to `None`.
- **CSV Persistence (`pandas`):** Appends structured `EvaluationRecord` rows to `data/logs/query_logs.csv` matching `CSV_COLUMNS` (23 columns including timestamps, outcome, latencies, RAM/CPU, retrieval counts, top score, sources, model, token counts, optional labels, notes, and errors).
- **Outcome Mapping:** `answered` → `answered`, `not_found` → `not_found`, and validation/store/retrieval/LLM failures → `error`.
- **Strict Honesty:**
  - `is_correct` and `hallucinated` default to `None`.
  - `_parse_optional_bool()` converts empty/`NaN` CSV cells back to `None` on reload.
  - `compute_summary()` computes accuracy and hallucination frequency **strictly over explicitly labeled rows**, returning `None` (never `NaN` or fabricated zeros) when labels or measurements are absent.

---

## 9. Streamlit Application Architecture (`app.py`)

### Resource Caching & Rerun Behavior
- Calls `configure_runtime_threading()` before importing `streamlit` or `pandas`.
- Uses `@st.cache_resource` for:
  - `EmbeddingGenerator` (avoids reloading PyTorch/MiniLM on every widget interaction)
  - `OllamaClient`
  - `MetricsTracker`
  - `NumPyVectorStore` bundle (`{"store": store, "load_error": ...}` so a corrupted index shows a recovery banner instead of crashing the app)
- Stores UI-only state (`chat_history`, `ollama_health`, `last_ingest_results`) in `st.session_state`.
- Wraps all UI execution inside `main()` guarded by `if __name__ == "__main__":`, allowing `tests/test_app.py` to import and unit-test ingestion, duplicate checks, rebuild/clear, formatting, and CSV export helpers without launching a browser.

### Four-View Dashboard
1. **Dashboard:** Hero banner, 4 KPI cards (Documents, Chunks, LLM Status, System RAM), Recent Query Statistics, health warnings, and latest 5 queries table.
2. **Document Library:** Multi-PDF uploader, progress bar, SHA-256 duplicate skipping, per-file status banners, indexed documents table, and confirmed *Rebuild Index from Saved PDFs* / *Clear All Data* controls.
3. **Ask CampusMind:** Chat UI, visual history, Clear Chat View button, abstention/error callouts, per-answer latency captions, and expandable verbatim source citations.
4. **System Analytics:** Live `psutil` snapshot, summary KPIs (showing `N/A` for unlabeled accuracy/hallucination), outcome bar chart, latency line chart, full log table, CSV download button, and confirmed log deletion.
