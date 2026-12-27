# CampusMind AI

**A fully offline, local AI-powered PDF question-answering assistant for universities.**

CampusMind AI lets students, faculty, and staff upload university PDFs (syllabi, handbooks, lecture notes, exam regulations, and campus guides) and ask natural-language questions grounded strictly in those documents — with exact inline source citations (`[Filename.pdf, Page N]`), zero cloud API calls, and built-in resource/evaluation monitoring.

> Built for a Data Science & AI internship assignment and verified on a **MacBook Air M4 (16 GB RAM)** running **macOS** and **Python 3.9.6**.

---

## Problem Statement

University students and staff frequently search across dozens of long PDFs to find specific rules, deadlines, schedules, and policies. Keyword search misses paraphrased questions, while cloud-based AI assistants raise privacy concerns, require internet access, incur API costs, and often hallucinate unsupported answers without reliable page references.

**CampusMind AI solves this** by running the entire Retrieval-Augmented Generation (RAG) pipeline locally:
- Documents never leave the machine.
- Every answer cites the exact PDF filename and 1-based page number from retrieved passages.
- When the uploaded documents do not support an answer, the assistant explicitly abstains instead of guessing.

---

## Key Features

- **100% Local & Offline Processing:** No OpenAI, Gemini, Anthropic, or paid/cloud APIs. Streamlit telemetry is disabled and bound to `127.0.0.1`.
- **Multi-PDF Ingestion & Validation:** Validates file type, size limit (50 MB), empty/corrupted files, password-protected PDFs, and scanned/image-only PDFs using **PyMuPDF**.
- **Page-Preserving Chunking:** Extracts and chunks each page independently so every chunk retains its exact **1-based page number**, source filename, and SHA-256 hash — preserving short trailing passages without silent text loss.
- **Offline Semantic Embeddings:** Generates 384-dimensional L2-normalized vectors locally on CPU using `sentence-transformers/all-MiniLM-L6-v2` with `local_files_only=True`.
- **Custom NumPy Cosine-Similarity Vector Store:** Persists normalized `float32` embeddings (`embeddings.npy`), chunk metadata (`chunks_metadata.json`), and document manifest (`manifest.json`) atomically with zero FAISS/OpenMP duplicate-library conflicts on macOS Apple Silicon.
- **Duplicate Detection & Clear/Rebuild Workflow:** Skips duplicate uploads using SHA-256 content hashing and provides confirmed *Rebuild Index from Saved PDFs* and *Clear All Data* controls.
- **Single-Turn Grounded Q&A with Local Ollama:** Sends non-streaming requests strictly to `http://127.0.0.1:11434/api/chat` using `qwen2.5:1.5b`. Previous chat messages are displayed visually in the UI and never injected into the LLM prompt.
- **Explicit Abstention & Citation Checking:** Returns `"The answer could not be found in the uploaded documents."` when no relevant chunks pass the similarity threshold or when the model abstains; logs warnings if any citation does not match retrieved passages.
- **Real Evaluation Metrics & Resource Monitoring:** Captures real RAM/CPU snapshots with `psutil`, logs query latency/outcomes to CSV via `pandas`, visualizes charts in Streamlit, and exports CSV reports. Accuracy and hallucination rates are shown strictly as `N/A` unless ground-truth labels exist.

---

## Technology Stack

| Layer | Technology | Role |
| --- | --- | --- |
| Language & Runtime | Python 3.9.6+ | Core application and tests |
| Local LLM Server | [Ollama](https://ollama.com/) (`http://127.0.0.1:11434`) | Local inference host |
| Language Model | `qwen2.5:1.5b` | Non-streaming grounded answer generation |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` | Offline 384-dim CPU embeddings |
| Vector Search | NumPy (`float32` matrix + `float64` reduction) | Exact cosine similarity & persistence |
| PDF Extraction | PyMuPDF (`pymupdf`) | Page-by-page text extraction |
| Web Interface | Streamlit (`127.0.0.1:8501`) | Dark-mode dashboard, library, chat, analytics |
| Monitoring & Analytics | `psutil`, `pandas` | RAM/CPU snapshots, CSV logging, summaries |
| HTTP Client | `requests` | Localhost REST calls to Ollama API |

> **Why NumPy instead of FAISS?** On macOS Apple Silicon `pip` environments, PyPI wheels for `torch`, `scikit-learn`, and `faiss-cpu` bundle separate `libomp.dylib` runtimes that collide with `OMP: Error #15` in the same process. Using NumPy keeps exact cosine similarity sub-millisecond for university PDF collections while eliminating the native OpenMP conflict.

---

## System Architecture

```text
University PDFs
   │
   ▼  PyMuPDF (per-page extraction + SHA-256 hash)
Text Cleaning & Overlapping Chunking (1-based page numbers preserved)
   │
   ▼  sentence-transformers/all-MiniLM-L6-v2 (CPU, local_files_only=True)
L2-Normalized float32 Embeddings (384 dims)
   │
   ▼  NumPyVectorStore (atomic save/load)
data/vector_store/{embeddings.npy, chunks_metadata.json, manifest.json}
   │
   ├──► Query Embedding ──► Cosine Similarity Search (Top-K & min_score)
   │                             │
   │                    [No hits] └──► Immediate Abstention (LLM skipped)
   │                             │
   │                             ▼  Strict Grounded Prompt + [File.pdf, Page N]
   │                       Ollama POST 127.0.0.1:11434/api/chat (qwen2.5:1.5b)
   │                             │
   │                             ▼
   │                    Grounded Answer + Citations + Latencies
   │                             │
   └──► psutil + pandas ─────────┴──► data/logs/query_logs.csv ──► Streamlit Analytics
```

For a detailed module-by-module breakdown and Mermaid sequence/flowchart diagrams, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Complete Workflow

1. **Upload & Validate:** In **Document Library**, upload one or more `.pdf` files. Non-PDFs, empty files, corrupted files, encrypted PDFs, and duplicate SHA-256 hashes are flagged safely.
2. **Extract & Chunk:** `src/pdf_processor.py` reads each page with PyMuPDF, cleans PDF artifacts (null bytes, hyphenated line wraps, irregular whitespace), and splits each page independently into overlapping chunks while preserving exact 1-based page numbers.
3. **Embed & Store:** `src/embeddings.py` loads `all-MiniLM-L6-v2` from the local Hugging Face cache on CPU and encodes chunks in batches of 32. `src/vector_store.py` validates dimensions and finiteness, L2-normalizes vectors, and saves `embeddings.npy`, `chunks_metadata.json`, and `manifest.json` atomically.
4. **Retrieve & Generate:** In **Ask CampusMind**, each question is embedded locally and matched against `NumPyVectorStore`. If passages clear `min_score`, only those passages are sent to local Ollama (`qwen2.5:1.5b`, `stream=False`, `temperature=0.1`). If no passages match or the LLM abstains, no misleading citations are attached.
5. **Monitor & Export:** Every query logs real retrieval/generation/total latencies, outcome (`answered` / `not_found` / `error`), and `psutil` RAM/CPU metrics to `data/logs/query_logs.csv`. Open **System Analytics** to inspect charts and export the CSV.

---

## Project Directory Structure

```text
CampusMind-AI/
├── .streamlit/
│   └── config.toml            # Localhost binding (127.0.0.1:8501) & telemetry disabled
├── data/
│   ├── raw_pdfs/              # Local uploaded PDFs (git-ignored)
│   ├── vector_store/          # Persisted embeddings.npy, metadata & manifest (git-ignored)
│   └── logs/                  # campusmind.log & query_logs.csv (git-ignored)
├── docs/
│   └── ARCHITECTURE.md        # Detailed architecture & Mermaid diagram
├── src/
│   ├── __init__.py            # Applies safe single-threaded BLAS/OpenMP env vars on import
│   ├── config.py              # Central paths, model tags, chunking, RAG & threading settings
│   ├── utils.py               # Logging, SHA-256 hashing, filename sanitization, text cleanup
│   ├── pdf_processor.py       # PyMuPDF extraction & page-preserving overlapping chunking
│   ├── embeddings.py          # Offline Sentence Transformers loader & L2 normalization
│   ├── vector_store.py        # Persistent NumPy cosine-similarity vector store
│   ├── llm_client.py          # Localhost-only Ollama REST API client (non-streaming)
│   ├── rag_pipeline.py        # Single-turn grounded RAG orchestrator & citation checks
│   └── metrics.py             # psutil monitoring, pandas CSV logging & honest summaries
├── tests/
│   ├── __init__.py
│   ├── test_phase1.py         # Config, utils, chunking & PDF extraction tests (18 tests)
│   ├── test_phase2.py         # Threading, embeddings & NumPy store tests (17 tests)
│   ├── test_phase3.py         # Mocked Ollama client & RAG pipeline tests (13 tests)
│   ├── test_phase4.py         # Mocked psutil & CSV metrics tests (8 tests)
│   └── test_app.py            # Browser-free app.py helper tests (5 tests)
├── app.py                     # Streamlit entry point (4 views, dark dashboard)
├── requirements.txt           # Local-only Python dependencies
├── .gitignore                 # Excludes venv, local PDFs, indexes, logs & temp files
└── README.md
```

---

## Installation Prerequisites

- **OS:** macOS (Apple Silicon M1–M4 recommended; tested on MacBook Air M4 with 16 GB RAM)
- **Python:** 3.9.6 or newer (3.9–3.12 recommended)
- **Ollama:** Installed locally with enough disk space for `qwen2.5:1.5b` (~1.0 GB)
- **One-time internet access:** Needed **only once** during setup to install Python packages and cache the two local models. After setup, CampusMind AI runs completely offline.

---

## Step-by-Step Setup (macOS)

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd CampusMind-AI
```

### 2. Verify Python version
```bash
python3 --version
```

### 3. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Python dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Pre-download the local embedding model (one-time)
CampusMind AI loads `sentence-transformers/all-MiniLM-L6-v2` with `local_files_only=True`, so cache it once while online:
```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

---

## Ollama Installation & Model Download

### 1. Install Ollama
Install using Homebrew (or download from the official Ollama website):
```bash
brew install ollama
```

### 2. Start the local Ollama server
Keep this running in a terminal window (or use the Ollama macOS desktop app):
```bash
ollama serve
```

### 3. Pull the exact model used by CampusMind AI
In a second terminal window:
```bash
ollama pull qwen2.5:1.5b
ollama list
```

### 4. Verify local connectivity (optional)
```bash
python -c "from src.llm_client import OllamaClient; print(OllamaClient().health_check())"
```

---

## Running the Application

With your virtual environment activated and Ollama running locally:
```bash
cd CampusMind-AI
source .venv/bin/activate
streamlit run app.py
```

The application opens locally at **`http://127.0.0.1:8501`**.

> **Offline demo tip:** After setup is complete, you can turn off Wi-Fi completely and continue uploading PDFs, indexing chunks, and asking questions without any internet connection.

---

## Running Unit Tests

All **61 unit tests** run offline using mocks/fakes and temporary directories (no Ollama server, network calls, or browser required):

```bash
cd CampusMind-AI
source .venv/bin/activate
python -m unittest discover -s tests -v
```

| Test Module | Coverage | Tests |
| --- | --- | ---: |
| `tests/test_phase1.py` | Config, utils, chunking invariants, real temp PDF extraction | 18 |
| `tests/test_phase2.py` | Threading guards, offline embedding wrapper, NumPy vector store | 17 |
| `tests/test_phase3.py` | Local Ollama client, RAG citations, abstention & error handling | 13 |
| `tests/test_phase4.py` | Mocked `psutil` snapshots, CSV persistence, honest summary math | 8 |
| `tests/test_app.py` | PDF upload/dedup helpers, rebuild/clear, formatting, CSV export | 5 |
| **Total** | | **61** |

---

## Example Questions & Expected Response Format

> These illustrative examples demonstrate the grounded citation and abstention behavior (using sample university policy text). Actual outputs depend on the PDFs you upload.

- **Answerable factual question**
  - *Question:* `What is the minimum attendance required in lectures?`
  - *Answer:* `Students must maintain at least 75 percent attendance in all lectures [Handbook.pdf, Page 2].`
  - *Sources & Citations:* Expandable panel showing `Handbook.pdf`, Page `2`, cosine similarity score, and verbatim chunk excerpt.

- **Schedule / policy lookup**
  - *Question:* `What time does the central library close?`
  - *Answer:* `The central university library opens at 8 AM and closes at 10 PM daily [Campus_Guide.pdf, Page 4].`

- **Out-of-scope / unanswerable question**
  - *Question:* `What is the cafeteria pizza price?`
  - *Answer:* `The answer could not be found in the uploaded documents.`
  - *Sources & Citations:* None attached (prevents misleading citations).

---

## Screenshots

> Add screenshots from your local session under a `docs/screenshots/` folder and replace the placeholders below before publishing.

| View | Preview |
| --- | --- |
| **Dashboard** | `![Dashboard](docs/screenshots/dashboard.png)` *(placeholder)* |
| **Document Library** | `![Document Library](docs/screenshots/document_library.png)` *(placeholder)* |
| **Ask CampusMind (Q&A + Citations)** | `![Ask CampusMind](docs/screenshots/qa_chat.png)` *(placeholder)* |
| **System Analytics & CSV Export** | `![System Analytics](docs/screenshots/analytics.png)` *(placeholder)* |

---

## Privacy & Offline Processing

- **No cloud inference or embeddings:** `src/llm_client.py` explicitly rejects any URL outside `127.0.0.1`, `localhost`, or `::1`. `src/embeddings.py` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and loads with `local_files_only=True`.
- **Telemetry disabled:** `.streamlit/config.toml` sets `gatherUsageStats = false` and binds the server strictly to `127.0.0.1`.
- **Zero external frontend assets:** Dashboard styling uses inline CSS and system fonts only — no external CDNs, tracking pixels, or font requests.
- **Local data kept out of Git:** `.gitignore` excludes uploaded PDFs (`data/raw_pdfs/*`), generated vector stores (`data/vector_store/*`), runtime/query logs (`data/logs/*`), virtual environments, and temporary files.
- **Evaluation integrity:** `is_correct` and `hallucinated` remain `None` (`N/A` in the UI) unless explicitly labeled. No metrics or citations are ever fabricated.

---

## Limitations & Future Improvements

### Current Limitations
- **No OCR support:** Scanned/image-only PDFs are detected and flagged with a warning, but text is not extracted from images.
- **Single-turn Q&A only:** Visual chat history is preserved in Streamlit session state, while each question is answered independently for best grounding accuracy on a 1.5B model.
- **No individual PDF deletion:** Only *Rebuild Index from Saved PDFs* and *Clear All Data* are implemented.
- **Exact brute-force cosine search:** Fast for typical university collections (hundreds to tens of thousands of chunks), though less scalable for multi-million-chunk corpora.
- **Small local LLM constraints:** `qwen2.5:1.5b` is fast on 16 GB Apple Silicon RAM but can occasionally miss subtle multi-hop reasoning compared to larger local models.
- **Rule-based sentence splitting:** Abbreviations like `"Dr. "` can occasionally trigger an early chunk boundary (mitigated by overlapping chunks).

### Potential Future Improvements
- Add optional offline OCR (e.g., Tesseract) for scanned syllabi and notices.
- Add hybrid retrieval (BM25 lexical scoring + dense cosine similarity) to improve exact course-code and acronym lookups.
- Support optional multi-turn follow-up query rewriting while keeping prompt context small.
- Add per-document removal with incremental metadata/matrix compaction.
- Add a ground-truth labeling workflow directly inside the Analytics tab for internship evaluation reports.
- Support table-aware extraction for structured university fee schedules and exam timetables.
