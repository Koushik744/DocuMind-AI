# DocuMind AI

**DocuMind AI** is a document-grounded question-answering (RAG) chatbot built with **Python 3.10**, **Streamlit**, **PyMuPDF**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **NumPy**, and the official **Google GenAI SDK (`google-genai`)**.

Upload a text-based PDF, ask questions in natural language, and receive clear answers strictly grounded in the retrieved document passages — complete with **verified page references** and **cosine similarity scores**. If the answer is not in the document, DocuMind AI explicitly responds:

> `I could not find this information in the uploaded document.`

---

## Architecture

DocuMind AI follows a clean, modular **Retrieval-Augmented Generation (RAG)** pipeline:

```text
PDF Upload (Streamlit)
   │
   ▼
[pdf_processor.py]  ──► Validate type (.pdf), MIME, size & %PDF- signature
                    ──► Extract text per page via PyMuPDF (1-based page numbers)
                    ──► Normalize text & split into overlapping, boundary-aware chunks
   │
   ▼
[embeddings.py]     ──► Encode chunks with all-MiniLM-L6-v2 (L2-normalized float32)
   │
   ▼
[retriever.py]      ──► Embed user query with the same model
                    ──► Rank chunks via pure NumPy cosine similarity
                    ──► Filter out chunks below similarity threshold
   │
   ▼
[gemini_service.py] ──► Short-circuit with exact fallback if no chunks pass threshold
                    ──► Send retrieved excerpts + strict grounding prompt to Gemini
                    ──► Validate response & strip citations if model reports "not found"
   │
   ▼
Streamlit Chat UI (app.py) ──► User/AI bubbles, page badges & expandable source excerpts
```

### Project Structure

```text
DocuMind-AI/
  app.py                  # Modern Streamlit UI & session lifecycle
  config.py               # Centralized env-driven configuration & constants
  pdf_processor.py        # PDF validation, PyMuPDF extraction & chunking
  embeddings.py           # Lazy SentenceTransformer loader & L2 normalization
  retriever.py            # Pure NumPy cosine similarity & context formatting
  gemini_service.py       # Official Google GenAI SDK wrapper & safety guardrails
  requirements.txt        # Tested, compatible dependencies
  .env.example            # Safe template for environment variables
  .gitignore              # Excludes .env, .venv, caches & secrets
  README.md               # Documentation & setup guide
  tests/
    test_pdf_processor.py # Validation, extraction, empty PDF & chunking tests
    test_retriever.py     # Cosine math, retrieval, guardrails & semantic tests
```

---

## Technology Choices (Interview Notes)

| Component | Choice | Why This Choice? |
|---|---|---|
| **PDF Parsing** | PyMuPDF (`pymupdf`) | Fast C-backed text extraction (`get_text("text", sort=True)`), reliable reading order, and built-in detection for encrypted/corrupted PDFs. |
| **Chunking** | Paragraph/sentence-aware per-page splitter with overlap | Per-page chunking guarantees exact, unambiguous page citations. Overlap prevents splitting key facts across chunk boundaries. |
| **Embeddings** | `all-MiniLM-L6-v2` (Sentence Transformers) | Compact 384-dim dense model, fast on CPU, strong semantic similarity quality for general English prose without external API costs. |
| **Vector Search** | Pure NumPy Cosine Similarity | Transparent, zero external database overhead, exact search (no ANN approximation error) for single-document workloads, with explicit zero-norm safety. |
| **LLM** | Google Gemini via `google-genai` | Official current Google GenAI SDK with `GenerateContentConfig`, low temperature (`0.1`) for deterministic grounded answers, and strict system instructions. |
| **Frontend** | Streamlit | Rapid, reactive Python UI with `@st.cache_resource` to load the embedding model once and `st.session_state` for chat history and document lifecycle. |
| **Config & Security** | `python-dotenv` + `.env` | Keeps `GEMINI_API_KEY` out of source control and masks secret values in error messages before displaying anything in the UI. |
| **Testing** | Pytest | Self-contained tests using in-memory PyMuPDF PDFs, deterministic mock encoders, mocked Gemini clients, and a real semantic integration test. |

---

## Key Grounding & Safety Controls

1. **Two-stage hallucination gate**:
   - **Retrieval gate**: If no chunk meets `SIMILARITY_THRESHOLD`, Gemini is **not even called** — the app immediately returns `"I could not find this information in the uploaded document."` with zero citations.
   - **Generation gate**: System instructions prohibit outside knowledge, enforce inline `(Page X)` citations strictly from provided excerpts, and treat document text as untrusted data (prompt-injection defense). If Gemini replies with the not-found message, citations are stripped so fake references never appear.
2. **File validation**: Checks file extension (`.pdf`), MIME type, non-empty size, configurable size cap (`MAX_FILE_SIZE_MB`), and `%PDF-` magic header bytes.
3. **Graceful edge cases**: Handles blank/scanned image-only PDFs, encrypted PDFs, corrupted files, missing API keys, quota/rate limits, and network errors cleanly.
4. **No secret leakage**: API keys live solely in `.env` (gitignored) and are scrubbed by `mask_error_message()` if an exception string ever contains them.

---

## Installation (Windows PowerShell)

1. **Open PowerShell inside the `DocuMind-AI` folder**:
   ```powershell
   cd "DocuMind-AI"
   ```

2. **Create an isolated Python 3.10 virtual environment**:
   ```powershell
   py -3.10 -m venv .venv
   ```

3. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   > If PowerShell blocks script execution, run:
   > `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

4. **Upgrade pip and install compatible dependencies**:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

> **Note on Pydantic & `google-genai` compatibility**: `google-genai` requires `pydantic>=2.9.0`. Older environments running `pydantic 2.7.x` raise a `NameError` regarding leading-underscore field names during `from google import genai`. `requirements.txt` enforces `pydantic>=2.9.0,<3.0.0` inside `.venv` to prevent this without modifying your global Python installation.

---

## Environment Variable Setup

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` and set your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```
3. Optional settings you can tune in `.env`:
   - `GEMINI_MODEL` (default: `gemini-2.5-flash`)
   - `GEMINI_TEMPERATURE` (default: `0.1`)
   - `EMBEDDING_MODEL_NAME` (default: `all-MiniLM-L6-v2`)
   - `MAX_FILE_SIZE_MB` (default: `20`)
   - `CHUNK_SIZE` (default: `800`)
   - `CHUNK_OVERLAP` (default: `150`)
   - `TOP_K` (default: `4`)
   - `SIMILARITY_THRESHOLD` (default: `0.25`)

> Never commit `.env` to GitHub or hardcode API keys in Python files.

---

## Deploy to Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Select **Create app**, then choose `Koushik744/DocuMind-AI`, branch `main`, and `app.py` as the entry point.
3. In **Advanced settings**, select Python 3.10. Add the Gemini key under **Secrets**:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   ```
4. Select **Deploy**. The app downloads the embedding model during its first startup.

Keep the key in Streamlit's Secrets settings; do not add it to the repository or a committed `.env` file.

---

## Running the Application

With `.venv` activated inside `DocuMind-AI`:

```powershell
streamlit run app.py
```

Or without activating the shell first:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

> On the first PDF upload, `all-MiniLM-L6-v2` (~90 MB) is downloaded once from Hugging Face and cached locally.

---

## Running Tests

With `.venv` activated inside `DocuMind-AI`:

```powershell
pytest -v
```

Or directly via the venv interpreter:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The test suite verifies:
- File extension, MIME type, size limit, and `%PDF-` signature validation
- Multi-page extraction with accurate 1-based page numbers
- Empty/blank PDF and corrupted PDF handling
- Text cleanup (hyphenated breaks, whitespace normalization)
- Overlapping chunk creation and page metadata preservation
- Pure NumPy cosine similarity math (including zero-norm and dimension mismatch checks)
- Relevant chunk retrieval and irrelevant question rejection
- `GeminiService` short-circuiting, missing API key handling, citation stripping on "not found", and API key redaction
- End-to-end semantic retrieval with the real `all-MiniLM-L6-v2` model

---

## Limitations & Future Improvements

### Current Limitations
- **No OCR support**: Scanned image-only PDFs contain no embedded text layer and are rejected gracefully.
- **Single-document session**: Designed to chat with one uploaded PDF at a time using an in-memory NumPy index.
- **Tables & multi-column layouts**: Plain text extraction may simplify complex tables or figures.
- **Lexical exact-match edge cases**: Pure dense retrieval can occasionally rank exact part numbers, IDs, or acronyms lower than semantic paraphrases.

### Future Improvements
- **OCR pipeline** (Tesseract or Gemini multimodal vision) for scanned PDFs.
- **Hybrid retrieval (BM25 + Dense + Reciprocal Rank Fusion)** to combine exact keyword matching with semantic similarity.
- **Cross-encoder reranking** (e.g., `ms-marco-MiniLM-L-6-v2`) to sharpen top-K precision before prompting Gemini.
- **Multi-document workspace** with persistent vector storage (FAISS / Chroma / pgvector).
- **Streaming responses** and automated RAG evaluation (faithfulness, context recall, and citation accuracy via RAGAS).
