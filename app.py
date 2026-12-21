"""DocuMind AI — Grounded PDF Question-Answering Streamlit Application."""

from __future__ import annotations

import hashlib
import html
import math
from typing import Any

import streamlit as st

from config import (
    APP_NAME,
    APP_TAGLINE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    GEMINI_MODEL,
    MAX_FILE_SIZE_MB,
    NOT_FOUND_MESSAGE,
    SIMILARITY_THRESHOLD,
    TOP_K,
    get_gemini_api_key,
)
from embeddings import (
    EmbeddingService,
    WindowsPagingFileError,
    format_paging_file_error,
    is_paging_file_error,
    load_embedding_model,
)
from gemini_service import GeminiService, GeminiServiceError, get_conversational_response
from pdf_processor import (
    DocumentError,
    EmptyDocumentError,
    PDFProcessingError,
    PDFValidationError,
    ProcessedDocument,
    process_pdf,
)
from retriever import VectorRetriever, is_document_overview_query


st.set_page_config(
    page_title=APP_NAME,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean, modern styling that adapts gracefully to light and dark themes."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 5rem;
            max-width: 980px;
        }
        .dm-hero {
            padding: 1.25rem 1.5rem;
            border-radius: 16px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.12) 0%, rgba(14, 165, 233, 0.08) 100%);
            margin-bottom: 1.2rem;
        }
        .dm-hero-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .dm-title {
            font-size: 1.75rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .dm-subtitle {
            font-size: 0.94rem;
            opacity: 0.82;
            margin: 0.28rem 0 0 0;
        }
        .dm-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: rgba(128, 128, 128, 0.08);
        }
        .dm-status-ok {
            color: #10b981;
            border-color: rgba(16, 185, 129, 0.35);
            background: rgba(16, 185, 129, 0.10);
        }
        .dm-status-warn {
            color: #f59e0b;
            border-color: rgba(245, 158, 11, 0.35);
            background: rgba(245, 158, 11, 0.10);
        }
        .dm-doc-card {
            padding: 0.9rem 1rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: rgba(128, 128, 128, 0.06);
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
        }
        .dm-doc-name {
            font-weight: 650;
            font-size: 0.9rem;
            margin-bottom: 0.55rem;
            word-break: break-word;
        }
        .dm-stat-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.45rem;
        }
        .dm-stat-item {
            padding: 0.42rem 0.55rem;
            border-radius: 8px;
            border: 1px solid rgba(128, 128, 128, 0.16);
            background: rgba(128, 128, 128, 0.04);
        }
        .dm-stat-label {
            font-size: 0.7rem;
            opacity: 0.72;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .dm-stat-value {
            font-size: 0.95rem;
            font-weight: 700;
            margin-top: 0.05rem;
        }
        .dm-onboarding {
            padding: 2rem 1.75rem;
            border-radius: 16px;
            border: 1px dashed rgba(128, 128, 128, 0.35);
            background: rgba(128, 128, 128, 0.04);
            text-align: center;
            margin-top: 1rem;
        }
        .dm-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 0.85rem;
            margin-top: 1.4rem;
            text-align: left;
        }
        .dm-step {
            padding: 0.95rem 1rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.18);
            background: rgba(128, 128, 128, 0.05);
        }
        .dm-step-num {
            font-size: 0.72rem;
            font-weight: 700;
            color: #6366f1;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .dm-step-title {
            font-weight: 650;
            font-size: 0.95rem;
            margin: 0.25rem 0;
        }
        .dm-step-desc {
            font-size: 0.84rem;
            opacity: 0.78;
            margin: 0;
        }
        .dm-bubble-user {
            padding: 0.85rem 1.1rem;
            border-radius: 14px 14px 4px 14px;
            border: 1px solid rgba(99, 102, 241, 0.32);
            background: rgba(99, 102, 241, 0.11);
            margin-bottom: 0.2rem;
            line-height: 1.55;
        }
        .dm-bubble-ai {
            padding: 0.9rem 1.15rem;
            border-radius: 14px 14px 14px 4px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: rgba(128, 128, 128, 0.06);
            margin-bottom: 0.35rem;
            line-height: 1.6;
        }
        .dm-bubble-missing {
            border-color: rgba(245, 158, 11, 0.38);
            background: rgba(245, 158, 11, 0.08);
        }
        .dm-source-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
            margin-top: 0.45rem;
            margin-bottom: 0.35rem;
        }
        .dm-source-label {
            font-size: 0.76rem;
            font-weight: 600;
            opacity: 0.72;
            margin-right: 0.15rem;
        }
        .dm-page-badge {
            display: inline-block;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 650;
            border: 1px solid rgba(14, 165, 233, 0.4);
            background: rgba(14, 165, 233, 0.12);
            color: #0284c7;
        }
        .dm-excerpt-box {
            padding: 0.65rem 0.85rem;
            border-radius: 10px;
            border-left: 3px solid #6366f1;
            background: rgba(128, 128, 128, 0.06);
            margin-bottom: 0.55rem;
            font-size: 0.84rem;
            line-height: 1.5;
        }
        .dm-excerpt-meta {
            font-size: 0.75rem;
            font-weight: 650;
            opacity: 0.78;
            margin-bottom: 0.25rem;
        }
        .dm-sidebar-note {
            font-size: 0.78rem;
            opacity: 0.76;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_file_size(size_bytes: int) -> str:
    """Format byte size into a compact human-readable label."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


@st.cache_resource(show_spinner=False)
def get_embedding_service(
    model_name: str,
    device: str = EMBEDDING_DEVICE,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> EmbeddingService:
    """Cache the SentenceTransformer model lazily and once across Streamlit reruns/sessions."""
    model = load_embedding_model(model_name, device=device)
    return EmbeddingService(
        model_name=model_name,
        model=model,
        device=device,
        batch_size=batch_size,
    )


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "messages": [],
        "processed_doc": None,
        "retriever": None,
        "doc_hash": None,
        "last_failed_hash": None,
        "doc_error": None,
        "uploader_key": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_chat() -> None:
    """Clear only the conversation history while keeping the loaded document."""
    st.session_state.messages = []


def reset_document() -> None:
    """Unload the current PDF, clear chat history, and reset the file uploader."""
    st.session_state.processed_doc = None
    st.session_state.retriever = None
    st.session_state.doc_hash = None
    st.session_state.last_failed_hash = None
    st.session_state.doc_error = None
    st.session_state.messages = []
    st.session_state.uploader_key += 1


def index_uploaded_file(uploaded_file: Any, force: bool = False) -> None:
    """Validate, extract, chunk, and embed an uploaded PDF in CPU batches with progress feedback."""
    file_bytes = uploaded_file.getvalue()
    candidate_hash = hashlib.sha256(file_bytes).hexdigest() if file_bytes else ""

    # Skip duplicate indexing across Streamlit reruns when this PDF is already indexed.
    if (
        not force
        and candidate_hash
        and candidate_hash == st.session_state.doc_hash
        and st.session_state.processed_doc is not None
        and st.session_state.retriever is not None
    ):
        return

    # Avoid repeatedly crashing on the same failed PDF during unrelated UI reruns.
    if not force and candidate_hash and candidate_hash == st.session_state.last_failed_hash:
        return

    st.session_state.doc_error = None
    status_slot = st.empty()
    progress_slot = st.empty()
    progress_bar = progress_slot.progress(0, text="Preparing PDF document...")

    try:
        status_slot.caption("Step 1/3: Validating and extracting text from PDF...")
        processed = process_pdf(
            filename=uploaded_file.name,
            file_bytes=file_bytes,
            content_type=getattr(uploaded_file, "type", None),
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        total_chunks = processed.metadata.total_chunks
        total_batches = max(1, math.ceil(total_chunks / EMBEDDING_BATCH_SIZE))

        progress_bar.progress(
            10,
            text=f"Loading embedding model ({EMBEDDING_MODEL_NAME} on {EMBEDDING_DEVICE.upper()})...",
        )
        status_slot.caption(
            f"Step 2/3: Preparing cached {EMBEDDING_MODEL_NAME} model ({EMBEDDING_DEVICE.upper()}, float32)..."
        )
        embedding_service = get_embedding_service(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
            batch_size=EMBEDDING_BATCH_SIZE,
        )

        status_slot.caption(
            f"Step 3/3: Indexing {total_chunks} chunks in {total_batches} batch(es) of up to {EMBEDDING_BATCH_SIZE}..."
        )

        def on_batch_progress(done: int, total: int) -> None:
            ratio = done / max(total, 1)
            pct = min(100, 15 + int(ratio * 85))
            batch_num = min(total_batches, math.ceil(done / EMBEDDING_BATCH_SIZE))
            progress_bar.progress(
                pct,
                text=f"Embedding chunks: {done}/{total} (batch {batch_num}/{total_batches})",
            )

        retriever = VectorRetriever.from_processed_document(
            document=processed,
            embedding_service=embedding_service,
            batch_size=EMBEDDING_BATCH_SIZE,
            progress_callback=on_batch_progress,
        )
        progress_bar.progress(100, text=f"Indexed {total_chunks} chunks successfully.")
    except (PDFValidationError, EmptyDocumentError, PDFProcessingError, DocumentError) as exc:
        st.session_state.processed_doc = None
        st.session_state.retriever = None
        st.session_state.doc_hash = None
        st.session_state.last_failed_hash = candidate_hash or None
        st.session_state.messages = []
        st.session_state.doc_error = str(exc)
        return
    except WindowsPagingFileError as exc:
        st.session_state.processed_doc = None
        st.session_state.retriever = None
        st.session_state.doc_hash = None
        st.session_state.last_failed_hash = candidate_hash or None
        st.session_state.messages = []
        st.session_state.doc_error = str(exc)
        return
    except (OSError, MemoryError) as exc:
        st.session_state.processed_doc = None
        st.session_state.retriever = None
        st.session_state.doc_hash = None
        st.session_state.last_failed_hash = candidate_hash or None
        st.session_state.messages = []
        if is_paging_file_error(exc):
            st.session_state.doc_error = format_paging_file_error("PDF indexing")
        else:
            st.session_state.doc_error = f"System/memory error while indexing the PDF: {exc}"
        return
    except Exception as exc:
        st.session_state.processed_doc = None
        st.session_state.retriever = None
        st.session_state.doc_hash = None
        st.session_state.last_failed_hash = candidate_hash or None
        st.session_state.messages = []
        if is_paging_file_error(exc):
            st.session_state.doc_error = format_paging_file_error("PDF indexing")
        else:
            st.session_state.doc_error = f"Unexpected error while indexing the PDF: {exc}"
        return
    finally:
        status_slot.empty()
        progress_slot.empty()

    st.session_state.processed_doc = processed
    st.session_state.retriever = retriever
    st.session_state.doc_hash = processed.metadata.file_hash
    st.session_state.last_failed_hash = None
    st.session_state.messages = []


def render_document_card(doc: ProcessedDocument) -> None:
    """Render concise uploaded PDF statistics inside the sidebar."""
    meta = doc.metadata
    escaped_name = html.escape(meta.filename)
    st.markdown(
        f"""
        <div class="dm-doc-card">
            <div class="dm-doc-name">📄 {escaped_name}</div>
            <div class="dm-stat-grid">
                <div class="dm-stat-item">
                    <div class="dm-stat-label">Pages</div>
                    <div class="dm-stat-value">{meta.pages_with_text}/{meta.total_pages}</div>
                </div>
                <div class="dm-stat-item">
                    <div class="dm-stat-label">Chunks</div>
                    <div class="dm-stat-value">{meta.total_chunks}</div>
                </div>
                <div class="dm-stat-item">
                    <div class="dm-stat-label">Words</div>
                    <div class="dm-stat-value">{meta.total_words:,}</div>
                </div>
                <div class="dm-stat-item">
                    <div class="dm-stat-label">Size</div>
                    <div class="dm-stat-value">{format_file_size(meta.file_size_bytes)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_message(message: dict[str, Any]) -> None:
    """Render a single user or assistant chat bubble with optional source references."""
    role = message.get("role", "assistant")
    content = str(message.get("content", ""))
    sources = message.get("sources") or []
    is_conversational = bool(message.get("is_conversational", False))
    is_not_found = not is_conversational and (
        message.get("found_in_document") is False or content.strip() == NOT_FOUND_MESSAGE
    )
    is_error = bool(message.get("is_error", False))

    if role == "user":
        with st.chat_message("user", avatar="👤"):
            safe_text = html.escape(content).replace("\n", "<br>")
            st.markdown(f'<div class="dm-bubble-user">{safe_text}</div>', unsafe_allow_html=True)
        return

    with st.chat_message("assistant", avatar="✨"):
        if is_error:
            st.error(content)
            return

        safe_text = html.escape(content).replace("\n", "<br>")
        bubble_cls = "dm-bubble-ai dm-bubble-missing" if is_not_found else "dm-bubble-ai"
        st.markdown(f'<div class="{bubble_cls}">{safe_text}</div>', unsafe_allow_html=True)

        if sources:
            badges = "".join(
                f'<span class="dm-page-badge">Page {src["page_number"]}</span>'
                for src in sources
            )
            st.markdown(
                f'<div class="dm-source-row"><span class="dm-source-label">Sources:</span>{badges}</div>',
                unsafe_allow_html=True,
            )

            with st.expander("View retrieved excerpts & similarity scores", expanded=False):
                for src in sources:
                    for excerpt in src.get("excerpts", []):
                        escaped_excerpt = html.escape(excerpt["text"]).replace("\n", "<br>")
                        st.markdown(
                            f"""
                            <div class="dm-excerpt-box">
                                <div class="dm-excerpt-meta">
                                    Page {src["page_number"]} · Chunk {html.escape(excerpt["chunk_id"])} · Cosine similarity: {excerpt["score"]:.3f}
                                </div>
                                <div>{escaped_excerpt}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


def render_onboarding() -> None:
    """Display the welcome empty-state panel before a document is uploaded."""
    st.markdown(
        """
        <div class="dm-onboarding">
            <h3 style="margin:0 0 0.4rem 0;">Upload a PDF to start asking grounded questions</h3>
            <p style="opacity:0.78; max-width:560px; margin:0 auto; font-size:0.94rem;">
                DocuMind AI retrieves the exact passages relevant to your question and answers strictly from your document with page-level citations.
            </p>
            <div class="dm-steps">
                <div class="dm-step">
                    <div class="dm-step-num">Step 1</div>
                    <div class="dm-step-title">Upload & Validate</div>
                    <p class="dm-step-desc">Drop any text-based PDF in the sidebar (type, signature, and size checked).</p>
                </div>
                <div class="dm-step">
                    <div class="dm-step-num">Step 2</div>
                    <div class="dm-step-title">Semantic Retrieval</div>
                    <p class="dm-step-desc">Chunks are embedded with all-MiniLM-L6-v2 and ranked via NumPy cosine similarity.</p>
                </div>
                <div class="dm-step">
                    <div class="dm-step-num">Step 3</div>
                    <div class="dm-step-title">Grounded Answers</div>
                    <p class="dm-step-desc">Gemini answers strictly from retrieved excerpts with verified page references.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    init_session_state()

    api_key_ready = bool(get_gemini_api_key())
    gemini_service = GeminiService(model_name=GEMINI_MODEL)

    # Sidebar controls
    with st.sidebar:
        st.markdown(f"## 📄 {APP_NAME}")
        st.caption("Strict RAG · Zero unsupported claims")
        st.divider()

        st.markdown("### Upload Document")
        uploaded_file = st.file_uploader(
            f"Choose a PDF file (max {MAX_FILE_SIZE_MB} MB)",
            type=["pdf"],
            accept_multiple_files=False,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Only text-based PDFs are supported. Scanned image-only PDFs require OCR.",
        )

        if uploaded_file is not None:
            index_uploaded_file(uploaded_file)

        if st.session_state.doc_error:
            st.error(st.session_state.doc_error)
            if uploaded_file is not None and st.session_state.last_failed_hash is not None:
                if st.button("↻ Retry Indexing", use_container_width=True):
                    index_uploaded_file(uploaded_file, force=True)
                    st.rerun()

        processed_doc: ProcessedDocument | None = st.session_state.processed_doc
        if processed_doc is not None:
            render_document_card(processed_doc)

            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    reset_chat()
                    st.rerun()
            with col2:
                if st.button("🔄 New PDF", use_container_width=True):
                    reset_document()
                    st.rerun()

        st.divider()
        with st.expander("⚙️ Retrieval Settings", expanded=False):
            top_k = st.slider(
                "Top-K chunks",
                min_value=1,
                max_value=8,
                value=TOP_K,
                help="Maximum number of relevant document chunks sent to Gemini.",
            )
            min_score = st.slider(
                "Min cosine similarity",
                min_value=0.05,
                max_value=0.75,
                value=float(SIMILARITY_THRESHOLD),
                step=0.05,
                help="Chunks below this similarity score are ignored to reject irrelevant questions.",
            )

        st.divider()
        st.markdown("### System Status")
        status_label = "Configured" if api_key_ready else "Missing Key"
        status_icon = "🟢" if api_key_ready else "🟡"
        st.markdown(
            f"""
            <div class="dm-sidebar-note">
                <div><strong>Gemini API:</strong> {status_icon} {status_label}</div>
                <div><strong>LLM Model:</strong> <code>{html.escape(GEMINI_MODEL)}</code></div>
                <div><strong>Embeddings:</strong> <code>{html.escape(EMBEDDING_MODEL_NAME)}</code></div>
                <div><strong>Compute:</strong> {html.escape(EMBEDDING_DEVICE.upper())} · batch={EMBEDDING_BATCH_SIZE} · float32</div>
                <div><strong>Chunking:</strong> {CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Header banner
    pill_class = "dm-status-pill dm-status-ok" if api_key_ready else "dm-status-pill dm-status-warn"
    pill_text = "● Ready · Grounded Mode" if api_key_ready else "● API Key Missing"
    st.markdown(
        f"""
        <div class="dm-hero">
            <div class="dm-hero-row">
                <div>
                    <h1 class="dm-title">{html.escape(APP_NAME)}</h1>
                    <p class="dm-subtitle">{html.escape(APP_TAGLINE)}</p>
                </div>
                <span class="{pill_class}">{pill_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_key_ready:
        st.warning(
            "**GEMINI_API_KEY is not set.** Copy `.env.example` to `.env`, add your Gemini API key, "
            "and restart the app. You can still upload a PDF and inspect document indexing right now."
        )

    # Main content area
    retriever: VectorRetriever | None = st.session_state.retriever
    if processed_doc is None or retriever is None:
        render_onboarding()
        return

    if not st.session_state.messages:
        st.info(
            f"**{processed_doc.metadata.filename}** is indexed "
            f"({processed_doc.metadata.total_chunks} chunks across "
            f"{processed_doc.metadata.pages_with_text} page(s)). Ask a question below!"
        )

    # Render conversation history
    for message in st.session_state.messages:
        render_message(message)

    # Handle new user prompt
    prompt = st.chat_input(f"Ask a question about {processed_doc.metadata.filename}...")
    if not prompt:
        return

    user_message = {"role": "user", "content": prompt.strip()}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    # Build prior history (excluding the just-appended user turn, errors, and small talk).
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
        if not m.get("is_error") and not m.get("is_conversational")
    ]

    conversational_reply = get_conversational_response(prompt)
    if conversational_reply is not None:
        assistant_message = {
            "role": "assistant",
            "content": conversational_reply,
            "sources": [],
            "found_in_document": True,
            "is_conversational": True,
            "is_error": False,
        }
        st.session_state.messages.append(assistant_message)
        render_message(assistant_message)
        return

    try:
        with st.spinner("Searching document and generating grounded answer..."):
            if is_document_overview_query(prompt):
                overview_k = min(max(top_k, 6), len(retriever.chunks))
                retrieval_results = retriever.retrieve_overview_chunks(
                    query=prompt,
                    max_chunks=overview_k,
                )
            else:
                retrieval_results = retriever.retrieve(
                    query=prompt,
                    top_k=top_k,
                    min_score=min_score,
                )

            if not retrieval_results:
                assistant_message = {
                    "role": "assistant",
                    "content": NOT_FOUND_MESSAGE,
                    "sources": [],
                    "found_in_document": False,
                    "is_error": False,
                }
            else:
                response = gemini_service.generate_answer(
                    question=prompt,
                    retrieval_results=retrieval_results,
                    chat_history=prior_history,
                )
                assistant_message = {
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                    "found_in_document": response.found_in_document,
                    "is_error": False,
                }
    except WindowsPagingFileError as exc:
        assistant_message = {
            "role": "assistant",
            "content": str(exc),
            "sources": [],
            "found_in_document": False,
            "is_error": True,
        }
    except GeminiServiceError as exc:
        assistant_message = {
            "role": "assistant",
            "content": str(exc),
            "sources": [],
            "found_in_document": False,
            "is_error": True,
        }
    except Exception as exc:
        error_text = (
            format_paging_file_error("embedding your question")
            if is_paging_file_error(exc)
            else f"An unexpected error occurred while answering your question: {exc}"
        )
        assistant_message = {
            "role": "assistant",
            "content": error_text,
            "sources": [],
            "found_in_document": False,
            "is_error": True,
        }

    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)


if __name__ == "__main__":
    main()
