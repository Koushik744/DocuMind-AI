"""Unit and semantic integration tests for embeddings, retrieval, and grounding guardrails."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    NOT_FOUND_MESSAGE,
    _get_streamlit_setting,
    get_gemini_api_key,
)
from embeddings import (
    EmbeddingService,
    WindowsPagingFileError,
    clear_model_cache,
    is_paging_file_error,
    l2_normalize,
    load_embedding_model,
)
from gemini_service import (
    GOODBYE_RESPONSE,
    GREETING_RESPONSE,
    THANKS_RESPONSE,
    GeminiService,
    GeminiServiceError,
    get_conversational_response,
    mask_error_message,
)
from pdf_processor import DocumentChunk, DocumentMetadata, ProcessedDocument
from retriever import (
    RetrievalResult,
    VectorRetriever,
    cosine_similarity,
    extract_source_references,
    format_context,
    is_document_overview_query,
)


class DeterministicMockEncoder:
    """Fast topic-vector encoder for deterministic unit tests."""

    TOPIC_MAP = {
        "refund": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "policy": np.array([0.8, 0.2, 0.0, 0.0], dtype=np.float32),
        "security": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "encryption": np.array([0.0, 0.9, 0.1, 0.0], dtype=np.float32),
        "latency": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "pizza": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        vectors = []
        for text in items:
            lower = text.lower()
            vec = np.zeros((4,), dtype=np.float32)
            for keyword, topic_vec in self.TOPIC_MAP.items():
                if keyword in lower:
                    vec += topic_vec
            vectors.append(vec)
        return np.vstack(vectors)


def sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk("p1_c0", "Customers may request a refund under the 30-day policy.", 1, 0, "handbook.pdf", 55, 9),
        DocumentChunk("p2_c1", "All customer records use AES-256 encryption for security.", 2, 1, "handbook.pdf", 55, 8),
        DocumentChunk("p3_c2", "Median API latency remains below 120 milliseconds.", 3, 2, "handbook.pdf", 50, 7),
    ]


class TestCosineSimilarity:
    def test_cosine_similarity_exact_values(self) -> None:
        query = np.array([1.0, 0.0], dtype=np.float32)
        docs = np.array(
            [
                [1.0, 0.0],   # identical -> 1.0
                [0.0, 1.0],   # orthogonal -> 0.0
                [-1.0, 0.0],  # opposite -> -1.0
                [0.0, 0.0],   # zero vector -> 0.0 (no NaN)
            ],
            dtype=np.float32,
        )
        scores = cosine_similarity(query, docs)
        assert np.allclose(scores, np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32), atol=1e-6)

    def test_cosine_similarity_zero_query_returns_zeros(self) -> None:
        scores = cosine_similarity(np.zeros((3,)), np.ones((2, 3)))
        assert np.allclose(scores, np.zeros((2,)))

    def test_cosine_similarity_rejects_dimension_mismatch(self) -> None:
        with pytest.raises(ValueError, match="dimension mismatch"):
            cosine_similarity(np.ones((3,)), np.ones((2, 4)))

    def test_l2_normalize_handles_zero_rows(self) -> None:
        arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        normalized = l2_normalize(arr)
        assert np.allclose(normalized[0], [0.6, 0.8])
        assert np.allclose(normalized[1], [0.0, 0.0])


class TestRetrieverUnit:
    def setup_method(self) -> None:
        self.service = EmbeddingService(model_name="mock", model=DeterministicMockEncoder())
        self.chunks = sample_chunks()
        self.embeddings = self.service.embed_texts([c.text for c in self.chunks])
        self.retriever = VectorRetriever(self.chunks, self.embeddings, self.service)

    def test_retrieves_most_relevant_chunk_first(self) -> None:
        results = self.retriever.retrieve("What is the refund policy?", top_k=2, min_score=0.3)
        assert len(results) == 1
        assert results[0].chunk.page_number == 1
        assert results[0].score > 0.99

    def test_rejects_irrelevant_question_below_threshold(self) -> None:
        results = self.retriever.retrieve("Where can I buy pizza?", top_k=3, min_score=0.25)
        assert results == []

    def test_handles_blank_query_and_empty_index(self) -> None:
        assert self.retriever.retrieve("   ") == []
        empty_retriever = VectorRetriever([], np.empty((0, 4), dtype=np.float32), self.service)
        assert empty_retriever.retrieve("refund") == []

    def test_format_context_and_source_extraction_no_fake_citations(self) -> None:
        results = self.retriever.retrieve("Tell me about encryption security", top_k=2, min_score=0.3)
        context = format_context(results)
        sources = extract_source_references(results)

        assert "Page 2" in context
        assert len(sources) == 1
        assert sources[0]["page_number"] == 2
        assert sources[0]["chunk_count"] == 1
        assert sources[0]["excerpts"][0]["chunk_id"] == "p2_c1"


class TestGeminiGuardrails:
    def test_model_setting_prefers_environment_then_streamlit_secret(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_MODEL", "environment-model")
        monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={"GEMINI_MODEL": "cloud-model"}))
        assert _get_streamlit_setting("GEMINI_MODEL", "default-model") == "environment-model"

        monkeypatch.setenv("GEMINI_MODEL", "")
        assert _get_streamlit_setting("GEMINI_MODEL", "default-model") == "cloud-model"

        monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={}))
        assert _get_streamlit_setting("GEMINI_MODEL", "default-model") == "default-model"

    def test_reads_streamlit_secret_after_environment_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(secrets={"GEMINI_API_KEY": "cloud-key"}))

        assert get_gemini_api_key() == "cloud-key"

        monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
        assert get_gemini_api_key() == "environment-key"

    def test_short_circuits_on_empty_retrieval_without_calling_api(self) -> None:
        class FailIfCalledClient:
            class models:
                @staticmethod
                def generate_content(**kwargs):
                    raise AssertionError("Gemini API should not be called for empty retrieval!")

        service = GeminiService(api_key="test-key", client=FailIfCalledClient())
        response = service.generate_answer("What is the weather on Mars?", retrieval_results=[])

        assert response.answer == NOT_FOUND_MESSAGE
        assert response.sources == []
        assert response.found_in_document is False

    def test_missing_api_key_raises_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        service = GeminiService(api_key="")
        chunk = sample_chunks()[0]
        with pytest.raises(GeminiServiceError, match="GEMINI_API_KEY is not configured"):
            service.generate_answer("refund?", [RetrievalResult(chunk=chunk, score=0.9)])

    def test_strips_citations_when_model_replies_not_found(self) -> None:
        class NotFoundClient:
            class models:
                @staticmethod
                def generate_content(**kwargs):
                    return SimpleNamespace(text=NOT_FOUND_MESSAGE)

        service = GeminiService(api_key="test-key", client=NotFoundClient())
        chunk = sample_chunks()[0]
        response = service.generate_answer("Who is the CEO?", [RetrievalResult(chunk=chunk, score=0.5)])

        assert response.answer == NOT_FOUND_MESSAGE
        assert response.sources == []
        assert response.found_in_document is False

    def test_returns_grounded_answer_with_real_page_sources(self) -> None:
        class GroundedClient:
            class models:
                @staticmethod
                def generate_content(**kwargs):
                    return SimpleNamespace(text="Customers may request a refund within 30 days (Page 1).")

        service = GeminiService(api_key="test-key", client=GroundedClient())
        chunk = sample_chunks()[0]
        response = service.generate_answer("What is the refund window?", [RetrievalResult(chunk=chunk, score=0.88)])

        assert "30 days" in response.answer
        assert response.found_in_document is True
        assert [s["page_number"] for s in response.sources] == [1]

    def test_mask_error_message_redacts_api_key(self) -> None:
        secret = "AIzaSyFakeSecretValue12345"
        sanitized = mask_error_message(f"Request failed with key={secret}", secret)
        assert secret not in sanitized
        assert "[REDACTED]" in sanitized


class TestWindowsMemoryOptimizations:
    def test_defaults_use_cpu_and_batch_size_8(self) -> None:
        assert EMBEDDING_DEVICE == "cpu"
        assert EMBEDDING_BATCH_SIZE == 8

    def test_load_embedding_model_loads_once_on_cpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[str, str]] = []

        class FakeSentenceTransformer:
            def __init__(self, model_name: str, device: str = "cpu") -> None:
                calls.append((model_name, device))

        fake_module = SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
        clear_model_cache()
        try:
            first = load_embedding_model("fake-minilm", device="cpu")
            second = load_embedding_model("fake-minilm", device="cpu")
            assert first is second
            assert calls == [("fake-minilm", "cpu")]
        finally:
            clear_model_cache()

    def test_embed_texts_uses_batches_of_8_float32_and_reports_progress(self) -> None:
        seen_batches: list[tuple[int, int]] = []

        class BatchTrackingEncoder:
            def encode(
                self,
                sentences: list[str] | str,
                batch_size: int = 8,
                convert_to_numpy: bool = True,
                show_progress_bar: bool = False,
                normalize_embeddings: bool = False,
            ) -> np.ndarray:
                items = list(sentences)
                seen_batches.append((len(items), batch_size))
                return np.ones((len(items), 6), dtype=np.float64)

        service = EmbeddingService(model_name="mock", model=BatchTrackingEncoder(), batch_size=8)
        progress_updates: list[tuple[int, int]] = []
        texts = [f"chunk {i}" for i in range(20)]

        matrix = service.embed_texts(
            texts,
            normalize=True,
            progress_callback=lambda done, total: progress_updates.append((done, total)),
        )

        assert matrix.shape == (20, 6)
        assert matrix.dtype == np.float32
        assert seen_batches == [(8, 8), (8, 8), (4, 8)]
        assert progress_updates == [(8, 20), (16, 20), (20, 20)]

    def test_from_processed_document_forwards_batch_progress(self) -> None:
        chunks = [
            DocumentChunk(f"p1_c{i}", f"refund policy item {i}", 1, i, "doc.pdf", 21, 4)
            for i in range(10)
        ]
        meta = DocumentMetadata("doc.pdf", 1000, 1, 1, 10, 40, "a" * 64)
        processed = ProcessedDocument(meta, [], chunks)
        service = EmbeddingService(model_name="mock", model=DeterministicMockEncoder(), batch_size=8)
        updates: list[tuple[int, int]] = []

        retriever = VectorRetriever.from_processed_document(
            processed,
            service,
            progress_callback=lambda done, total: updates.append((done, total)),
        )

        assert retriever.embeddings.dtype == np.float32
        assert retriever.embeddings.shape == (10, 4)
        assert updates == [(8, 10), (10, 10)]

    def test_os_error_1455_is_detected_and_wrapped_gracefully(self) -> None:
        paging_err = OSError("The paging file is too small for this operation to complete.")
        paging_err.winerror = 1455
        assert is_paging_file_error(paging_err) is True

        wrapped = RuntimeError("torch failed")
        wrapped.__cause__ = paging_err
        assert is_paging_file_error(wrapped) is True
        assert is_paging_file_error(ValueError("unrelated error")) is False

        class PagingErrorEncoder:
            def encode(self, *args, **kwargs):
                err = OSError("The paging file is too small for this operation to complete.")
                err.winerror = 1455
                raise err

        service = EmbeddingService(model_name="mock", model=PagingErrorEncoder(), batch_size=8)
        with pytest.raises(WindowsPagingFileError, match="OS error 1455"):
            service.embed_texts(["sample chunk"])

        with pytest.raises(WindowsPagingFileError, match="OS error 1455"):
            service.embed_query("sample question")


class TestConversationalHandling:
    @pytest.mark.parametrize(
        "text",
        ["hi", "hii", "Hii!", "hello", "Hello...", "hey", "Hey!", "good morning", "Good Afternoon!", "good evening"],
    )
    def test_detects_simple_greetings(self, text: str) -> None:
        assert get_conversational_response(text) == GREETING_RESPONSE

    @pytest.mark.parametrize("text", ["thanks", "Thanks!", "thank you", "Thank you."])
    def test_detects_thanks(self, text: str) -> None:
        assert get_conversational_response(text) == THANKS_RESPONSE

    @pytest.mark.parametrize("text", ["bye", "Bye!", "goodbye", "Goodbye."])
    def test_detects_goodbye(self, text: str) -> None:
        assert get_conversational_response(text) == GOODBYE_RESPONSE

    @pytest.mark.parametrize(
        "text",
        [
            "hi, what is the refund policy?",
            "hello explain page 2",
            "thanks, what about the deadline?",
            "good morning can you summarize this PDF?",
            "bye-law definition",
            "tell me more",
            "what about it?",
            "details?",
            "",
        ],
    )
    def test_never_bypasses_retrieval_for_factual_or_ambiguous_queries(self, text: str) -> None:
        assert get_conversational_response(text) is None

    def test_ambiguous_question_uses_retrieval_and_rejects_low_similarity(self) -> None:
        service = EmbeddingService(model_name="mock", model=DeterministicMockEncoder())
        chunks = sample_chunks()
        embeddings = service.embed_texts([c.text for c in chunks])
        retriever = VectorRetriever(chunks, embeddings, service)

        ambiguous_query = "What about that thing?"
        assert get_conversational_response(ambiguous_query) is None
        results = retriever.retrieve(ambiguous_query, top_k=2, min_score=0.25)
        assert results == []

        gemini = GeminiService(api_key="test-key")
        response = gemini.generate_answer(ambiguous_query, results)
        assert response.answer == NOT_FOUND_MESSAGE
        assert response.sources == []
        assert response.found_in_document is False


class TestDocumentOverviewQueries:
    @pytest.mark.parametrize(
        "query",
        [
            "what is there in document",
            "what is in the pdf?",
            "what information is in this document",
            "What is this document about?",
            "what does this file contain?",
            "summarize this PDF",
            "give me an overview of the document",
            "summary",
            "tell me about this document",
            "main topics in the pdf",
        ],
    )
    def test_detects_overview_queries(self, query: str) -> None:
        assert is_document_overview_query(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "what is the refund policy in this document?",
            "what is information",
            "what is the recipe for lasagna?",
            "who is the CEO?",
            "eligibility criteria for internships",
            "",
        ],
    )
    def test_does_not_classify_specific_or_unrelated_queries_as_overview(self, query: str) -> None:
        assert is_document_overview_query(query) is False

    def test_retrieve_overview_chunks_spans_document_and_uses_real_scores(self) -> None:
        service = EmbeddingService(model_name="mock", model=DeterministicMockEncoder())
        chunks = [
            DocumentChunk(f"p{i}_c{i-1}", f"Page {i} refund policy and security detail.", i, i - 1, "doc.pdf", 40, 7)
            for i in range(1, 10)
        ]
        embeddings = service.embed_texts([c.text for c in chunks])
        retriever = VectorRetriever(chunks, embeddings, service)

        results = retriever.retrieve_overview_chunks(query="what is there in document", max_chunks=4)
        assert len(results) == 4
        assert results[0].chunk.page_number == 1
        assert results[-1].chunk.page_number == 9
        assert all(-1.0 <= r.score <= 1.0 for r in results)


class TestSemanticRetrievalIntegration:
    """Real end-to-end semantic test using SentenceTransformer('all-MiniLM-L6-v2')."""

    def test_real_embedding_model_ranks_relevant_and_filters_irrelevant(self) -> None:
        service = EmbeddingService(model_name="all-MiniLM-L6-v2")
        chunks = [
            DocumentChunk(
                "p1_c0",
                "Employees receive 24 days of paid annual leave and may carry over up to 5 unused days.",
                1,
                0,
                "policy.pdf",
                87,
                16,
            ),
            DocumentChunk(
                "p2_c1",
                "Production databases are backed up every 6 hours to encrypted regional storage.",
                2,
                1,
                "policy.pdf",
                80,
                12,
            ),
        ]
        embeddings = service.embed_texts([c.text for c in chunks], normalize=True)
        retriever = VectorRetriever(chunks, embeddings, service)

        relevant = retriever.retrieve("How many vacation days do workers get each year?", top_k=2, min_score=0.30)
        assert relevant
        assert relevant[0].chunk.page_number == 1

        irrelevant = retriever.retrieve("What is the best recipe for chocolate chip cookies?", top_k=2, min_score=0.30)
        assert irrelevant == []
