"""NumPy cosine similarity search and grounded context formatting."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

import numpy as np

from config import EMBEDDING_BATCH_SIZE, SIMILARITY_THRESHOLD, TOP_K
from embeddings import EmbeddingService, ProgressCallback
from pdf_processor import DocumentChunk, ProcessedDocument


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved document chunk paired with its cosine similarity score."""

    chunk: DocumentChunk
    score: float


def cosine_similarity(query_vector: np.ndarray, document_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and a 2D matrix of chunk vectors.

    Zero-norm vectors gracefully yield a similarity score of 0.0 instead of NaN.
    """
    query = np.asarray(query_vector, dtype=np.float32)
    docs = np.asarray(document_matrix, dtype=np.float32)

    if query.ndim != 1:
        raise ValueError(f"query_vector must be 1D, got shape {query.shape}.")
    if docs.ndim != 2:
        raise ValueError(f"document_matrix must be 2D, got shape {docs.shape}.")
    if docs.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    if docs.shape[1] != query.shape[0]:
        raise ValueError(
            f"Embedding dimension mismatch: query has dim {query.shape[0]}, "
            f"documents have dim {docs.shape[1]}."
        )

    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        return np.zeros((docs.shape[0],), dtype=np.float32)

    doc_norms = np.linalg.norm(docs, axis=1)
    dot_products = docs @ query

    denominators = doc_norms * query_norm
    similarities = np.zeros((docs.shape[0],), dtype=np.float32)
    valid_mask = denominators > 0.0
    similarities[valid_mask] = dot_products[valid_mask] / denominators[valid_mask]

    return np.clip(similarities, -1.0, 1.0)


_DOC_NOUN = r"(?:the\s+|this\s+|my\s+|uploaded\s+)?(?:document|doc|pdf|file|report|paper|handbook|guide|notes?)"

_OVERVIEW_PATTERNS = (
    re.compile(rf"^what(?:'s|\s+is|\s+are)?\s+(?:there\s+)?in\s+{_DOC_NOUN}$"),
    re.compile(rf"^what\s+information\s+is\s+(?:there\s+|available\s+|present\s+)?in\s+{_DOC_NOUN}$"),
    re.compile(rf"^what\s+is\s+{_DOC_NOUN}\s+about$"),
    re.compile(rf"^what\s+does\s+{_DOC_NOUN}\s+(?:contain|cover|include|say|talk\s+about|describe|discuss|have)$"),
    re.compile(rf"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:summarize|summarise|explain|describe|outline|overview|list)\s+(?:what\s+is\s+in\s+|the\s+contents?\s+of\s+|the\s+main\s+topics?\s+(?:of|in)\s+|all\s+topics?\s+in\s+)?{_DOC_NOUN}$"),
    re.compile(rf"^(?:please\s+)?(?:give|provide|share)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:brief\s+|short\s+|quick\s+)?(?:summary|overview|outline)\s+(?:of\s+{_DOC_NOUN})?$"),
    re.compile(rf"^(?:summary|overview|outline|tl;?dr)(?:\s+of\s+{_DOC_NOUN})?$"),
    re.compile(rf"^(?:tell|show)\s+me\s+(?:about\s+{_DOC_NOUN}|what(?:'s|\s+is)\s+in\s+{_DOC_NOUN})$"),
    re.compile(rf"^(?:main\s+)?(?:topics?|contents?|key\s+points?|highlights?)\s+(?:in|of)\s+{_DOC_NOUN}$"),
)


def is_document_overview_query(query: str) -> bool:
    """Return True only for broad questions asking for an overview/summary of the uploaded PDF.

    Specific factual queries (e.g., 'what is the refund policy in this document?')
    return False so they always go through cosine similarity retrieval.
    """
    cleaned = (query or "").strip().lower()
    if not cleaned:
        return False

    normalized = re.sub(r"^[\s!.,?~]+|[\s!.,?~]+$", "", cleaned)
    normalized = re.sub(r"\s+", " ", normalized)

    return any(pattern.fullmatch(normalized) for pattern in _OVERVIEW_PATTERNS)


class VectorRetriever:
    """In-memory semantic retriever backed by NumPy cosine similarity."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
        embedding_service: EmbeddingService,
    ) -> None:
        self.chunks: list[DocumentChunk] = list(chunks)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.embedding_service = embedding_service

        if self.chunks and self.embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2D NumPy array when chunks are provided.")
        if len(self.chunks) != (self.embeddings.shape[0] if self.embeddings.ndim == 2 else 0):
            raise ValueError(
                f"Chunk count ({len(self.chunks)}) does not match embedding count "
                f"({self.embeddings.shape[0] if self.embeddings.ndim == 2 else 0})."
            )

    @classmethod
    def from_processed_document(
        cls,
        document: ProcessedDocument,
        embedding_service: EmbeddingService,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        progress_callback: ProgressCallback | None = None,
    ) -> "VectorRetriever":
        """Embed all chunks of a ProcessedDocument in batches and return a VectorRetriever."""
        texts = [chunk.text for chunk in document.chunks]
        embeddings = embedding_service.embed_texts(
            texts,
            batch_size=batch_size,
            normalize=True,
            progress_callback=progress_callback,
        )
        return cls(
            chunks=document.chunks,
            embeddings=embeddings,
            embedding_service=embedding_service,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
        min_score: float = SIMILARITY_THRESHOLD,
    ) -> list[RetrievalResult]:
        """Return the top-K most relevant chunks whose cosine score meets min_score."""
        cleaned_query = (query or "").strip()
        if not cleaned_query or not self.chunks or top_k <= 0:
            return []

        query_vector = self.embedding_service.embed_query(cleaned_query, normalize=True)
        scores = cosine_similarity(query_vector, self.embeddings)

        ranked_indices = np.argsort(scores)[::-1]
        results: list[RetrievalResult] = []

        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break
            results.append(RetrievalResult(chunk=self.chunks[int(idx)], score=score))
            if len(results) >= top_k:
                break

        return results

    def retrieve_overview_chunks(
        self,
        query: str | None = None,
        max_chunks: int = 6,
    ) -> list[RetrievalResult]:
        """Select evenly spaced chunks across the document for grounded overview/summary queries.

        Computes real cosine similarity scores when query is provided (never fabricates scores).
        """
        if not self.chunks or max_chunks <= 0:
            return []

        total = len(self.chunks)
        sample_count = min(max_chunks, total)

        if sample_count == total:
            indices = list(range(total))
        elif sample_count == 1:
            indices = [0]
        else:
            raw_indices = np.linspace(0, total - 1, num=sample_count, dtype=int).tolist()
            # Preserve order while deduplicating any repeated indices.
            indices = list(dict.fromkeys(raw_indices))

        scores: np.ndarray | None = None
        cleaned_query = (query or "").strip()
        if cleaned_query:
            query_vector = self.embedding_service.embed_query(cleaned_query, normalize=True)
            scores = cosine_similarity(query_vector, self.embeddings)

        return [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=float(scores[idx]) if scores is not None else 0.0,
            )
            for idx in indices
        ]


def format_context(results: Sequence[RetrievalResult]) -> str:
    """Format retrieved chunks with explicit page labels for grounded LLM prompting."""
    if not results:
        return ""

    blocks: list[str] = []
    for idx, result in enumerate(results, start=1):
        chunk = result.chunk
        blocks.append(
            f"[Excerpt {idx} | Page {chunk.page_number} | Chunk {chunk.chunk_index} | "
            f"Relevance: {result.score:.2f}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def extract_source_references(results: Sequence[RetrievalResult]) -> list[dict]:
    """Build deduplicated, page-level source metadata solely from retrieved chunks."""
    by_page: dict[int, dict] = {}

    for result in results:
        page_num = result.chunk.page_number
        excerpt_preview = result.chunk.text.strip()
        if len(excerpt_preview) > 280:
            excerpt_preview = excerpt_preview[:277].rstrip() + "..."

        entry = by_page.get(page_num)
        if entry is None:
            by_page[page_num] = {
                "page_number": page_num,
                "best_score": round(float(result.score), 4),
                "chunk_count": 1,
                "excerpts": [
                    {
                        "chunk_id": result.chunk.chunk_id,
                        "score": round(float(result.score), 4),
                        "text": result.chunk.text,
                        "preview": excerpt_preview,
                    }
                ],
            }
        else:
            entry["best_score"] = max(entry["best_score"], round(float(result.score), 4))
            entry["chunk_count"] += 1
            entry["excerpts"].append(
                {
                    "chunk_id": result.chunk.chunk_id,
                    "score": round(float(result.score), 4),
                    "text": result.chunk.text,
                    "preview": excerpt_preview,
                }
            )

    return sorted(by_page.values(), key=lambda item: item["page_number"])
