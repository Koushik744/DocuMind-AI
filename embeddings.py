"""Semantic embedding generation using Sentence Transformers (optimized for Windows CPU)."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import nullcontext
from typing import Callable, ContextManager, Protocol, Sequence

import numpy as np

from config import EMBEDDING_BATCH_SIZE, EMBEDDING_DEVICE, EMBEDDING_MODEL_NAME

ProgressCallback = Callable[[int, int], None]

_WINDOWS_PAGING_ERROR_CODE = 1455
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], "EncoderProtocol"] = {}


class WindowsPagingFileError(RuntimeError):
    """Raised when Windows fails to commit virtual memory (OS error 1455)."""


class EncoderProtocol(Protocol):
    """Minimal protocol implemented by SentenceTransformer and test doubles."""

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        ...


def is_paging_file_error(exc: BaseException) -> bool:
    """Return True if an exception (or its cause chain) indicates Windows OS error 1455."""
    visited: set[int] = set()
    current: BaseException | None = exc

    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if getattr(current, "winerror", None) == _WINDOWS_PAGING_ERROR_CODE:
            return True
        message = str(current).lower()
        if "paging file is too small" in message or "os error 1455" in message or "winerror 1455" in message:
            return True
        current = current.__cause__ or current.__context__

    return False


def format_paging_file_error(stage: str = "PDF indexing") -> str:
    """Return a clear, actionable message explaining Windows OS error 1455."""
    return (
        f"Windows memory commit error (OS error 1455: paging file too small) occurred during {stage}. "
        "Even with 32 GB+ of physical RAM, PyTorch and Sentence Transformers reserve virtual commit memory "
        "on Windows, which fails if the paging file is disabled or capped too low.\n\n"
        "How to fix this:\n"
        "1. Open **Settings → System → About → Advanced system settings → Performance Settings → "
        "Advanced → Virtual memory → Change**.\n"
        "2. Enable **Automatically manage paging file size for all drives** (or set a custom size such as "
        "8192–16384 MB) and restart Windows.\n"
        "3. Close unused memory-heavy apps or duplicate Python/Streamlit processes, then click **Retry Indexing**."
    )


def _inference_context() -> ContextManager[object]:
    """Use torch.inference_mode() without eagerly importing torch during unit tests."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "inference_mode"):
        return torch_mod.inference_mode()
    return nullcontext()


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 1D vector or 2D row matrix in float32 without division by zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / np.float32(norm))

    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, np.float32(1.0), norms)
        return (arr / safe_norms).astype(np.float32, copy=False)

    raise ValueError(f"Expected 1D or 2D array for normalization, got shape {arr.shape}.")


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
    device: str = EMBEDDING_DEVICE,
) -> EncoderProtocol:
    """Lazily load and cache SentenceTransformer once per (model_name, device) on CPU."""
    cache_key = (model_name, device)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        # Prevent Rust tokenizer thread pools from reserving excess Windows virtual commit memory.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            if is_paging_file_error(exc):
                raise WindowsPagingFileError(
                    format_paging_file_error("loading the embedding model")
                ) from exc
            raise

        _MODEL_CACHE[cache_key] = model
        return model


def clear_model_cache() -> None:
    """Clear the process-level embedding model cache (primarily for tests)."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


class EmbeddingService:
    """Generates normalized float32 semantic embeddings in memory-friendly CPU batches."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        model: EncoderProtocol | None = None,
        device: str = EMBEDDING_DEVICE,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self._model: EncoderProtocol | None = model

    @property
    def model(self) -> EncoderProtocol:
        """Lazily initialize the underlying embedding model when first needed."""
        if self._model is None:
            self._model = load_embedding_model(self.model_name, device=self.device)
        return self._model

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        normalize: bool = True,
        progress_callback: ProgressCallback | None = None,
    ) -> np.ndarray:
        """Embed text chunks in small CPU batches into a pre-allocated float32 matrix."""
        text_list = [str(t) for t in texts]
        total = len(text_list)
        if total == 0:
            return np.empty((0, 0), dtype=np.float32)

        effective_batch_size = max(1, int(batch_size if batch_size is not None else self.batch_size))
        output: np.ndarray | None = None
        encoder = self.model

        try:
            with _inference_context():
                for start in range(0, total, effective_batch_size):
                    end = min(start + effective_batch_size, total)
                    batch_texts = text_list[start:end]

                    batch_embeddings = encoder.encode(
                        batch_texts,
                        batch_size=effective_batch_size,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        normalize_embeddings=False,
                    )
                    batch_matrix = np.asarray(batch_embeddings, dtype=np.float32)
                    if batch_matrix.ndim == 1:
                        batch_matrix = batch_matrix.reshape(1, -1)

                    if normalize:
                        batch_matrix = l2_normalize(batch_matrix)

                    if output is None:
                        output = np.empty((total, batch_matrix.shape[1]), dtype=np.float32)

                    output[start:end] = batch_matrix

                    if progress_callback is not None:
                        progress_callback(end, total)
        except WindowsPagingFileError:
            raise
        except Exception as exc:
            if is_paging_file_error(exc):
                raise WindowsPagingFileError(
                    format_paging_file_error("generating document chunk embeddings")
                ) from exc
            raise

        return output if output is not None else np.empty((0, 0), dtype=np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Embed a single user question into a 1D float32 NumPy vector."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty.")

        encoder = self.model
        try:
            with _inference_context():
                vector = encoder.encode(
                    [cleaned],
                    batch_size=1,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    normalize_embeddings=False,
                )
        except WindowsPagingFileError:
            raise
        except Exception as exc:
            if is_paging_file_error(exc):
                raise WindowsPagingFileError(
                    format_paging_file_error("embedding your question")
                ) from exc
            raise

        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0]

        return l2_normalize(arr) if normalize else arr
