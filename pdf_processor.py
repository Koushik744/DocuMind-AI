"""PDF validation, text extraction (PyMuPDF), and metadata-preserving chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    MIN_CHUNK_CHARS,
    PDF_MAGIC_HEADER,
)


class DocumentError(Exception):
    """Base exception for PDF validation and processing failures."""


class PDFValidationError(DocumentError):
    """Raised when an uploaded file fails type, signature, or size validation."""


class PDFProcessingError(DocumentError):
    """Raised when PyMuPDF cannot open, decrypt, or parse a PDF."""


class EmptyDocumentError(DocumentError):
    """Raised when a PDF contains no extractable text (e.g., blank or scanned PDF)."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text for a single PDF page (1-based page numbering)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """A semantically coherent chunk of text with full source metadata."""

    chunk_id: str
    text: str
    page_number: int
    chunk_index: int
    source_name: str
    char_count: int
    word_count: int


@dataclass(frozen=True)
class DocumentMetadata:
    """Summary metadata for a processed PDF document."""

    filename: str
    file_size_bytes: int
    total_pages: int
    pages_with_text: int
    total_chunks: int
    total_words: int
    file_hash: str


@dataclass(frozen=True)
class ProcessedDocument:
    """Full output of processing an uploaded PDF document."""

    metadata: DocumentMetadata
    pages: list[PageContent]
    chunks: list[DocumentChunk]


def validate_pdf_upload(
    filename: str,
    file_bytes: bytes,
    content_type: str | None = None,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> None:
    """Validate uploaded PDF extension, MIME type, size limits, and magic bytes."""
    clean_name = (filename or "").strip()
    if not clean_name:
        raise PDFValidationError("Missing filename. Please upload a valid PDF file.")

    suffix = Path(clean_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise PDFValidationError(
            f"Unsupported file type '{suffix or 'unknown'}'. Only PDF files (.pdf) are allowed."
        )

    if content_type:
        normalized_mime = content_type.split(";", maxsplit=1)[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_MIME_TYPES:
            raise PDFValidationError(
                f"Invalid MIME type '{normalized_mime}'. Please upload a valid PDF document."
            )

    if not file_bytes:
        raise PDFValidationError("The uploaded file is empty (0 bytes).")

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise PDFValidationError(
            f"File size ({actual_mb:.1f} MB) exceeds the maximum allowed limit of {max_mb:.0f} MB."
        )

    # Check the PDF signature anywhere in the first 1024 bytes per PDF specification tolerances.
    if PDF_MAGIC_HEADER not in file_bytes[:1024]:
        raise PDFValidationError(
            "The uploaded file does not appear to be a valid PDF (missing %PDF- header)."
        )


def clean_text(text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph boundaries."""
    if not text:
        return ""

    # Standardize line endings and strip null characters emitted by some PDF generators.
    normalized = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    # Join words split with a hyphen across line breaks (e.g., "docu-\nment" -> "document").
    normalized = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", normalized)

    # Normalize horizontal whitespace per line while preserving blank lines between paragraphs.
    cleaned_lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in normalized.split("\n")]
    normalized = "\n".join(cleaned_lines)

    # Collapse 3+ consecutive newlines down to a single paragraph separator.
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def extract_pages_from_pdf(file_bytes: bytes) -> tuple[list[PageContent], int]:
    """Extract cleaned text from every page of a PDF using PyMuPDF.

    Returns:
        Tuple of (non-empty PageContent list, total page count).
    """
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            "Could not open the PDF file. It may be corrupted or in an unsupported format."
        ) from exc

    try:
        if doc.is_encrypted:
            # Attempt empty password for permission-restricted but unencrypted-view PDFs.
            auth_result = doc.authenticate("")
            if auth_result == 0:
                raise PDFProcessingError(
                    "This PDF is password-protected. Please upload an unlocked PDF."
                )

        total_pages = doc.page_count
        pages: list[PageContent] = []

        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            raw_text = page.get_text("text", sort=True)
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append(PageContent(page_number=page_index + 1, text=cleaned))

        return pages, total_pages
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(
            f"An error occurred while extracting text from the PDF: {exc}"
        ) from exc
    finally:
        doc.close()


def _split_long_unit(unit: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single unit longer than chunk_size on word boundaries with overlap."""
    words = unit.split()
    if not words:
        return []

    pieces: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        if len(word) > chunk_size:
            if current_words:
                pieces.append(" ".join(current_words))
                current_words = []
                current_len = 0
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(word), step):
                segment = word[start : start + chunk_size]
                if segment:
                    pieces.append(segment)
            continue

        added_len = len(word) if not current_words else len(word) + 1
        if current_len + added_len > chunk_size and current_words:
            pieces.append(" ".join(current_words))
            # Retain trailing words whose combined length fits within chunk_overlap.
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                candidate_len = len(prev_word) if not overlap_words else overlap_len + 1 + len(prev_word)
                if candidate_len > chunk_overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len = candidate_len
            current_words = overlap_words
            current_len = overlap_len

        current_words.append(word)
        current_len = len(" ".join(current_words))

    if current_words:
        pieces.append(" ".join(current_words))

    return pieces


def _split_into_semantic_units(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Break text into paragraphs, falling back to sentences and words for oversized blocks."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []

    for paragraph in paragraphs:
        # Collapse single line breaks inside a paragraph so embeddings read smooth prose.
        compact_paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        if len(compact_paragraph) <= chunk_size:
            units.append(compact_paragraph)
            continue

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", compact_paragraph) if s.strip()]
        for sentence in sentences:
            if len(sentence) <= chunk_size:
                units.append(sentence)
            else:
                units.extend(_split_long_unit(sentence, chunk_size, chunk_overlap))

    return units


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks while respecting paragraph and sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    units = _split_into_semantic_units(cleaned, chunk_size, chunk_overlap)
    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        separator_len = 1 if current_units else 0
        if current_units and current_len + separator_len + len(unit) > chunk_size:
            chunks.append(" ".join(current_units).strip())

            # Carry over trailing context up to chunk_overlap without exceeding chunk_size.
            allowed_overlap = min(chunk_overlap, max(0, chunk_size - len(unit) - 1))
            overlap_units: list[str] = []
            overlap_len = 0
            if allowed_overlap > 0:
                for prev_unit in reversed(current_units):
                    candidate_len = len(prev_unit) if not overlap_units else overlap_len + 1 + len(prev_unit)
                    if candidate_len > allowed_overlap:
                        break
                    overlap_units.insert(0, prev_unit)
                    overlap_len = candidate_len

                # If a single trailing unit exceeded allowed_overlap, carry a word-aligned tail.
                if not overlap_units and current_units:
                    tail_words = current_units[-1].split()
                    selected: list[str] = []
                    selected_len = 0
                    for word in reversed(tail_words):
                        candidate_len = len(word) if not selected else selected_len + 1 + len(word)
                        if candidate_len > allowed_overlap:
                            break
                        selected.insert(0, word)
                        selected_len = candidate_len
                    if selected:
                        overlap_units = [" ".join(selected)]
                        overlap_len = selected_len

            current_units = overlap_units
            current_len = overlap_len

        current_units.append(unit)
        current_len = len(" ".join(current_units))

    if current_units:
        final_chunk = " ".join(current_units).strip()
        if final_chunk and (not chunks or final_chunk != chunks[-1]):
            chunks.append(final_chunk)

    return chunks


def create_chunks(
    pages: list[PageContent],
    source_name: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
) -> list[DocumentChunk]:
    """Chunk each page individually to preserve exact, trustworthy page citations."""
    all_chunks: list[DocumentChunk] = []
    global_index = 0

    for page in pages:
        raw_chunks = chunk_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        filtered = [c for c in raw_chunks if len(c) >= min_chunk_chars]
        # Keep short meaningful pages (e.g., concise cover or note pages) rather than dropping them.
        if not filtered and raw_chunks:
            filtered = raw_chunks

        for text_chunk in filtered:
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"p{page.page_number}_c{global_index}",
                    text=text_chunk,
                    page_number=page.page_number,
                    chunk_index=global_index,
                    source_name=source_name,
                    char_count=len(text_chunk),
                    word_count=len(text_chunk.split()),
                )
            )
            global_index += 1

    return all_chunks


def process_pdf(
    filename: str,
    file_bytes: bytes,
    content_type: str | None = None,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> ProcessedDocument:
    """Validate, extract, and chunk an uploaded PDF into metadata-rich document chunks."""
    validate_pdf_upload(
        filename=filename,
        file_bytes=file_bytes,
        content_type=content_type,
        max_size_bytes=max_size_bytes,
    )

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    pages, total_pages = extract_pages_from_pdf(file_bytes)

    if total_pages == 0:
        raise EmptyDocumentError("This PDF has 0 pages and contains no readable content.")

    if not pages:
        raise EmptyDocumentError(
            "No extractable text was found in this PDF. It appears to be empty or a scanned "
            "image-only document (OCR is not enabled). Please upload a text-based PDF."
        )

    chunks = create_chunks(
        pages=pages,
        source_name=filename,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise EmptyDocumentError("No usable text chunks could be created from this PDF.")

    total_words = sum(len(page.text.split()) for page in pages)
    metadata = DocumentMetadata(
        filename=filename,
        file_size_bytes=len(file_bytes),
        total_pages=total_pages,
        pages_with_text=len(pages),
        total_chunks=len(chunks),
        total_words=total_words,
        file_hash=file_hash,
    )

    return ProcessedDocument(metadata=metadata, pages=pages, chunks=chunks)
