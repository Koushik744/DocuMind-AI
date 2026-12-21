"""Unit tests for PDF validation, PyMuPDF extraction, and chunk creation."""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pdf_processor import (
    EmptyDocumentError,
    PDFProcessingError,
    PDFValidationError,
    PageContent,
    chunk_text,
    clean_text,
    create_chunks,
    extract_pages_from_pdf,
    process_pdf,
    validate_pdf_upload,
)


def make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a valid in-memory PDF containing the specified text per page."""
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            if text:
                rect = pymupdf.Rect(50, 50, 550, 780)
                page.insert_textbox(rect, text, fontsize=11)
        return doc.tobytes()
    finally:
        doc.close()


class TestValidation:
    def test_valid_pdf_passes(self) -> None:
        pdf_bytes = make_pdf_bytes(["Hello DocuMind AI."])
        validate_pdf_upload("sample.pdf", pdf_bytes, content_type="application/pdf")

    def test_rejects_non_pdf_extension(self) -> None:
        with pytest.raises(PDFValidationError, match="Unsupported file type"):
            validate_pdf_upload("notes.txt", b"%PDF-1.4 fake", content_type="text/plain")

    def test_rejects_invalid_mime_type(self) -> None:
        pdf_bytes = make_pdf_bytes(["Valid content."])
        with pytest.raises(PDFValidationError, match="Invalid MIME type"):
            validate_pdf_upload("sample.pdf", pdf_bytes, content_type="image/png")

    def test_rejects_spoofed_pdf_magic_bytes(self) -> None:
        with pytest.raises(PDFValidationError, match="missing %PDF- header"):
            validate_pdf_upload("spoofed.pdf", b"not really a pdf document")

    def test_rejects_empty_file(self) -> None:
        with pytest.raises(PDFValidationError, match="empty"):
            validate_pdf_upload("empty.pdf", b"")

    def test_rejects_oversized_file(self) -> None:
        pdf_bytes = make_pdf_bytes(["Small text."])
        with pytest.raises(PDFValidationError, match="exceeds"):
            validate_pdf_upload("huge.pdf", pdf_bytes, max_size_bytes=10)


class TestExtraction:
    def test_extracts_multipage_text_with_page_numbers(self) -> None:
        pdf_bytes = make_pdf_bytes([
            "Page one covers project architecture and semantic search.",
            "",
            "Page three describes Google Gemini grounded generation.",
        ])
        pages, total_pages = extract_pages_from_pdf(pdf_bytes)

        assert total_pages == 3
        assert len(pages) == 2
        assert pages[0].page_number == 1
        assert "project architecture" in pages[0].text
        assert pages[1].page_number == 3
        assert "grounded generation" in pages[1].text

    def test_empty_pdf_raises_empty_document_error(self) -> None:
        pdf_bytes = make_pdf_bytes(["", "   "])
        with pytest.raises(EmptyDocumentError, match="No extractable text"):
            process_pdf("blank.pdf", pdf_bytes)

    def test_corrupted_pdf_raises_processing_error(self) -> None:
        corrupted = b"%PDF-1.7\nthis is corrupted binary garbage"
        with pytest.raises(PDFProcessingError):
            process_pdf("broken.pdf", corrupted)

    def test_clean_text_fixes_hyphenated_breaks_and_whitespace(self) -> None:
        raw = "Docu-\nment   retrieval\t\tworks.\r\n\r\n\r\nNew paragraph."
        assert clean_text(raw) == "Document retrieval works.\n\nNew paragraph."


class TestChunking:
    def test_chunk_text_creates_overlapping_chunks(self) -> None:
        sentences = [
            f"Sentence number {i} explains a distinct engineering concept in detail."
            for i in range(1, 16)
        ]
        long_text = " ".join(sentences)
        chunks = chunk_text(long_text, chunk_size=220, chunk_overlap=70)

        assert len(chunks) > 2
        # Verify adjacent chunks share overlapping content.
        shared_found = any(
            any(word in chunks[i + 1] for word in chunks[i].split()[-4:])
            for i in range(len(chunks) - 1)
        )
        assert shared_found

    def test_chunk_text_validates_parameters(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_text("Some text", chunk_size=0, chunk_overlap=0)
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("Some text", chunk_size=100, chunk_overlap=100)

    def test_chunk_text_handles_single_oversized_sentence(self) -> None:
        oversized = " ".join([f"token{i}" for i in range(120)])
        chunks = chunk_text(oversized, chunk_size=120, chunk_overlap=30)
        assert len(chunks) > 3
        assert all(len(c) <= 120 for c in chunks)

    def test_create_chunks_preserves_page_metadata(self) -> None:
        pages = [
            PageContent(page_number=1, text="First page introduces DocuMind AI architecture."),
            PageContent(page_number=4, text="Fourth page summarizes testing and security controls."),
        ]
        chunks = create_chunks(pages, source_name="guide.pdf", chunk_size=200, chunk_overlap=40)

        assert len(chunks) == 2
        assert chunks[0].page_number == 1
        assert chunks[0].chunk_index == 0
        assert chunks[0].source_name == "guide.pdf"
        assert chunks[0].word_count == len(chunks[0].text.split())
        assert chunks[0].char_count == len(chunks[0].text)
        assert chunks[1].page_number == 4
        assert chunks[1].chunk_index == 1

    def test_process_pdf_end_to_end(self) -> None:
        pdf_bytes = make_pdf_bytes([
            "DocuMind AI validates PDF uploads before parsing.",
            "Cosine similarity ranks document chunks by relevance.",
        ])
        processed = process_pdf("documind.pdf", pdf_bytes, chunk_size=200, chunk_overlap=40)

        assert processed.metadata.filename == "documind.pdf"
        assert processed.metadata.total_pages == 2
        assert processed.metadata.pages_with_text == 2
        assert processed.metadata.total_chunks == 2
        assert len(processed.metadata.file_hash) == 64
        assert processed.metadata.total_words > 10
