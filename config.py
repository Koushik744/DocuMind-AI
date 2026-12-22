"""Centralized configuration for DocuMind AI."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

# Load variables from .env without overriding already-exported environment variables.
load_dotenv(dotenv_path=ENV_FILE, override=False)


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


APP_NAME = "DocuMind AI"
APP_TAGLINE = "Grounded Document Question-Answering powered by Semantic Retrieval & Gemini"

# File validation limits
MAX_FILE_SIZE_MB = _get_int_env("MAX_FILE_SIZE_MB", 20)
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = (".pdf",)
ALLOWED_MIME_TYPES = ("application/pdf", "application/x-pdf", "application/octet-stream")
PDF_MAGIC_HEADER = b"%PDF-"

# Text chunking settings (character-based with paragraph/sentence awareness)
CHUNK_SIZE = _get_int_env("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _get_int_env("CHUNK_OVERLAP", 150)
MIN_CHUNK_CHARS = _get_int_env("MIN_CHUNK_CHARS", 15)

# Embedding & retrieval settings
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2"
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu").strip().lower() or "cpu"
EMBEDDING_BATCH_SIZE = max(1, _get_int_env("EMBEDDING_BATCH_SIZE", 8))
TOP_K = _get_int_env("TOP_K", 4)
SIMILARITY_THRESHOLD = _get_float_env("SIMILARITY_THRESHOLD", 0.25)

# Gemini generation settings
def _get_streamlit_setting(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value

    try:
        import streamlit as st

        return str(st.secrets.get(name, default)).strip() or default
    except FileNotFoundError:
        return default


GEMINI_MODEL = _get_streamlit_setting("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TEMPERATURE = _get_float_env("GEMINI_TEMPERATURE", 0.1)
GEMINI_MAX_OUTPUT_TOKENS = _get_int_env("GEMINI_MAX_OUTPUT_TOKENS", 1024)
MAX_HISTORY_TURNS = _get_int_env("MAX_HISTORY_TURNS", 6)

# Exact fallback message required when the answer is unavailable in the PDF
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document."


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key without caching secrets at import time."""
    load_dotenv(dotenv_path=ENV_FILE, override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        return api_key

    try:
        import streamlit as st

        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except FileNotFoundError:
        return ""
