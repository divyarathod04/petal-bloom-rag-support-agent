"""Configuration settings for the Petal & Bloom Skincare RAG assistant."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

POLICY_PATH = BASE_DIR / "company_policy.txt"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

CHUNK_MAX_CHARS = 450
CHUNK_OVERLAP = 60
TOP_K = 3

# Cosine similarity threshold for local TF-IDF FAISS retrieval
LOCAL_MIN_SIMILARITY = 0.14
# Cosine similarity threshold for Gemini embedding FAISS retrieval
GEMINI_MIN_SIMILARITY = 0.42

GEMINI_EMBED_MODEL = "text-embedding-004"
GEMINI_CHAT_MODEL = "gemini-2.5-flash"

SUPPORT_EMAIL = "support@petalandbloom.example"


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key from environment variables, if any."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        stripped = key.strip()
        return stripped if stripped else None
    return None
