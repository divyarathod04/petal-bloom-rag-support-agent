"""Document loading and chunking utilities for company policy text."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from rag.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP

SECTION_HEADER_RE = re.compile(r"(?m)^(\d+\.\s+.+)$")


@dataclass(frozen=True)
class PolicyChunk:
    """A single chunk of the company policy document."""

    chunk_id: str
    section_title: str
    content: str
    chunk_index: int


def load_policy_text(policy_path: Path) -> str:
    """Read and return the UTF-8 contents of the policy document."""
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy document not found at: {policy_path}")
    return policy_path.read_text(encoding="utf-8").strip()


def compute_text_hash(text: str) -> str:
    """Return a SHA-256 hex digest for cache invalidation."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_long_section(body: str, max_chars: int, overlap: int) -> list[str]:
    """Split a long section body into overlapping windows."""
    if len(body) <= max_chars:
        return [body]

    pieces: list[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(body):
        end = min(len(body), start + max_chars)
        if end < len(body):
            # Try to break on a sentence or word boundary for cleaner passages.
            boundary = max(body.rfind(". ", start, end), body.rfind(" ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        pieces.append(body[start:end].strip())
        if end >= len(body):
            break
        start += step
    return [p for p in pieces if p]


def split_policy_into_chunks(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP,
) -> list[PolicyChunk]:
    """Split policy text into section-aware overlapping chunks."""
    matches = list(SECTION_HEADER_RE.finditer(text))
    chunks: list[PolicyChunk] = []

    if not matches:
        for idx, piece in enumerate(_split_long_section(text, max_chars, overlap)):
            chunks.append(
                PolicyChunk(
                    chunk_id=f"chunk_{idx}",
                    section_title="General Policy",
                    content=piece,
                    chunk_index=idx,
                )
            )
        return chunks

    chunk_idx = 0
    for i, match in enumerate(matches):
        header = match.group(1).strip()
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        full_section = f"{header}\n{body}" if body else header

        for piece in _split_long_section(full_section, max_chars, overlap):
            if not piece.startswith(header):
                piece = f"{header}\n{piece}"
            chunks.append(
                PolicyChunk(
                    chunk_id=f"chunk_{chunk_idx}",
                    section_title=header,
                    content=piece,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

    return chunks
