"""Embedding generation and local FAISS vector store."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from rag.config import GEMINI_EMBED_MODEL
from rag.loader import PolicyChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved policy chunk paired with its cosine similarity score."""

    chunk: PolicyChunk
    score: float


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings for document texts."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return an L2-normalized float32 embedding for a query."""


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 norm as float32 for cosine similarity in FAISS."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return normalize(arr, norm="l2", axis=1).astype(np.float32)


class LocalTfidfEmbedder:
    """Deterministic offline TF-IDF embedder requiring no external API keys."""

    name = "local-tfidf"

    def __init__(self) -> None:
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        stop_words="english",
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self._is_fitted = False

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        return _l2_normalize(matrix.toarray())

    def embed_query(self, text: str) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("LocalTfidfEmbedder must be fitted before querying.")
        matrix = self.vectorizer.transform([text])
        return _l2_normalize(matrix.toarray())

    def save(self, path: Path) -> None:
        with path.open("wb") as fh:
            pickle.dump(self.vectorizer, fh)

    @classmethod
    def load(cls, path: Path) -> LocalTfidfEmbedder:
        instance = cls()
        with path.open("rb") as fh:
            instance.vectorizer = pickle.load(fh)
        instance._is_fitted = True
        return instance


class GeminiEmbedder:
    """Gemini API embedder using google-genai."""

    name = "gemini"

    def __init__(self, api_key: str, model: str = GEMINI_EMBED_MODEL) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def _embed(self, contents: list[str]) -> np.ndarray:
        response = self._client.models.embed_content(
            model=self._model,
            contents=contents,
        )
        vectors = [item.values for item in response.embeddings]
        return _l2_normalize(np.array(vectors, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])


class LocalVectorStore:
    """FAISS-backed local vector database for policy chunks."""

    def __init__(
        self,
        index: faiss.IndexFlatIP,
        chunks: list[PolicyChunk],
        embedder: Embedder,
        doc_hash: str,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.embedder = embedder
        self.doc_hash = doc_hash

    @classmethod
    def build(
        cls,
        chunks: list[PolicyChunk],
        embedder: Embedder,
        doc_hash: str,
    ) -> LocalVectorStore:
        texts = [c.content for c in chunks]
        embeddings = embedder.embed_documents(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        return cls(index=index, chunks=chunks, embedder=embedder, doc_hash=doc_hash)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "policy.faiss"))
        meta = {
            "doc_hash": self.doc_hash,
            "embedder_name": self.embedder.name,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "section_title": c.section_title,
                    "content": c.content,
                    "chunk_index": c.chunk_index,
                }
                for c in self.chunks
            ],
        }
        (directory / "metadata.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        if isinstance(self.embedder, LocalTfidfEmbedder):
            self.embedder.save(directory / "tfidf_vectorizer.pkl")

    @classmethod
    def load_if_valid(
        cls,
        directory: Path,
        expected_hash: str,
        embedder: Embedder,
    ) -> LocalVectorStore | None:
        index_path = directory / "policy.faiss"
        meta_path = directory / "metadata.json"
        if not index_path.exists() or not meta_path.exists():
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("doc_hash") != expected_hash:
            return None
        if meta.get("embedder_name") != embedder.name:
            return None

        if isinstance(embedder, LocalTfidfEmbedder):
            vec_path = directory / "tfidf_vectorizer.pkl"
            if not vec_path.exists():
                return None
            embedder = LocalTfidfEmbedder.load(vec_path)

        index = faiss.read_index(str(index_path))
        chunks = [PolicyChunk(**item) for item in meta["chunks"]]
        return cls(index=index, chunks=chunks, embedder=embedder, doc_hash=expected_hash)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not query.strip() or not self.chunks:
            return []
        query_vec = self.embedder.embed_query(query)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results
