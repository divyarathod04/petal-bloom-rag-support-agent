"""RAG orchestration engine with Gemini API and local FAISS fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rag.config import (
    GEMINI_CHAT_MODEL,
    GEMINI_MIN_SIMILARITY,
    LOCAL_MIN_SIMILARITY,
    POLICY_PATH,
    SUPPORT_EMAIL,
    TOP_K,
    VECTOR_STORE_DIR,
    get_gemini_api_key,
)
from rag.loader import compute_text_hash, load_policy_text, split_policy_into_chunks
from rag.vector_store import (
    Embedder,
    GeminiEmbedder,
    LocalTfidfEmbedder,
    LocalVectorStore,
    RetrievedChunk,
)

DAY_COUNT_RE = re.compile(r"\b(\d+)\s*days?\b", re.IGNORECASE)
PERSONAL_ORDER_RE = re.compile(
    r"\b("
    r"tracking\s*(number|id|code|info)|"
    r"track\s+my\s+order|"
    r"my\s+tracking|"
    r"order\s+status|"
    r"status\s+of\s+my\s+order|"
    r"where\s+is\s+my\s+(order|package|parcel|refund)|"
    r"when\s+will\s+my\s+order\s+arrive|"
    r"has\s+my\s+order\s+shipped|"
    r"delivery\s+address|"
    r"shipping\s+address|"
    r"refund\s+status|"
    r"status\s+of\s+my\s+refund|"
    r"order\s*(number|id)|"
    r"order\s*#\s*\w+"
    r")\b",
    re.IGNORECASE,
)


def _is_personal_order_inquiry(question: str) -> bool:
    """Return True when the user asks about individual/personal order records."""
    return bool(PERSONAL_ORDER_RE.search(question))


@dataclass(frozen=True)
class SupportResponse:
    """Structured response returned by the RAG assistant."""

    answer: str
    sources: list[RetrievedChunk]
    escalated: bool
    mode: str  # "gemini" or "local-fallback"


def _strip_section_header(content: str) -> str:
    """Return the body of a policy chunk without its numbered section header."""
    lines = content.splitlines()
    if len(lines) > 1 and re.match(r"^\d+\.\s+", lines[0].strip()):
        return "\n".join(lines[1:]).strip()
    return content.strip()


class PetalBloomSupportAssistant:
    """Customer support RAG assistant for Petal & Bloom Skincare."""

    def __init__(
        self,
        policy_path: Path = POLICY_PATH,
        vector_store_dir: Path = VECTOR_STORE_DIR,
        prefer_gemini: bool = True,
    ) -> None:
        self.policy_path = policy_path
        self.vector_store_dir = vector_store_dir
        self._api_key = get_gemini_api_key() if prefer_gemini else None
        self._gemini_client = None
        self.mode = "local-fallback"
        self.vector_store = self._initialize_vector_store()

    def _initialize_vector_store(self) -> LocalVectorStore:
        text = load_policy_text(self.policy_path)
        doc_hash = compute_text_hash(text)
        chunks = split_policy_into_chunks(text)

        if self._api_key:
            try:
                from google import genai

                gemini_embedder = GeminiEmbedder(api_key=self._api_key)
                store = LocalVectorStore.load_if_valid(
                    self.vector_store_dir, doc_hash, gemini_embedder
                )
                if store is None:
                    store = LocalVectorStore.build(chunks, gemini_embedder, doc_hash)
                    store.save(self.vector_store_dir)
                self._gemini_client = genai.Client(api_key=self._api_key)
                self.mode = "gemini"
                return store
            except Exception:
                # Fall back seamlessly to local TF-IDF + FAISS if Gemini is unreachable
                self._gemini_client = None
                self.mode = "local-fallback"

        local_embedder: Embedder = LocalTfidfEmbedder()
        store = LocalVectorStore.load_if_valid(
            self.vector_store_dir, doc_hash, local_embedder
        )
        if store is None:
            store = LocalVectorStore.build(chunks, local_embedder, doc_hash)
            store.save(self.vector_store_dir)
        return store

    @property
    def min_similarity(self) -> float:
        return (
            GEMINI_MIN_SIMILARITY
            if self.mode == "gemini"
            else LOCAL_MIN_SIMILARITY
        )

    def answer_question(self, question: str, top_k: int = TOP_K) -> SupportResponse:
        """Retrieve relevant policy passages and generate a grounded answer."""
        cleaned = question.strip()
        if not cleaned:
            return SupportResponse(
                answer="Please enter a question about Petal & Bloom Skincare policies.",
                sources=[],
                escalated=False,
                mode=self.mode,
            )

        if _is_personal_order_inquiry(cleaned):
            return SupportResponse(
                answer=(
                    "I cannot access your personal order details. "
                    "Please contact our human support team for assistance.\n\n"
                    "This assistant cannot access individual order records such as tracking numbers, "
                    "order status, delivery addresses, or refund status. "
                    f"Please reach out to {SUPPORT_EMAIL}."
                ),
                sources=[],
                escalated=True,
                mode=self.mode,
            )

        retrieved = self.vector_store.search(cleaned, top_k=top_k)
        relevant = [item for item in retrieved if item.score >= self.min_similarity]

        if not relevant:
            return SupportResponse(
                answer=(
                    "I could not find information about that in our company policy documents. "
                    "Because this falls outside our documented policies, human support is required. "
                    f"Please contact our support team at {SUPPORT_EMAIL} for assistance."
                ),
                sources=retrieved,
                escalated=True,
                mode=self.mode,
            )

        if self.mode == "gemini" and self._gemini_client is not None:
            try:
                return self._generate_gemini_answer(cleaned, relevant)
            except Exception:
                # Fall back to local grounded synthesis if runtime Gemini call fails
                pass

        return self._generate_local_answer(cleaned, relevant)

    def _generate_gemini_answer(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> SupportResponse:
        context = "\n\n".join(
            f"[Source: {item.chunk.section_title} | Relevance: {item.score:.2f}]\n{item.chunk.content}"
            for item in retrieved
        )
        prompt = (
            "You are the official Customer Support Assistant for Petal & Bloom Skincare.\n"
            "Answer the customer's question using ONLY the retrieved policy passages below.\n"
            "Strict rules:\n"
            "1. Do not invent any policies, exceptions, prices, or order details.\n"
            "2. If the customer asks for a policy exception (such as a return or refund after 7 days), "
            "state the standard policy clearly and refer them to human support at "
            f"{SUPPORT_EMAIL}.\n"
            "3. If the retrieved passages do not answer the question, clearly say that human support "
            f"is required and direct them to {SUPPORT_EMAIL}.\n"
            "4. Keep the tone warm, concise, and professional.\n\n"
            f"RETRIEVED POLICY PASSAGES:\n{context}\n\n"
            f"CUSTOMER QUESTION: {question}"
        )
        response = self._gemini_client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=prompt,
        )
        answer_text = (response.text or "").strip()
        if not answer_text:
            return self._generate_local_answer(question, retrieved)

        escalated = (
            SUPPORT_EMAIL.lower() in answer_text.lower()
            or "human support" in answer_text.lower()
        )
        return SupportResponse(
            answer=answer_text,
            sources=retrieved,
            escalated=escalated,
            mode="gemini",
        )

    def _generate_local_answer(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> SupportResponse:
        """Synthesize a strictly grounded answer from retrieved policy chunks."""
        q_lower = question.lower()
        top_titles = [item.chunk.section_title.lower() for item in retrieved]
        combined_text = " ".join(item.chunk.content.lower() for item in retrieved)

        # Handle day-based return/refund questions strictly against the 7-day policy
        day_match = DAY_COUNT_RE.search(q_lower)
        if day_match and (
            "return" in q_lower
            or "refund" in q_lower
            or "returns" in combined_text
            or "refunds" in combined_text
        ):
            days = int(day_match.group(1))
            if days <= 7:
                answer = (
                    f"Yes — {days} days is within our **7-day return window**. "
                    "Returns are accepted within 7 days of delivery for unused products in their "
                    "original, unopened packaging."
                )
                if "refund" in q_lower:
                    answer += (
                        " Once your return is received and approved, refunds are processed "
                        "within **5–7 business days** to your original payment method."
                    )
                return SupportResponse(
                    answer=answer,
                    sources=retrieved,
                    escalated=False,
                    mode="local-fallback",
                )

            return SupportResponse(
                answer=(
                    f"Our standard policy only accepts returns within **7 days of delivery** "
                    "for unused products in their original, unopened packaging, and refunds are "
                    "processed within **5–7 business days** after return approval. "
                    f"Because **{days} days** is outside our standard 7-day return window, this "
                    "request is a policy exception and **human support is required**. "
                    f"Please reach out to our team at {SUPPORT_EMAIL}."
                ),
                sources=retrieved,
                escalated=True,
                mode="local-fallback",
            )

        # If the top retrieved chunk is directly the Escalation policy
        if top_titles and "escalation" in top_titles[0]:
            body = _strip_section_header(retrieved[0].chunk.content)
            return SupportResponse(
                answer=f"Human support is required for this request. {body}",
                sources=retrieved,
                escalated=True,
                mode="local-fallback",
            )

        # Build a clean, grounded response from the top relevant passages
        primary = retrieved[0]
        passages = [_strip_section_header(primary.chunk.content)]

        # Include a second passage if it is close in relevance to the top match
        if len(retrieved) > 1 and retrieved[1].score >= primary.score * 0.85:
            second_body = _strip_section_header(retrieved[1].chunk.content)
            if second_body not in passages:
                passages.append(second_body)

        answer = " ".join(passages)
        escalated = "human customer support" in answer.lower() or SUPPORT_EMAIL in answer.lower()
        return SupportResponse(
            answer=answer,
            sources=retrieved,
            escalated=escalated,
            mode="local-fallback",
        )
