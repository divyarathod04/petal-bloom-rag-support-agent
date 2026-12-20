"""Automated tests for the Petal & Bloom Skincare RAG assistant."""

from __future__ import annotations

from pathlib import Path

from rag.engine import PetalBloomSupportAssistant
from rag.loader import load_policy_text, split_policy_into_chunks


def _build_local_assistant(tmp_path: Path) -> PetalBloomSupportAssistant:
    return PetalBloomSupportAssistant(
        vector_store_dir=tmp_path / "vector_store",
        prefer_gemini=False,
    )


def test_policy_chunking_covers_all_sections() -> None:
    text = load_policy_text(Path("company_policy.txt"))
    chunks = split_policy_into_chunks(text)
    assert len(chunks) >= 7
    titles = [c.section_title for c in chunks]
    assert any("Shipping" in t for t in titles)
    assert any("Returns" in t for t in titles)
    assert any("Refunds" in t for t in titles)
    assert any("Escalation" in t for t in titles)


def test_return_within_5_days(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    resp = assistant.answer_question("Can I return a product after 5 days?")
    assert not resp.escalated
    assert "7" in resp.answer
    assert "unused" in resp.answer.lower()
    assert len(resp.sources) >= 1
    assert any("Returns" in s.chunk.section_title for s in resp.sources)


def test_delivery_time_question(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    resp = assistant.answer_question("How long does delivery take?")
    assert not resp.escalated
    assert "5–7 business days" in resp.answer or "5-7 business days" in resp.answer
    assert len(resp.sources) >= 1
    assert any("Shipping" in s.chunk.section_title for s in resp.sources)


def test_refund_after_20_days_escalates(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    resp = assistant.answer_question("Can I get a refund for a product after 20 days?")
    assert resp.escalated
    assert "7" in resp.answer
    assert "human support" in resp.answer.lower()
    assert len(resp.sources) >= 1


def test_unknown_question_escalates_to_human_support(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    resp = assistant.answer_question("Do you offer wholesale pricing for spas and salons?")
    assert resp.escalated
    assert "human support" in resp.answer.lower()


def test_tracking_number_escalates_as_personal_order_info(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    resp = assistant.answer_question("What is my tracking number?")
    assert resp.escalated
    assert "I cannot access your personal order details. Please contact our human support team for assistance." in resp.answer


def test_order_status_escalates_as_personal_order_info(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    resp = assistant.answer_question("What is my order status?")
    assert resp.escalated
    assert "I cannot access your personal order details. Please contact our human support team for assistance." in resp.answer


def test_delivery_address_and_refund_status_escalate(tmp_path: Path) -> None:
    assistant = _build_local_assistant(tmp_path)
    for query in ("What is my delivery address?", "What is my refund status?"):
        resp = assistant.answer_question(query)
        assert resp.escalated
        assert "I cannot access your personal order details. Please contact our human support team for assistance." in resp.answer

