# RAG-Powered Customer Support Agent (Petal & Bloom Skincare)

## Overview
A policy-grounded Customer Support Assistant built with **Python**, **Streamlit**, and a **FAISS** local vector database for a fictional skincare brand (*Petal & Bloom Skincare*). It supports the **Gemini API** (`gemini-2.5-flash` + `text-embedding-004`) when an API key is configured and automatically falls back to a deterministic **local TF-IDF + FAISS RAG** pipeline when offline or without API keys.

## Problem Statement
Generic LLM chatbots can hallucinate store policies, invent refund exceptions, or fabricate personal order details when answering customer support queries.

## Objective
Build a grounded Retrieval-Augmented Generation (RAG) support assistant that answers strictly from `company_policy.txt`, displays retrieved policy passages with similarity scores, and escalates out-of-policy, personal-order, or unknown questions to human support.

## Tools and Technologies
- **Python 3.12**
- **Streamlit** — Interactive chat UI (`app.py`, `.streamlit/config.toml`)
- **FAISS (`faiss-cpu`)** — Local vector similarity index (`vector_store/policy.faiss`)
- **scikit-learn (TF-IDF)** — Local deterministic embedding fallback (`vector_store/tfidf_vectorizer.pkl`)
- **Google Gemini API (`google-genai`)** — Optional cloud embedding & generation mode
- **pytest** — Automated test suite (`tests/test_rag.py`)

## Features
- **Policy-Grounded Retrieval:** Chunks `company_policy.txt` by section and indexes normalized vectors in FAISS.
- **Dual-Mode Generation:** Gemini Mode when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is set in `.env`; Local TF-IDF + FAISS Fallback Mode with zero external credentials.
- **Strict Escalation & Safety:** Automatically escalates out-of-policy requests (e.g., refunds after 20 days), personal order inquiries (tracking numbers, order status, delivery address), and unknown questions to `support@petalandbloom.example`.
- **Streamlit UI:** Chat history, clickable suggested questions, expandable retrieved policy passages with similarity scores, and a Reset Chat button.

## Implementation Details
```text
.
├── app.py                  # Streamlit frontend application
├── company_policy.txt      # Petal & Bloom Skincare policy knowledge base
├── requirements.txt        # Python dependencies
├── .env.example            # Optional Gemini API key template
├── .streamlit/config.toml  # Streamlit theme & configuration
├── rag/
│   ├── config.py           # Paths, thresholds, and environment loading
│   ├── loader.py           # Policy document loader & section-aware chunker
│   ├── vector_store.py     # Gemini/TF-IDF embedders and local FAISS index
│   └── engine.py           # RAG retrieval, grounding, and escalation logic
├── vector_store/           # Persisted FAISS index, metadata.json, TF-IDF vectorizer
└── tests/
    └── test_rag.py         # 8 automated tests for retrieval, grounding, and escalation
```

### Verified Test Results
Ran `python -m pytest -v` on `tests/test_rag.py` -> **8/8 tests passed**:
- `test_policy_chunking_covers_all_sections`
- `test_return_within_5_days`
- `test_delivery_time_question`
- `test_refund_after_20_days_escalates`
- `test_unknown_question_escalates_to_human_support`
- `test_tracking_number_escalates_as_personal_order_info`
- `test_order_status_escalates_as_personal_order_info`
- `test_delivery_address_and_refund_status_escalate`

## Setup & Run Locally
1. Create and activate a virtual environment (Python 3.10+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. *(Optional)* Copy `.env.example` to `.env` and add `GEMINI_API_KEY=...` (runs in Local Fallback Mode if omitted).
4. Run the app:
   ```powershell
   streamlit run app.py
   ```
5. Run tests:
   ```powershell
   python -m pytest -v
   ```

## Screenshots
- *Not yet captured locally.* (Recommended: run `streamlit run app.py` and capture 2–3 screenshots for `screenshots/`.)

## Demo Link
- *Runs locally via Streamlit (not deployed to a public URL).*

## Project Status
**Completed Local Prototype (8/8 Automated Tests Passing; Not Publicly Deployed)**

## What I Learned
- Building a modular RAG pipeline with section-aware chunking, FAISS indexing, and deterministic offline fallback.
- Implementing strict escalation guardrails and writing automated `pytest` tests to verify grounding behavior.
