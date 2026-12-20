"""Streamlit web application for Petal & Bloom Skincare Customer Support."""

from __future__ import annotations

import streamlit as st

from rag import PetalBloomSupportAssistant, SupportResponse

SUGGESTED_QUESTIONS = [
    "Can I return a product after 5 days?",
    "How long does delivery take?",
    "Can I get a refund for a product after 20 days?",
    "Do you offer wholesale pricing for spas and salons?",
    "My serum arrived broken — what should I do?",
    "I had an allergic reaction to a cream. What should I do?",
    "Can I cancel my order before it ships?",
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,600&family=Quicksand:wght@500;600;700&display=swap');

:root {
    --pb-bg: #fff8fa;
    --pb-surface: rgba(255, 255, 255, 0.92);
    --pb-rose: #e67a99;
    --pb-rose-light: #ffeef3;
    --pb-mint: #4e8770;
    --pb-mint-light: #eaf7f0;
    --pb-lavender: #f4effa;
    --pb-text: #3d2c35;
    --pb-muted: #7f6772;
    --pb-border: #f5d8e2;
}

.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(255, 214, 228, 0.45) 0%, transparent 38%),
        radial-gradient(circle at 88% 15%, rgba(226, 215, 250, 0.42) 0%, transparent 36%),
        radial-gradient(circle at 80% 85%, rgba(215, 244, 230, 0.4) 0%, transparent 40%),
        linear-gradient(180deg, #fff9fb 0%, #fdf2f6 100%);
    font-family: 'Quicksand', sans-serif;
    color: var(--pb-text) !important;
}

.stApp p,
.stApp li,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] p {
    color: var(--pb-text) !important;
}

[data-testid="stCaptionContainer"] p {
    color: var(--pb-muted) !important;
}

[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] input {
    color: var(--pb-text) !important;
    -webkit-text-fill-color: var(--pb-text) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--pb-muted) !important;
    -webkit-text-fill-color: var(--pb-muted) !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #fff5f8 0%, #faf3fb 100%);
    border-right: 1px solid var(--pb-border);
}

.pb-header-card {
    background: var(--pb-surface);
    border: 1.5px solid var(--pb-border);
    border-radius: 26px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1.1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    box-shadow: 0 10px 30px rgba(230, 122, 153, 0.1);
    backdrop-filter: blur(8px);
}

.pb-brand {
    display: flex;
    align-items: center;
    gap: 1rem;
}

.pb-logo-badge {
    width: 56px;
    height: 56px;
    border-radius: 20px;
    background: linear-gradient(135deg, #ffe3ec 0%, #f1e8ff 100%);
    border: 1.5px solid #f6ccd9;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 6px 14px rgba(230, 122, 153, 0.16);
}

.pb-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--pb-text);
    margin: 0;
    line-height: 1.1;
}

.pb-subtitle {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--pb-muted);
    margin: 0.3rem 0 0 0;
}

.pb-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.34rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    white-space: nowrap;
    letter-spacing: 0.01em;
}

.pb-pill-sage {
    background: var(--pb-mint-light);
    color: var(--pb-mint);
    border: 1px solid #bfe6d3;
}

.pb-pill-blush {
    background: var(--pb-rose-light);
    color: #c24b6e;
    border: 1px solid #f5bfd0;
}

[data-testid="stChatMessage"] {
    background: var(--pb-surface);
    border: 1px solid var(--pb-border);
    border-radius: 22px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 6px 18px rgba(230, 122, 153, 0.06);
}

.pb-source-box {
    background: #fffafd;
    border-left: 3.5px solid var(--pb-rose);
    border-radius: 0 14px 14px 0;
    padding: 0.7rem 0.95rem;
    margin-bottom: 0.55rem;
    font-size: 0.88rem;
}

.pb-source-meta {
    font-size: 0.78rem;
    font-weight: 700;
    color: #c24b6e;
    margin-bottom: 0.25rem;
}

div.stButton > button {
    border-radius: 16px;
    border: 1.2px solid var(--pb-border);
    background-color: var(--pb-surface);
    color: var(--pb-text);
    font-family: 'Quicksand', sans-serif;
    font-weight: 600;
    font-size: 0.85rem;
    text-align: left;
    padding: 0.5rem 0.8rem;
    transition: all 0.18s ease;
    box-shadow: 0 3px 10px rgba(230, 122, 153, 0.05);
}

div.stButton > button:hover {
    border-color: var(--pb-rose);
    background: linear-gradient(135deg, #fff0f5 0%, #f7f1ff 100%);
    color: #b84467;
    transform: translateY(-1px);
    box-shadow: 0 6px 14px rgba(230, 122, 153, 0.14);
}

[data-testid="stChatInput"] > div {
    border-radius: 22px !important;
    border: 1.5px solid var(--pb-border) !important;
    background: var(--pb-surface) !important;
    box-shadow: 0 6px 20px rgba(230, 122, 153, 0.08) !important;
}

@media (max-width: 768px) {
    .pb-header-card {
        flex-direction: column;
        align-items: flex-start;
    }
    .pb-title {
        font-size: 1.5rem;
    }
}
</style>
"""

LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="18" cy="9.5" r="4.5" fill="#F9B8CB"/>
  <circle cx="10.2" cy="15.2" r="4.5" fill="#F49CB8"/>
  <circle cx="25.8" cy="15.2" r="4.5" fill="#F49CB8"/>
  <circle cx="13.2" cy="24.2" r="4.5" fill="#E67A99"/>
  <circle cx="22.8" cy="24.2" r="4.5" fill="#E67A99"/>
  <circle cx="18" cy="17.8" r="5" fill="#FFF3B8" stroke="#E67A99" stroke-width="1.4"/>
  <circle cx="16.4" cy="17.3" r="0.7" fill="#3D2C35"/>
  <circle cx="19.6" cy="17.3" r="0.7" fill="#3D2C35"/>
  <path d="M16.6 19.1C17.3 19.9 18.7 19.9 19.4 19.1" stroke="#3D2C35" stroke-width="1.1" stroke-linecap="round"/>
  <path d="M29 7L29.6 8.6L31.2 9.2L29.6 9.8L29 11.4L28.4 9.8L26.8 9.2L28.4 8.6L29 7Z" fill="#E67A99"/>
</svg>
"""


@st.cache_resource(show_spinner="Loading Petal & Bloom policy knowledge base...")
def get_assistant() -> PetalBloomSupportAssistant:
    return PetalBloomSupportAssistant()


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **Petal & Bloom Skincare** Customer Support. "
                    "Ask me anything about shipping, returns, refunds, order cancellations, "
                    "damaged items, or product safety — every answer is grounded directly in our "
                    "official company policy."
                ),
                "sources": [],
                "escalated": False,
                "mode": None,
            }
        ]
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def reset_chat() -> None:
    st.session_state.pop("messages", None)
    st.session_state.pending_question = None
    init_session_state()


def render_header(assistant: PetalBloomSupportAssistant) -> None:
    mode_label = (
        "Gemini + FAISS RAG"
        if assistant.mode == "gemini"
        else "Local TF-IDF + FAISS RAG"
    )
    st.markdown(
        f"""
        <div class="pb-header-card">
            <div class="pb-brand">
                <div class="pb-logo-badge">{LOGO_SVG}</div>
                <div>
                    <h1 class="pb-title">Petal &amp; Bloom Skincare</h1>
                    <p class="pb-subtitle">Policy-Grounded Customer Support Assistant</p>
                </div>
            </div>
            <div>
                <span class="pb-pill pb-pill-sage">{mode_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources: list) -> None:
    if not sources:
        return
    with st.expander(f"View Retrieved Policy Passages ({len(sources)})"):
        for item in sources:
            st.markdown(
                f"""
                <div class="pb-source-box">
                    <div class="pb-source-meta">
                        {item.chunk.section_title} &middot; Similarity: {item.score:.2f}
                    </div>
                    <div>{item.chunk.content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def process_question(assistant: PetalBloomSupportAssistant, question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    response: SupportResponse = assistant.answer_question(question)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": response.sources,
            "escalated": response.escalated,
            "mode": response.mode,
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="Petal & Bloom Skincare — Support",
        page_icon="🌸",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    assistant = get_assistant()
    init_session_state()

    with st.sidebar:
        st.markdown("### Suggested Questions")
        st.caption("Click any sample question to test policy retrieval and escalation:")
        for idx, q in enumerate(SUGGESTED_QUESTIONS):
            if st.button(q, key=f"suggested_{idx}", use_container_width=True):
                st.session_state.pending_question = q

        st.divider()
        if st.button("Reset Chat", type="secondary", use_container_width=True):
            reset_chat()
            st.rerun()

        st.divider()
        st.markdown("**Knowledge Base**")
        st.caption(
            f"Indexed `{len(assistant.vector_store.chunks)}` policy chunks in local FAISS."
        )
        if assistant.mode == "local-fallback":
            st.info(
                "Running in **Local Fallback Mode** (no Gemini API key detected). "
                "Set `GEMINI_API_KEY` in `.env` to enable Gemini generation."
            )

    render_header(assistant)

    if st.session_state.pending_question:
        queued = st.session_state.pending_question
        st.session_state.pending_question = None
        process_question(assistant, queued)

    for msg in st.session_state.messages:
        avatar = "🌸" if msg["role"] == "assistant" else "🌷"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant" and msg.get("mode"):
                if msg.get("escalated"):
                    st.markdown(
                        '<span class="pb-pill pb-pill-blush">💌 Human Support Required</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<span class="pb-pill pb-pill-sage">✨ Grounded in Company Policy</span>',
                        unsafe_allow_html=True,
                    )
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    user_input = st.chat_input("Ask a question about shipping, returns, refunds, or safety...")
    if user_input:
        process_question(assistant, user_input)
        st.rerun()


if __name__ == "__main__":
    main()
