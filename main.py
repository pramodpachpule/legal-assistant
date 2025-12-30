import asyncio
from typing import List

import nest_asyncio
import streamlit as st

from src.logger import setup_logging

setup_logging()

from src.rag.assistant import ToolCallingLegalAgent
from src.rag.models import Answer, RetrievedChunk

# --------------------------------------------------
# REQUIRED: Async fix for Streamlit
# --------------------------------------------------
nest_asyncio.apply()


def run_async(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="⚖️ Legal RAG Assistant",
    layout="wide",
)

st.title("⚖️ Legal Assistant")
st.caption("Strictly grounded legal answers with citations")

# --------------------------------------------------
# Session State
# --------------------------------------------------
if "agent" not in st.session_state:
    st.session_state.agent = ToolCallingLegalAgent()

if "chat" not in st.session_state:
    st.session_state.chat = []

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("🧹 New Chat"):
        st.session_state.agent = ToolCallingLegalAgent()
        st.session_state.chat = []
        st.rerun()

    st.markdown("---")

    show_debug = st.checkbox("🔍 Show tool debug", value=False)

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        """
        - Tool-calling RAG
        - Strict grounding
        - Citation aware
        """
    )


# --------------------------------------------------
# Chat History Renderer
# --------------------------------------------------

def render_chat():
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📚 Sources"):
                    render_sources(msg["sources"])


# --------------------------------------------------
# Sources Renderer
# --------------------------------------------------
def render_sources(sources: List[RetrievedChunk]):
    for i, s in enumerate(sources, start=1):
        st.markdown(
            f"""
**[{i}] {s.filename}**
- Section: `{s.section_number}`
- Pages: `{", ".join(map(str, s.page_numbers))}`
- Score: `{s.score:.4f}`

<details>
<summary>View text</summary>

{s.text}

</details>
""",
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# Render Existing Chat
# --------------------------------------------------
render_chat()

def get_role(m):
    return m["role"] if isinstance(m, dict) else m.role


def get_content(m):
    return m["content"] if isinstance(m, dict) else m.content


if "system_debug_shown" not in st.session_state:
    st.session_state.system_debug_shown = False


if show_debug:
    st.markdown("### 🛠 Agent / Tool Debug")

    for m in st.session_state.agent.history:
        role = m["role"] if isinstance(m, dict) else m.role
        content = m["content"] if isinstance(m, dict) else m.content

        if role == "system":
            if st.session_state.system_debug_shown:
                continue  # 🔒 prevent repeated rendering

            st.session_state.system_debug_shown = True
            st.markdown("#### ⚙️ SYSTEM PROMPT (internal)")
            st.markdown(content)
            continue

        st.markdown(f"#### {role.upper()}")
        st.markdown(content)


# --------------------------------------------------
# User Input
# --------------------------------------------------
query = st.chat_input("Ask a legal question (e.g. What is Section 1 of BNSS, 2023?)")

if query:
    # Save + render user message
    st.session_state.chat.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    # Assistant response (STREAM-READY placeholder)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        with st.spinner("Thinking..."):
            answer: Answer = run_async(st.session_state.agent.answer(query))

            placeholder.markdown(answer.text)


            if answer.sources:
                with st.expander("📚 Sources"):
                    render_sources(answer.sources)

    # Save assistant turn
    st.session_state.chat.append(
        {
            "role": "assistant",
            "content": answer.text,
            "sources": answer.sources,
        }
    )
