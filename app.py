"""Streamlit UI for the LangGraph chatbot with persistence, RAG, HITL, and time travel."""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from backend import chatbot, get_all_threads, ingest_pdf, mcp_warning

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Simple LangGraph Chatbot", layout="wide")
st.title("Simple LangGraph Chatbot")
if mcp_warning:
    st.warning(mcp_warning)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def load_visible_messages(thread_id: str) -> list[dict]:
    """Return user messages and non-empty AI messages for a saved thread."""
    state = chatbot.get_state({"configurable": {"thread_id": thread_id}})
    raw_msgs = state.values.get("messages", []) if state and state.values else []
    visible = []
    for msg in raw_msgs:
        if isinstance(msg, HumanMessage):
            visible.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            visible.append({"role": "assistant", "content": msg.content})
    return visible


def stream_chat_node(stream_input, config: dict) -> str:
    """Stream only AI text tokens emitted by chat_node."""
    def token_gen():
        for chunk, meta in chatbot.stream(stream_input, config=config, stream_mode="messages"):
            if (
                meta.get("langgraph_node") == "chat_node"
                and isinstance(chunk, AIMessage)
                and chunk.content
            ):
                yield chunk.content

    return st.write_stream(token_gen())


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "pdf_name" not in st.session_state:
    st.session_state["pdf_name"] = None

active_thread = st.session_state["thread_id"]
config = {"configurable": {"thread_id": active_thread}}

# ---------------------------------------------------------------------------
# Sidebar (New Chat, PDF Upload, Old Chats, Time Travel)
# ---------------------------------------------------------------------------
with st.sidebar:
    if st.button("New Chat", use_container_width=True):
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.session_state["messages"] = []
        st.rerun()

    st.subheader("PDF Upload (RAG)")
    uploaded_pdf = st.file_uploader("Upload one PDF", type=["pdf"])
    if uploaded_pdf and uploaded_pdf.name != st.session_state["pdf_name"]:
        with st.spinner("Indexing PDF..."):
            info = ingest_pdf(uploaded_pdf.getvalue(), uploaded_pdf.name)
        st.session_state["pdf_name"] = uploaded_pdf.name
        st.success(info)

    st.subheader("Old Chats")
    for tid in get_all_threads()[::-1]:
        label = f"▶ {tid[:8]}..." if tid == active_thread else f"{tid[:8]}..."
        if st.button(label, key=f"thread_{tid}", use_container_width=True):
            st.session_state["thread_id"] = tid
            st.session_state["messages"] = load_visible_messages(tid)
            st.rerun()

    # Inspect checkpoints and replay from an earlier node
    with st.expander("Time Travel"):
        history = list(chatbot.get_state_history(config))
        if not history:
            st.caption("No checkpoints yet.")
        else:
            labels = []
            for idx, checkpoint in enumerate(history):
                step = (checkpoint.metadata or {}).get("step", "?")
                nxt = ", ".join(checkpoint.next) if checkpoint.next else "END"
                labels.append(f"#{idx} | step {step} | next: {nxt}")

            selected_idx = st.selectbox(
                "Checkpoint",
                options=range(len(history)),
                format_func=lambda i: labels[i],
            )
            selected_cp = history[selected_idx]
            if st.button("Replay from here", disabled=not bool(selected_cp.next)):
                chatbot.invoke(None, selected_cp.config)
                st.session_state["messages"] = load_visible_messages(active_thread)
                st.rerun()

# ---------------------------------------------------------------------------
# Chat Window & Human-in-the-Loop Controls
# ---------------------------------------------------------------------------
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

snapshot = chatbot.get_state(config)
is_paused = bool(snapshot and snapshot.next and snapshot.tasks and snapshot.tasks[0].interrupts)

if is_paused:
    prompt_text = snapshot.tasks[0].interrupts[0].value
    st.warning(f"Approval needed: {prompt_text}")
    col_approve, col_reject = st.columns(2)
    decision = None
    if col_approve.button("Approve", type="primary", use_container_width=True):
        decision = "approve"
    if col_reject.button("Reject", use_container_width=True):
        decision = "reject"

    if decision:
        with st.chat_message("assistant"):
            reply = stream_chat_node(Command(resume=decision), config)
        if reply:
            st.session_state["messages"].append({"role": "assistant", "content": reply})
        st.rerun()

user_input = st.chat_input("Ask anything...", disabled=is_paused)
if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        reply = stream_chat_node({"messages": [HumanMessage(content=user_input)]}, config)
    if reply:
        st.session_state["messages"].append({"role": "assistant", "content": reply})

    if chatbot.get_state(config).next:
        st.rerun()
