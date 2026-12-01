"""LangGraph backend with SQLite persistence, tools, RAG subgraph, HITL, and MCP."""

import asyncio
import os
import sqlite3
import tempfile
import warnings
from typing import Annotated, TypedDict

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import StructuredTool, tool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

# ---------------------------------------------------------------------------
# Configuration & Model
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DB_PATH = os.path.join(BASE_DIR, "chatbot.db")
llm = ChatGroq(model="openai/gpt-oss-120b")

# Holds the active FAISS retriever in memory for the current session
_retriever = None
mcp_warning = None


# ---------------------------------------------------------------------------
# RAG Subgraph (retrieve -> generate)
# ---------------------------------------------------------------------------
class RagState(TypedDict):
    """State passed through the PDF RAG subgraph."""

    question: str
    context: str
    answer: str


def retrieve_node(state: RagState) -> dict:
    """Fetch top matching chunks from the FAISS retriever."""
    docs = _retriever.invoke(state["question"])
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"context": context}


def generate_node(state: RagState) -> dict:
    """Answer the question using only the retrieved PDF context."""
    prompt = (
        "Answer the question using the PDF context below.\n\n"
        f"Context:\n{state['context']}\n\n"
        f"Question: {state['question']}"
    )
    response = llm.invoke(prompt)
    return {"answer": response.content}


rag_builder = StateGraph(RagState)
rag_builder.add_node("retrieve", retrieve_node)
rag_builder.add_node("generate", generate_node)
rag_builder.add_edge(START, "retrieve")
rag_builder.add_edge("retrieve", "generate")
rag_builder.add_edge("generate", END)
rag_graph = rag_builder.compile()


def ingest_pdf(file_bytes: bytes, filename: str) -> str:
    """Split, embed, and index an uploaded PDF into FAISS."""
    global _retriever
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        docs = PyPDFLoader(tmp_path).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        vector_store = FAISS.from_documents(chunks, FastEmbedEmbeddings())
        _retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        return f"Indexed {filename} ({len(chunks)} chunks)"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Tools (Web Search, Stock Price, Mock Buy HITL, PDF RAG, MCP Math)
# ---------------------------------------------------------------------------
@tool
def search_web(query: str) -> str:
    """Search the web for recent information or news."""
    try:
        results = DDGS().text(query, region="us-en", max_results=4, backend="bing,yahoo")
        return "\n".join(f"{r.get('title', '')}: {r.get('body', '')}" for r in results) or "No results found."
    except Exception as exc:
        return f"Search failed: {exc}"


@tool
def get_stock_price(symbol: str) -> dict:
    """Get the latest stock quote for a ticker symbol (e.g. IBM, AAPL)."""
    api_key = os.getenv("ALPHAVANTAGE_API_KEY", "demo") or "demo"
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol.strip().upper()}&apikey={api_key}"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


@tool
def buy_stock(symbol: str, quantity: int) -> dict:
    """Mock stock purchase; call directly so interrupt() can request approval."""
    decision = interrupt(f"Approve buying {quantity} shares of {symbol.upper()}?")
    if str(decision).strip().lower() in ("approve", "yes"):
        return {"status": "approved", "symbol": symbol.upper(), "quantity": quantity}
    return {"status": "rejected", "symbol": symbol.upper(), "quantity": quantity}


@tool
def ask_pdf(question: str) -> str:
    """Answer a question from the uploaded PDF document."""
    if _retriever is None:
        return "No PDF uploaded yet. Please upload a PDF in the sidebar first."
    result = rag_graph.invoke({"question": question, "context": "", "answer": ""})
    return result["answer"]


def load_mcp_tools() -> list:
    """Load math tools over streamable HTTP and wrap them as sync tools."""
    global mcp_warning
    client = MultiServerMCPClient(
        {"math": {"transport": "streamable_http", "url": "http://127.0.0.1:8000/mcp"}}
    )
    try:
        async_tools = asyncio.run(asyncio.wait_for(client.get_tools(), timeout=10))
    except Exception as exc:
        mcp_warning = f"MCP math server not reachable; running without MCP tools ({exc})"
        warnings.warn(mcp_warning)
        return []

    sync_tools = []
    for mcp_tool in async_tools:
        # Bind each async MCP tool to its own sync wrapper for the synchronous graph
        def make_sync(bound_tool):
            def run_sync(**kwargs):
                return asyncio.run(bound_tool.ainvoke(kwargs))

            return run_sync

        sync_tools.append(
            StructuredTool(
                name=mcp_tool.name,
                description=mcp_tool.description,
                args_schema=mcp_tool.args_schema,
                func=make_sync(mcp_tool),
            )
        )
    return sync_tools


tools = [search_web, get_stock_price, buy_stock, ask_pdf, *load_mcp_tools()]
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------------------
# Main Chat Graph & SQLite Persistence
# ---------------------------------------------------------------------------
class ChatState(TypedDict):
    """State for the main conversation graph."""

    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState) -> dict:
    """Invoke the LLM to answer directly or emit tool calls."""
    system = SystemMessage(
        content="You are a helpful assistant. Use ask_pdf for uploaded PDF questions, "
        "search_web for current web info, get_stock_price for quotes, add/multiply for math, "
        "and call buy_stock directly when asked to buy shares."
    )
    response = llm_with_tools.invoke([system, *state["messages"]])
    return {"messages": [response]}


conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)
checkpointer.setup()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
chatbot = graph.compile(checkpointer=checkpointer)


def get_all_threads() -> list[str]:
    """Return all saved conversation thread IDs from SQLite."""
    threads = set()
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config.get("configurable", {}).get("thread_id")
        if thread_id:
            threads.add(str(thread_id))
    return sorted(threads)
