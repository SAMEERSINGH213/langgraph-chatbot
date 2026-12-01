# Simple LangGraph Chatbot

A compact LangGraph + Streamlit chatbot featuring SQLite persistence, streaming, tool calling, MCP math tools, PDF RAG via a subgraph, human-in-the-loop approval, and time travel.

## Features

Verified in automated testing:
- **LangGraph chat loop**: `StateGraph` with `ChatState` (`add_messages`), `chat_node`, `ToolNode`, and `tools_condition`
- **SQLite persistence**: `SqliteSaver` (`chatbot.db`) with one `thread_id` per chat, `New Chat`, and clickable `Old Chats` resume (hiding `ToolMessage` and empty `AIMessage` entries)
- **Token streaming**: `stream_mode="messages"` filtered to AI text from `chat_node`
- **Tools**: DuckDuckGo web search (`search_web`) and Alpha Vantage stock quotes (`get_stock_price`)
- **MCP math tools**: `math_server.py` (`add`, `multiply`) over `streamable-http`, wrapped into synchronous `StructuredTool`s with a 10s startup timeout and graceful fallback warning if offline
- **PDF RAG subgraph**: sidebar PDF upload split and embedded with `FastEmbedEmbeddings` + `FAISS`, queried via `ask_pdf` -> `retrieve` -> `generate`
- **Human-in-the-Loop (HITL)**: `buy_stock` pauses with `interrupt()` and displays **Approve** / **Reject** buttons before resuming with `Command(resume=...)` *(Note: `buy_stock` is a mock tool and does not place real trades)*
- **Time Travel**: sidebar expander using `get_state_history` with **Replay from here**

## Known Limitations

- **LangSmith tracing**: `.env` includes `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT`, but live LangSmith trace upload was not tested (disabled by default with `LANGSMITH_TRACING=false`).
- **In-memory PDF index**: the FAISS retriever is held in memory for the running process and is not saved into SQLite across restarts.
- **Mock stock purchase**: `buy_stock` simulates order approval/rejection only.
- **Alpha Vantage demo key**: if `ALPHAVANTAGE_API_KEY` is omitted or set to `demo`, live quotes are limited (mainly `IBM`).

## Workflow Diagram

```text
User (Streamlit)
      ↓
   chat_node (LLM) ←──────────────┐
      ↓ tool needed?              │
      ├── No  → stream answer     │
      └── Yes → tools ────────────┘
                 ├─ search_web, get_stock_price
                 ├─ add / multiply (MCP streamable-HTTP server)
                 ├─ buy_stock (mock; pauses with interrupt() for HITL)
                 └─ ask_pdf → subgraph: retrieve → generate (FAISS RAG)

SQLite saves each step → old chats, resume, time travel
```

## File Structure

```text
simple_chatbot/
├── app.py              # Streamlit chat UI, sidebar, HITL buttons, time travel
├── backend.py          # LangGraph graph, tools, RAG subgraph, MCP loader, SQLite
├── math_server.py      # FastMCP streamable-HTTP server (add, multiply)
├── requirements.txt    # Pinned working Python dependencies
├── .env.example        # Environment variable template (empty values)
├── .gitignore          # Excludes .env, venv, __pycache__, SQLite DBs, secrets
└── README.md           # Project overview and run instructions
```

## Windows Setup & Run

1. **Create and activate a virtual environment, then install dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Create your `.env` file from `.env.example` and add your keys:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `GROQ_API_KEY` (required) and optionally `ALPHAVANTAGE_API_KEY` / LangSmith variables.

3. **Start the MCP math server first (Terminal 1):**
   ```powershell
   python math_server.py
   ```

4. **Start the Streamlit chatbot (Terminal 2):**
   ```powershell
   streamlit run app.py
   ```
   *(If `math_server.py` is not running, the app shows a warning and starts without the MCP math tools.)*

## Example Prompts

- `"Use add to calculate 17 + 25, then multiply 6 by 9."`
- `"Search the web for the latest Python release."`
- `"What is the current stock price of IBM?"`
- *(After uploading a PDF)* `"Summarize the key points from the uploaded PDF."`
- `"Buy 5 shares of AAPL"` *(triggers Approve / Reject HITL buttons; mock only)*

## Credit

Built while learning from CampusX's LangGraph playlist; reference: https://github.com/campusx-official/chatbot-in-langgraph
