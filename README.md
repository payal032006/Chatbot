# NVIDIA NIM AI Chatbot

A modern, light-theme AI chatbot built with **Python**, **Streamlit**, and the **NVIDIA NIM API**. It supports streaming conversational AI with NVIDIA Nemotron and catalog models, live **Tavily** web search with source citations, **PDF document Q&A** with **PyPDF** + **FAISS** page references, and persistent **SQLite** chat history.

---

## Key Features

- **Conversational AI via NVIDIA NIM**: Real-time token streaming using the official OpenAI-compatible SDK (`https://integrate.api.nvidia.com/v1`), multi-turn conversation memory, concise answers by default with an option for detailed explanations, and graceful error handling for invalid keys, rate limits, and timeouts.
- **Modern Light-First UI**: Clean ChatGPT-inspired light theme (`.streamlit/config.toml` + `assets/style.css`) with an optional Dark mode toggle, collapsible sidebar, user/AI avatars, timestamps, copy-response buttons, welcome screen with clickable example prompts, and live API connection status badges.
- **Tavily Web Search**: `Auto`, `Always On`, and `Off` web search modes. Displays a clear **Web Search Used** badge and clickable source URLs grounded strictly in Tavily search results.
- **PDF Document Chat (RAG)**: Upload PDFs (validated for extension, signature, encryption, and size limits), extract text with `pypdf`, detect scanned/image-only PDFs with a clear unsupported-document warning, chunk text with page tracking, embed using NVIDIA NIM embeddings, and retrieve top matches from a persistent per-conversation **FAISS** index with page references.
- **SQLite Chat History**: Automatically saves conversations, messages, and uploaded document metadata in SQLite so you can create new chats, reopen previous sessions, clear context, or delete conversations cleanly.
- **Configurable AI Settings**: Dynamically filtered model selector based on your NVIDIA endpoint, model-aware temperature slider, and response detail toggle.

---

## Project Structure

```text
Chatbot/
├── app.py                   # Streamlit frontend & chat orchestration
├── config.py                # Environment settings & NVIDIA model catalog
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .gitignore               # Git ignore rules (.env, DB, uploads, indices)
├── README.md                # Setup and usage guide
├── .streamlit/
│   └── config.toml          # Enforced light theme & upload settings
├── assets/
│   └── style.css            # Custom light-first modern chat styles
├── database/
│   ├── __init__.py
│   └── db.py                # SQLite schema and CRUD operations
├── modules/
│   ├── __init__.py
│   ├── chat.py              # NVIDIA NIM chat & streaming client
│   ├── web_search.py        # Tavily search client & context formatting
│   ├── pdf_processor.py     # PyPDF validation, scanned detection & chunking
│   ├── embeddings.py        # NVIDIA NIM embeddings + FAISS vector store
│   └── history.py           # Conversation & document lifecycle manager
├── utils/
│   ├── __init__.py
│   └── helpers.py           # Sanitization, timestamps, thinking-tag & error helpers
└── uploaded_files/          # Per-conversation uploaded PDFs (gitignored)
```

---

## Obtaining API Keys

### 1. NVIDIA NIM API Key (`NVIDIA_API_KEY`)
1. Visit the NVIDIA Build portal: [https://build.nvidia.com/](https://build.nvidia.com/)
2. Sign in or create an NVIDIA Developer account.
3. Select any model (e.g., `nvidia/llama-3.3-nemotron-super-49b-v1.5`) and click **Get API Key** to generate a key starting with `nvapi-`.

### 2. Tavily Web Search API Key (`TAVILY_API_KEY`)
1. Visit Tavily: [https://app.tavily.com/](https://app.tavily.com/)
2. Sign up for a free or paid plan.
3. Copy your API key starting with `tvly-` from the dashboard.

---

## Installation & Setup

### 1. Create and Activate a Virtual Environment (Recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
NVIDIA_API_KEY=nvapi-your-nvidia-api-key-here
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=nvidia/nemotron-3.5-bolt-e4b
NVIDIA_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
TAVILY_API_KEY=tvly-your-tavily-api-key-here
MAX_PDF_SIZE_MB=20
SQLITE_DB_PATH=database/chatbot.db
```

---

## Running the Application

Run the Streamlit app with:

```bash
streamlit run app.py
```

If `streamlit` is not on your Windows `PATH`, run:

```bash
python -m streamlit run app.py
```

Then open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Security & Performance Notes

- API keys are loaded exclusively from `.env` via `python-dotenv` and are excluded from version control via `.gitignore`.
- Error messages automatically redact key-like tokens before rendering in the UI.
- Uploaded PDFs are validated for extension, `%PDF` header signature, encryption, and file size (`MAX_PDF_SIZE_MB`), and filenames are sanitized.
- Scanned or image-only PDFs are detected automatically and rejected with a clear message when no extractable text is present.
- NVIDIA endpoint connectivity checks and database handles are cached via `@st.cache_data` and `@st.cache_resource` to avoid redundant API calls.
