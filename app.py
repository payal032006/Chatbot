"""NVIDIA NIM AI Chatbot — Streamlit Web Application (Light-First Modern Theme)."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from config import Settings, get_settings
from database.db import DatabaseManager
from modules.chat import ChatServiceError, NvidiaChatService
from modules.embeddings import EmbeddingServiceError, PDFVectorStore
from modules.history import HistoryManager
from modules.pdf_processor import PDFProcessingError, process_pdf_file
from modules.web_search import WebSearchError, WebSearchService
from utils.helpers import (
    format_timestamp,
    is_empty_message,
    split_thinking_and_answer,
    truncate_text,
    utc_now_iso,
)

st.set_page_config(
    page_title="NVIDIA NIM AI Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_db_manager(db_path: str) -> DatabaseManager:
    """Create and cache a SQLite DatabaseManager instance."""
    return DatabaseManager(db_path)


@st.cache_data(ttl=120, show_spinner=False)
def check_nvidia_status_cached(base_url: str, key_fingerprint: str) -> tuple[bool, str, list[str]]:
    """Cache NVIDIA NIM connectivity check briefly to avoid unnecessary API calls."""
    _ = (base_url, key_fingerprint)
    service = NvidiaChatService(get_settings())
    return service.check_connection()


def load_css(theme_mode: str = "Light") -> None:
    """Inject custom light-theme CSS (and optional dark-mode variables if selected)."""
    css_path = Path(__file__).resolve().parent / "assets" / "style.css"
    css_content = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    theme_override = ""
    if theme_mode == "Dark":
        theme_override = """
        .stApp, section[data-testid="stSidebar"] {
            background-color: #0f172a !important;
            color: #f8fafc !important;
        }
        .stApp {
            --bg-app: #0f172a;
            --bg-surface: #1e293b;
            --bg-subtle: #334155;
            --bg-user-bubble: #134e4a;
            --border-user-bubble: #0f766e;
            --bg-assistant-bubble: #1e293b;
            --border-default: #334155;
            --border-strong: #475569;
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --accent-primary: #14b8a6;
            --accent-hover: #2dd4bf;
            --accent-soft: #134e4a;
        }
        """

    st.markdown(f"<style>{css_content}\n{theme_override}</style>", unsafe_allow_html=True)


def render_copy_button(text: str, key: str, theme_mode: str = "Light") -> None:
    """Render a lightweight client-side clipboard copy button for an assistant message."""
    payload = json.dumps(text)
    btn_id = f"copy-btn-{html.escape(key)}"
    is_dark = theme_mode == "Dark"
    bg = "#1e293b" if is_dark else "#ffffff"
    fg = "#cbd5e1" if is_dark else "#475569"
    border = "#334155" if is_dark else "#e2e8f0"
    hover_bg = "#334155" if is_dark else "#f1f5f9"

    components.html(
        f"""
        <div style="display:flex;justify-content:flex-start;margin:0;padding:0;">
          <button id="{btn_id}" onclick="copyMsg_{btn_id.replace('-', '_')}()"
            style="
              background:{bg};
              color:{fg};
              border:1px solid {border};
              border-radius:8px;
              padding:4px 10px;
              font-size:12px;
              font-family:Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
              font-weight:500;
              cursor:pointer;
              display:inline-flex;
              align-items:center;
              gap:5px;
              transition:background 0.15s ease;
            "
            onmouseover="this.style.background='{hover_bg}'"
            onmouseout="this.style.background='{bg}'">
            📋 Copy response
          </button>
        </div>
        <script>
          function copyMsg_{btn_id.replace('-', '_')}() {{
            const text = {payload};
            const btn = document.getElementById("{btn_id}");
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              navigator.clipboard.writeText(text).then(() => {{
                btn.innerText = "✓ Copied";
                setTimeout(() => {{ btn.innerText = "📋 Copy response"; }}, 1800);
              }}).catch(() => fallbackCopy(text, btn));
            }} else {{
              fallbackCopy(text, btn);
            }}
          }}
          function fallbackCopy(text, btn) {{
            const ta = document.createElement("textarea");
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
            btn.innerText = "✓ Copied";
            setTimeout(() => {{ btn.innerText = "📋 Copy response"; }}, 1800);
          }}
        </script>
        """,
        height=34,
    )


def init_session_state(settings: Settings, history_mgr: HistoryManager) -> None:
    """Initialize required Streamlit session state keys."""
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "Light"

    if "active_conversation_id" not in st.session_state:
        conv = history_mgr.ensure_conversation(None, model=settings.nvidia_model)
        st.session_state.active_conversation_id = conv["id"]
    else:
        conv = history_mgr.ensure_conversation(
            st.session_state.active_conversation_id, model=settings.nvidia_model
        )
        st.session_state.active_conversation_id = conv["id"]

    if "selected_model" not in st.session_state:
        st.session_state.selected_model = conv.get("model") or settings.nvidia_model

    if "response_style" not in st.session_state:
        st.session_state.response_style = "Concise"

    if "web_search_mode" not in st.session_state:
        st.session_state.web_search_mode = "Auto" if settings.has_tavily_key else "Off"

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    if "processed_upload_tokens" not in st.session_state:
        st.session_state.processed_upload_tokens = set()


def get_vector_store(settings: Settings, conversation_id: str) -> PDFVectorStore:
    """Get or create a cached PDFVectorStore for the current conversation."""
    cache: dict[str, PDFVectorStore] = st.session_state.setdefault("vector_stores", {})
    if conversation_id not in cache:
        cache[conversation_id] = PDFVectorStore(settings, conversation_id)
    return cache[conversation_id]


def render_header(
    active_model_name: str,
    nvidia_ok: bool,
    nvidia_status_msg: str,
    tavily_ok: bool,
) -> None:
    """Render top application header with live API connection badges."""
    nv_class = "status-ok" if nvidia_ok else "status-err"
    tv_class = "status-ok" if tavily_ok else "status-warn"
    tv_label = "Tavily Search Ready" if tavily_ok else "Web Search Key Missing"

    st.markdown(
        f"""
        <div class="app-header">
          <div class="app-header-left">
            <div class="app-logo">N</div>
            <div>
              <p class="app-title">NVIDIA NIM AI Assistant</p>
              <p class="app-subtitle">Model: {html.escape(active_model_name)}</p>
            </div>
          </div>
          <div class="status-group">
            <span class="status-pill {nv_class}">
              <span class="status-dot"></span>
              {html.escape(nvidia_status_msg)}
            </span>
            <span class="status-pill {tv_class}">
              <span class="status-dot"></span>
              {html.escape(tv_label)}
            </span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_screen() -> None:
    """Render welcome card and clickable example prompt buttons for empty chats."""
    st.markdown(
        """
        <div class="welcome-card">
          <span class="welcome-badge">Light Theme • NVIDIA NIM Powered</span>
          <h1 class="welcome-title">How can I help you today?</h1>
          <p class="welcome-desc">
            Ask everyday questions, explore current events with Tavily web search, or upload PDF
            documents for instant page-cited answers powered by FAISS and NVIDIA Nemotron.
          </p>
          <div class="feature-chips">
            <span class="feature-chip">⚡ Streaming Responses</span>
            <span class="feature-chip">🌐 Live Web Search</span>
            <span class="feature-chip">📄 PDF Chat + Page Citations</span>
            <span class="feature-chip">💾 SQLite History</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Try an example prompt:**")
    examples = [
        ("💡 Explain clearly", "Explain Retrieval-Augmented Generation (RAG) in simple terms with a brief example."),
        ("🌐 Current info", "What are the latest developments in NVIDIA Nemotron models?"),
        ("🧩 Compare concepts", "Compare FAISS flat index vs IVF index for small-to-medium PDF collections."),
        ("🛠️ Code help", "Write a clean Python function to validate and sanitize uploaded filenames."),
    ]
    cols = st.columns(2)
    for idx, (label, prompt_text) in enumerate(examples):
        with cols[idx % 2]:
            if st.button(f"{label}: {truncate_text(prompt_text, 48)}", key=f"ex_{idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt_text
                st.rerun()


def render_message(msg: dict[str, Any], index: int, theme_mode: str) -> None:
    """Render a single user or assistant chat message bubble with metadata and copy button."""
    role = msg["role"]
    content = msg["content"]
    meta = msg.get("metadata") or {}
    timestamp_label = format_timestamp(msg.get("timestamp"))
    avatar = "🧑" if role == "user" else "🤖"

    with st.chat_message(role, avatar=avatar):
        badges: list[str] = []
        author = "You" if role == "user" else "NVIDIA AI"
        if role == "assistant" and meta.get("used_web_search"):
            badges.append('<span class="msg-badge">🌐 Web Search Used</span>')
        if role == "assistant" and meta.get("used_pdf"):
            badges.append('<span class="msg-badge msg-badge-pdf">📄 PDF Context Used</span>')

        ts_html = f"<span>• {html.escape(timestamp_label)}</span>" if timestamp_label else ""
        st.markdown(
            f'<div class="msg-meta"><span class="msg-author">{author}</span>{ts_html}{"".join(badges)}</div>',
            unsafe_allow_html=True,
        )

        if role == "assistant":
            thinking, answer = split_thinking_and_answer(content)
            display_text = answer or content
            st.markdown(display_text)

            if thinking:
                with st.expander("View model reasoning", expanded=False):
                    st.markdown(thinking)

            pdf_citations: list[dict[str, Any]] = meta.get("pdf_citations") or []
            if pdf_citations:
                seen_refs: list[str] = []
                for ref in pdf_citations:
                    label = f"{ref.get('source_name', 'Document')} — Page {ref.get('page_number', '?')}"
                    if label not in seen_refs:
                        seen_refs.append(label)
                refs_html = "".join(
                    f'<div class="source-link-item">📄 {html.escape(r)}</div>' for r in seen_refs
                )
                st.markdown(
                    f'<div class="sources-box"><div class="sources-title">PDF Page References</div>{refs_html}</div>',
                    unsafe_allow_html=True,
                )

            web_sources: list[dict[str, Any]] = meta.get("web_sources") or []
            if web_sources:
                links_html = "".join(
                    f'<div class="source-link-item">[{i}] <a href="{html.escape(src["url"])}" target="_blank" rel="noopener noreferrer">{html.escape(src["title"])}</a></div>'
                    for i, src in enumerate(web_sources, start=1)
                )
                st.markdown(
                    f'<div class="sources-box"><div class="sources-title">Web Search Sources</div>{links_html}</div>',
                    unsafe_allow_html=True,
                )

            render_copy_button(display_text, key=f"msg_{msg.get('id', index)}_{index}", theme_mode=theme_mode)
        else:
            st.markdown(content)


def handle_user_prompt(
    user_query: str,
    settings: Settings,
    chat_service: NvidiaChatService,
    search_service: WebSearchService,
    history_mgr: HistoryManager,
    vector_store: PDFVectorStore,
    model_id: str,
    temperature: float,
    response_style: str,
    web_search_mode: str,
) -> None:
    """Process a user prompt: gather PDF/web context, stream NVIDIA response, and persist to SQLite."""
    if is_empty_message(user_query):
        st.warning("Please enter a non-empty message.")
        return

    conv_id = st.session_state.active_conversation_id
    prior_history = history_mgr.get_messages(conv_id)

    # Save and render user message immediately
    user_msg = history_mgr.save_message(conv_id, "user", user_query.strip())
    render_message(user_msg, index=len(prior_history), theme_mode=st.session_state.theme_mode)

    # Prepare optional PDF retrieval & Tavily web search context
    pdf_matches: list[dict[str, Any]] = []
    web_results: list[dict[str, Any]] = []
    used_pdf = False
    used_web_search = False
    notices: list[str] = []

    with st.chat_message("assistant", avatar="🤖"):
        status_placeholder = st.empty()

        # 1. PDF semantic retrieval via FAISS
        if vector_store.chunk_count > 0:
            status_placeholder.info("Searching uploaded PDF documents...")
            try:
                pdf_matches = vector_store.search(user_query, top_k=4)
                used_pdf = len(pdf_matches) > 0
            except EmbeddingServiceError as exc:
                notices.append(f"PDF search skipped: {exc}")

        # 2. Tavily web search
        trigger_web = False
        if web_search_mode == "Always On":
            trigger_web = True
        elif web_search_mode == "Auto" and WebSearchService.should_auto_search(user_query):
            trigger_web = True

        if trigger_web:
            if not search_service.is_configured:
                if web_search_mode == "Always On":
                    notices.append("Web search is enabled, but `TAVILY_API_KEY` is not configured in `.env`.")
            else:
                status_placeholder.info("Searching the web via Tavily...")
                try:
                    web_results = search_service.search(user_query, max_results=5)
                    used_web_search = len(web_results) > 0
                except WebSearchError as exc:
                    notices.append(f"Web search unavailable: {exc}")

        pdf_context = PDFVectorStore.format_pdf_context(pdf_matches)
        web_context = WebSearchService.format_search_context(web_results)

        messages_payload = chat_service.build_messages(
            history=prior_history,
            user_query=user_query,
            response_style=response_style,
            model_id=model_id,
            web_context=web_context,
            pdf_context=pdf_context,
        )

        badges: list[str] = []
        if used_web_search:
            badges.append('<span class="msg-badge">🌐 Web Search Used</span>')
        if used_pdf:
            badges.append('<span class="msg-badge msg-badge-pdf">📄 PDF Context Used</span>')

        now_label = format_timestamp(utc_now_iso())
        st.markdown(
            f'<div class="msg-meta"><span class="msg-author">NVIDIA AI</span><span>• {html.escape(now_label)}</span>{"".join(badges)}</div>',
            unsafe_allow_html=True,
        )

        for note in notices:
            st.warning(note)

        status_placeholder.info("Generating response...")
        response_placeholder = st.empty()
        full_response = ""

        try:
            for token in chat_service.stream_response(
                messages=messages_payload,
                model_id=model_id,
                temperature=temperature,
            ):
                if not full_response:
                    status_placeholder.empty()
                full_response += token
                _, visible_partial = split_thinking_and_answer(full_response)
                response_placeholder.markdown((visible_partial or full_response) + "▌")

            status_placeholder.empty()
            thinking, final_answer = split_thinking_and_answer(full_response)
            clean_output = final_answer or full_response.strip()

            if not clean_output:
                clean_output = "I could not generate a response. Please try rephrasing your question."

            response_placeholder.markdown(clean_output)

            if thinking:
                with st.expander("View model reasoning", expanded=False):
                    st.markdown(thinking)

            metadata = {
                "model": model_id,
                "used_web_search": used_web_search,
                "used_pdf": used_pdf,
                "web_sources": [
                    {"title": s["title"], "url": s["url"]} for s in web_results
                ],
                "pdf_citations": [
                    {
                        "source_name": m["source_name"],
                        "page_number": m["page_number"],
                    }
                    for m in pdf_matches
                ],
            }
            history_mgr.save_message(conv_id, "assistant", full_response.strip(), metadata=metadata)
            st.rerun()

        except ChatServiceError as exc:
            status_placeholder.empty()
            response_placeholder.error(str(exc))


def main() -> None:
    settings = get_settings()
    db = get_db_manager(str(settings.sqlite_db_path))
    history_mgr = HistoryManager(db, settings)
    chat_service = NvidiaChatService(settings)
    search_service = WebSearchService(settings)

    init_session_state(settings, history_mgr)
    load_css(st.session_state.theme_mode)

    key_fingerprint = (
        hashlib.sha256(settings.nvidia_api_key.encode("utf-8")).hexdigest()[:12]
        if settings.has_nvidia_key
        else "missing"
    )
    nvidia_ok, nvidia_status_msg, live_model_ids = check_nvidia_status_cached(
        settings.nvidia_base_url, key_fingerprint
    )
    available_models = chat_service.get_available_models(live_model_ids)
    model_ids = [m.model_id for m in available_models]
    model_labels = {m.model_id: f"{m.display_name} ({m.model_id})" for m in available_models}

    if st.session_state.selected_model not in model_ids:
        st.session_state.selected_model = model_ids[0]

    conv_id = st.session_state.active_conversation_id
    vector_store = get_vector_store(settings, conv_id)

    # =========================================================================
    # Sidebar: New Chat, History, PDF Upload, Web Search, and AI Settings
    # =========================================================================
    with st.sidebar:
        st.markdown("### 💬 NVIDIA AI Chatbot")

        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("＋ New Chat", type="primary", use_container_width=True):
                new_conv = history_mgr.create_chat(model=st.session_state.selected_model)
                st.session_state.active_conversation_id = new_conv["id"]
                st.session_state.pending_prompt = None
                st.rerun()
        with col_clear:
            if st.button("🧹 Clear Chat", use_container_width=True):
                history_mgr.clear_chat_context(conv_id)
                st.rerun()

        # --- Chat History ---
        st.markdown('<div class="sidebar-section-label">Chat History</div>', unsafe_allow_html=True)
        conversations = history_mgr.list_chats(limit=30)
        for conv in conversations:
            is_active = conv["id"] == conv_id
            title = truncate_text(conv.get("title") or "New Chat", 28)
            prefix = "▶ " if is_active else ""
            c1, c2 = st.columns([0.82, 0.18])
            with c1:
                if st.button(
                    f"{prefix}{title}",
                    key=f"conv_{conv['id']}",
                    use_container_width=True,
                    type="secondary",
                ):
                    st.session_state.active_conversation_id = conv["id"]
                    if conv.get("model") in model_ids:
                        st.session_state.selected_model = conv["model"]
                    st.rerun()
            with c2:
                if st.button("🗑", key=f"del_{conv['id']}", help="Delete conversation", use_container_width=True):
                    history_mgr.delete_chat(conv["id"])
                    st.session_state.get("vector_stores", {}).pop(conv["id"], None)
                    if conv["id"] == conv_id:
                        next_conv = history_mgr.ensure_conversation(None, model=st.session_state.selected_model)
                        st.session_state.active_conversation_id = next_conv["id"]
                    st.rerun()

        # --- PDF Upload & Knowledge Base ---
        st.markdown('<div class="sidebar-section-label">PDF Document Chat</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            f"Upload PDF (max {settings.max_pdf_size_mb} MB)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{conv_id}",
        )

        if uploaded_files:
            for up_file in uploaded_files:
                file_bytes = up_file.getvalue()
                token = f"{conv_id}:{up_file.name}:{len(file_bytes)}:{hashlib.md5(file_bytes).hexdigest()[:8]}"
                if token in st.session_state.processed_upload_tokens:
                    continue

                with st.spinner(f"Processing {up_file.name}..."):
                    try:
                        extraction = process_pdf_file(
                            filename=up_file.name,
                            file_bytes=file_bytes,
                            upload_dir=settings.upload_dir,
                            conversation_id=conv_id,
                            max_size_mb=settings.max_pdf_size_mb,
                        )
                        if extraction.is_scanned:
                            st.warning(extraction.warning_message)
                            st.session_state.processed_upload_tokens.add(token)
                        else:
                            added = vector_store.add_chunks(extraction.chunks)
                            db.add_document(
                                conversation_id=conv_id,
                                filename=extraction.filename,
                                file_path=str(extraction.saved_path),
                                num_pages=extraction.num_pages,
                                num_chunks=added,
                            )
                            st.session_state.processed_upload_tokens.add(token)
                            st.success(
                                f"Indexed `{extraction.filename}` ({extraction.num_pages} pages, {added} chunks)."
                            )
                    except (PDFProcessingError, EmbeddingServiceError) as exc:
                        st.error(str(exc))

        docs = db.get_documents(conv_id)
        if docs:
            for doc in docs:
                st.markdown(
                    f"""
                    <div class="doc-pill">
                      <strong>📄 {html.escape(doc['filename'])}</strong>
                      <div class="doc-pill-sub">{doc['num_pages']} pages • {doc['num_chunks']} chunks indexed</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if st.button("Remove Uploaded PDFs", use_container_width=True):
                history_mgr.clear_documents(conv_id)
                st.session_state.get("vector_stores", {}).pop(conv_id, None)
                st.rerun()

        # --- Web Search Settings ---
        st.markdown('<div class="sidebar-section-label">Web Search (Tavily)</div>', unsafe_allow_html=True)
        search_options = ["Auto", "Always On", "Off"]
        st.session_state.web_search_mode = st.radio(
            "Web search mode",
            options=search_options,
            index=search_options.index(st.session_state.web_search_mode),
            horizontal=True,
            help="Auto searches Tavily for current/time-sensitive queries. Always On searches every turn.",
        )

        # --- AI Response Settings ---
        st.markdown('<div class="sidebar-section-label">AI Response Settings</div>', unsafe_allow_html=True)
        selected_model = st.selectbox(
            "NVIDIA Model",
            options=model_ids,
            index=model_ids.index(st.session_state.selected_model),
            format_func=lambda mid: model_labels.get(mid, mid),
        )
        if selected_model != st.session_state.selected_model:
            st.session_state.selected_model = selected_model
            db.update_conversation_model(conv_id, selected_model)

        model_spec = settings.get_model_spec(selected_model)
        st.caption(model_spec.description)

        temperature = st.slider(
            "Creativity (Temperature)",
            min_value=float(model_spec.min_temperature),
            max_value=float(model_spec.max_temperature),
            value=float(model_spec.default_temperature),
            step=0.05,
            help=f"Supported range for this model: {model_spec.min_temperature} – {model_spec.max_temperature}",
        )

        st.session_state.response_style = st.radio(
            "Answer Detail",
            options=["Concise", "Detailed"],
            index=0 if st.session_state.response_style == "Concise" else 1,
            horizontal=True,
        )

        theme_choice = st.radio(
            "Theme",
            options=["Light", "Dark"],
            index=0 if st.session_state.theme_mode == "Light" else 1,
            horizontal=True,
        )
        if theme_choice != st.session_state.theme_mode:
            st.session_state.theme_mode = theme_choice
            st.rerun()

        if st.button("🔄 Refresh API Status", use_container_width=True):
            check_nvidia_status_cached.clear()
            st.rerun()

    # =========================================================================
    # Main Chat Area
    # =========================================================================
    render_header(
        active_model_name=model_spec.display_name,
        nvidia_ok=nvidia_ok,
        nvidia_status_msg=nvidia_status_msg,
        tavily_ok=search_service.is_configured,
    )

    if not settings.has_nvidia_key:
        st.warning(
            "**NVIDIA_API_KEY is not configured.** Copy `.env.example` to `.env`, add your NVIDIA API key "
            "from [build.nvidia.com](https://build.nvidia.com/), and click **Refresh API Status** in the sidebar."
        )

    messages = history_mgr.get_messages(conv_id)
    if not messages:
        render_welcome_screen()
    else:
        for idx, msg in enumerate(messages):
            render_message(msg, index=idx, theme_mode=st.session_state.theme_mode)

    prompt_from_button = st.session_state.pending_prompt
    if prompt_from_button:
        st.session_state.pending_prompt = None
        handle_user_prompt(
            user_query=prompt_from_button,
            settings=settings,
            chat_service=chat_service,
            search_service=search_service,
            history_mgr=history_mgr,
            vector_store=vector_store,
            model_id=selected_model,
            temperature=temperature,
            response_style=st.session_state.response_style,
            web_search_mode=st.session_state.web_search_mode,
        )

    user_input = st.chat_input("Ask anything, search the web, or ask about your uploaded PDF...")
    if user_input is not None:
        handle_user_prompt(
            user_query=user_input,
            settings=settings,
            chat_service=chat_service,
            search_service=search_service,
            history_mgr=history_mgr,
            vector_store=vector_store,
            model_id=selected_model,
            temperature=temperature,
            response_style=st.session_state.response_style,
            web_search_mode=st.session_state.web_search_mode,
        )


if __name__ == "__main__":
    main()
