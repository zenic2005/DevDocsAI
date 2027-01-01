"""DevDocs AI — Streamlit frontend for the existing LangChain RAG backend.

Place this file in the project root, alongside config.py and src/.
"""
import html
import os
import json
import time
from datetime import datetime, timezone
from uuid import uuid4
from urllib.parse import urlsplit

import streamlit as st

st.set_page_config(
    page_title="DevDocs AI",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Original TSX design tokens: main, sidebar, card, primary, secondary,
# border, text, muted, code, success.
THEMES = {
    "indigo": ("Midnight Indigo", "#090E1A", "#111827", "#151E30", "#6366F1", "#818CF8", "#334155", "#E2E8F0", "#94A3B8", "#050914", "#34D399"),
    "emerald": ("Emerald Terminal", "#06110D", "#0A1B14", "#0F251C", "#10B981", "#34D399", "#1F4536", "#ECFDF5", "#86EFAC", "#030A07", "#34D399"),
    "rose": ("Cyber Rose", "#0F0A14", "#181020", "#22162E", "#EC4899", "#F472B6", "#3D2752", "#FDF2F8", "#C4B5FD", "#08050B", "#34D399"),
    "amber": ("Amber Forge", "#0E0B08", "#17120D", "#221A12", "#F59E0B", "#FBBF24", "#423322", "#FFFBEB", "#D6C7B2", "#070503", "#34D399"),
    "cyan": ("Arctic Cyan", "#061018", "#0B1926", "#102334", "#06B6D4", "#22D3EE", "#1E3D59", "#ECFEFF", "#93C5FD", "#03080D", "#34D399"),
}
ALL = "All Documentation"
LIBRARIES = [ALL, "FastAPI", "Python", "Pandas", "Streamlit"]
FEATURES = [
    ("explore", "Explore APIs", "Inspect endpoints, parameters, return types, and official signatures.", "search", "FastAPI", "How do I define path and query parameters with validation in FastAPI?", "Explain the main APIs in {library} with a simple example."),
    ("concepts", "Learn Concepts", "Understand core architecture, concurrency models, and best practices.", "menu_book", "Python", "Explain how Python asyncio event loop handles concurrent tasks.", "Explain the core concepts and best practices of {library}."),
    ("debug", "Debug Errors", "Troubleshoot stack traces, type mismatches, and runtime warnings.", "bug_report", "Pandas", "Why do I get SettingWithCopyWarning in Pandas and how do I fix it?", "What common errors occur when using {library}, and how do I fix them?"),
    ("generate", "Generate Code", "Produce clean, idiomatic snippets grounded in official documentation.", "terminal", "Streamlit", "Show me a Streamlit app template with sidebar filters and cached CSV loading.", "Show me a simple working code example using {library}."),
]
SUGGESTIONS = [
    ("FastAPI GET endpoint", "How do I create a GET endpoint with query parameters in FastAPI?", "FastAPI"),
    ("Pandas groupby aggregation", "How do I use groupby with multiple aggregations in Pandas?", "Pandas"),
    ("Python async/await", "How does asyncio.gather work for running concurrent coroutines in Python?", "Python"),
    ("Streamlit caching", "What is the difference between @st.cache_data and @st.cache_resource?", "Streamlit"),
]

# BACKEND INTEGRATION — no FastAPI server or demo answers required.
# If your function has another name/signature, change ask_backend() here only.
@st.cache_resource(show_spinner=False)
def get_backend():
    from src.rag_chain import answer_question
    from src.vector_store import load_vector_store
    return answer_question, load_vector_store


@st.cache_data(show_spinner=False, ttl=60)
def get_index_info():
    """Read real index metadata; never fabricate counts or indexed libraries."""
    import config
    _, load_vector_store = get_backend()
    store = load_vector_store()
    records = store.get(include=["metadatas"])
    metadata = records.get("metadatas") or []
    ids = records.get("ids") or []
    # Preserve original metadata labels for case-sensitive Chroma filters.
    names = {}
    pages = set()
    for item in metadata:
        item = item or {}
        lib = str(item.get("library") or "").strip()
        if lib:
            names.setdefault(lib.casefold(), lib)
        page = item.get("source") or item.get("url")
        if page:
            pages.add(str(page))
    return {
        "libraries": names,
        "pages": len(pages),
        "chunks": len(ids),
        "embedding": str(getattr(config, "EMBEDDING_MODEL", "Not configured")),
        "llm": str(getattr(config, "LLM_MODEL", "Not configured")),
        "top_k": str(getattr(config, "TOP_K", "Not configured")),
    }


def normalize_sources(records):
    """Accept source dictionaries, URL strings, or LangChain Documents."""
    result, seen = [], set()
    for item in records or []:
        if isinstance(item, str):
            title, url = item, item
        else:
            data = item if isinstance(item, dict) else getattr(item, "metadata", {})
            url = str(data.get("url") or data.get("source") or "")
            title = str(data.get("title") or url or "Documentation")
        key = url or title
        if key not in seen:
            result.append({"title": title, "url": url})
            seen.add(key)
    return result


def ask_backend(question, library, indexed):
    answer_question, _ = get_backend()
    # All Documentation means retrieval without a library filter.
    backend_library = None if library == ALL else indexed.get(library.casefold())
    if library != ALL and backend_library is None:
        raise ValueError(f"{library} is not indexed. Select an indexed library.")
    response = answer_question(question, library=backend_library)
    if isinstance(response, dict):
        answer = response.get("answer", response.get("result", ""))
        sources = response.get("sources", response.get("source_documents", []))
    elif isinstance(response, str):
        answer, sources = response, []
    else:
        answer, sources = getattr(response, "content", ""), []
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("The RAG chain returned an empty answer.")
    return answer, normalize_sources(sources)


# SESSION STATE — conversations are independent; RAG queries are standalone.
s = st.session_state
for key, default in {
    "theme": "indigo", "library": ALL, "conversations": {},
    "active_id": None, "pending": None,
}.items():
    if key not in s:
        s[key] = default


def now():
    return datetime.now(timezone.utc).isoformat()


def set_theme(theme):
    s.theme = theme


def new_chat():
    s.active_id = None
    s.pending = None


def select_library(library):
    s.library = library
    if s.active_id in s.conversations:
        s.conversations[s.active_id]["library"] = library


def open_chat(chat_id):
    s.active_id = chat_id
    s.library = s.conversations[chat_id]["library"]
    s.pending = None


def delete_chat(chat_id):
    if s.active_id == chat_id:
        new_chat()
    s.conversations.pop(chat_id, None)


def queue_question(question, library=None):
    question = question.strip()
    if not question or s.pending:
        return
    lib = library or s.library
    select_library(lib)
    if s.active_id not in s.conversations:
        s.active_id = uuid4().hex
        s.conversations[s.active_id] = {
            "id": s.active_id, "title": question[:42] + ("…" if len(question) > 42 else ""),
            "library": lib, "messages": [], "updatedAt": now(),
        }
    chat = s.conversations[s.active_id]
    chat["messages"].append({
        "id": uuid4().hex, "role": "user", "content": question,
        "library": lib, "timestamp": now(),
    })
    chat["updatedAt"] = now()
    s.pending = {"chat_id": s.active_id, "question": question, "library": lib}


def retry_answer(chat_id, message_id, question, library):
    if s.pending:
        return
    chat = s.conversations[chat_id]
    # Remove only the failed answer; do not duplicate the user message.
    chat["messages"] = [m for m in chat["messages"] if m["id"] != message_id]
    s.pending = {"chat_id": chat_id, "question": question, "library": library}


def refresh_index():
    get_index_info.clear()
    get_backend.clear()


def escaped(value):
    return html.escape(str(value), quote=True)


# THEME + CSS — all five palettes change the entire UI, not just accent colors.
def apply_theme():
    values = THEMES[s.theme]
    name, *colors = values
    tokens = ("main", "sidebar", "card", "primary", "secondary", "border", "text", "muted", "code", "success")
    css_variables = "".join(f"--dd-{key}:{color};" for key, color in zip(tokens, colors))
    swatches = ""
    for location in ("sidebar", "header"):
        for theme_id, palette in THEMES.items():
            size = "25px" if location == "sidebar" else "17px"
            outline = "2px solid var(--dd-text)" if theme_id == s.theme else "none"
            swatches += f"""
            .st-key-swatch-{location}-{theme_id} button {{
              background:{palette[4]} !important; border:0 !important;
              outline:{outline}; outline-offset:2px; min-height:0 !important;
              width:{size} !important; height:{size} !important;
              padding:0 !important; border-radius:50% !important;
              margin:4px auto; display:block;
            }}
            .st-key-swatch-{location}-{theme_id} button p {{font-size:0!important;}}
            .st-key-swatch-{location}-{theme_id} button:hover {{transform:scale(1.12);}}
            """
    st.markdown("<style>:root{" + css_variables + "}" + CSS + swatches + "</style>", unsafe_allow_html=True)


CSS = """
.stApp {background:var(--dd-main); color:var(--dd-text); font-family:Inter,system-ui,sans-serif;}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background:var(--dd-main); color:var(--dd-text);}
[data-testid="stHeader"] {background:var(--dd-main); height:2.5rem;}
[data-testid="stToolbar"] {display:none;}
[data-testid="stSidebar"][aria-expanded="true"] {width:280px; min-width:280px;}
[data-testid="stSidebar"] {background:var(--dd-sidebar); border-right:1px solid var(--dd-border);}
[data-testid="stSidebar"] .stMainBlockContainer,
[data-testid="stSidebarContent"] {background:var(--dd-sidebar);}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding:0.8rem 0.85rem 1rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:0.42rem;}
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {gap:0.35rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {font-size:0.79rem;}
[data-testid="stMainBlockContainer"] {max-width:none; padding:2.8rem 1.4rem 1rem;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {gap:1rem;}
.stMarkdown, .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stMarkdown h4, .stMarkdown li, .stMarkdown td, .stMarkdown th {color:var(--dd-text);}
.stMarkdown a {color:var(--dd-secondary);}
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
  color:var(--dd-text); background:var(--dd-card); border-color:var(--dd-border);
}
[data-testid="stForm"] {border-color:var(--dd-border);}
[data-testid="stFormSubmitButton"] button {
  background:var(--dd-primary); color:white; border:1px solid var(--dd-border); border-radius:8px;
}
.stCaption, [data-testid="stCaptionContainer"] {color:var(--dd-muted)!important;}
.stButton button, .stDownloadButton button, .stLinkButton a, [data-testid="stPopoverButton"] {
  background:var(--dd-card); border:1px solid var(--dd-border); border-radius:8px;
  color:var(--dd-text); min-height:36px; box-shadow:none;
}
.stButton button p, .stDownloadButton button p, [data-testid="stPopoverButton"] p {color:inherit; font-size:0.82rem;}
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover,
[data-testid="stPopoverButton"]:hover {border-color:var(--dd-secondary); color:var(--dd-secondary);}
.stButton button:focus-visible {outline:2px solid var(--dd-secondary);}
.stButton button:disabled {opacity:0.42; color:var(--dd-muted);}
.st-key-new-chat button {background:var(--dd-primary)!important; color:#fff!important; border:0;}
.st-key-library-list .stButton button, .st-key-history-list .stButton button {
  background:transparent; border-color:transparent; justify-content:flex-start;
  text-align:left; min-height:31px; padding:0.28rem 0.5rem;
}
.st-key-lib-active button, .st-key-chat-active button {
  background:var(--dd-card)!important; border-color:var(--dd-border)!important;
  color:var(--dd-text)!important;
}
.st-key-library-list .stButton button p, .st-key-history-list .stButton button p {font-size:0.75rem;}
.st-key-history-list .st-key-trash button {justify-content:center;}
.dd-section {font-size:10.5px; letter-spacing:.085em; text-transform:uppercase; font-weight:650;
 color:var(--dd-muted); margin:12px 0 4px; display:flex; gap:7px; align-items:center;}
.dd-brand {display:flex; gap:10px; align-items:center; padding:2px 0 10px;}
.dd-logo {width:35px; height:35px; flex-shrink:0; display:grid; place-items:center;
 background:var(--dd-primary); border-radius:9px; color:#fff; font-family:monospace; font-weight:700;}
.dd-brand-name {font-weight:700; font-size:15px; line-height:1.3;}
.dd-brand-sub {color:var(--dd-muted); font-size:10.5px;}
.dd-empty {border:1px dashed var(--dd-border); border-radius:7px; padding:12px 4px; text-align:center; color:var(--dd-muted); font-size:11px;}
.dd-kb {background:var(--dd-card); border:1px solid var(--dd-border); border-radius:9px; padding:11px; margin-top:9px;}
.dd-kb h4 {margin:0 0 9px; font-size:11px; letter-spacing:.06em; text-transform:uppercase;}
.dd-stat {display:flex; justify-content:space-between; gap:6px; font-size:11px; margin:5px 0; align-items:flex-start;}
.dd-stat span {color:var(--dd-muted);}
.dd-stat b {font-family:monospace; color:var(--dd-text); text-align:right; overflow-wrap:anywhere;}
.dd-models {border-top:1px solid var(--dd-border); padding-top:8px; margin-top:9px; font-size:10.5px;
 color:var(--dd-muted); font-family:monospace; overflow-wrap:anywhere;}
.dd-credit {text-align:center; color:var(--dd-muted); font-size:11px; margin-top:8px;}
.st-key-topbar {border-bottom:1px solid var(--dd-border); padding-bottom:10px;}
.st-key-topbar [data-testid="stHorizontalBlock"] {align-items:center;}
.dd-top-title {display:flex; align-items:center; gap:9px; font-size:14px; font-weight:600; flex-wrap:wrap;}
.dd-top-title span:first-child {overflow-wrap:anywhere;}
.dd-tag, .dd-pill {border:1px solid var(--dd-border); color:var(--dd-secondary); background:var(--dd-card);
 border-radius:6px; padding:3px 8px; font-size:11px; font-weight:500;}
.st-key-workspace {max-width:768px; width:100%; margin:0 auto;}
.st-key-welcome {padding-top:clamp(18px,8vh,86px);}
.dd-hero {text-align:center;}
.dd-pill {display:inline-block; border-radius:999px; padding:5px 13px; margin-bottom:13px; font-size:12px;}
.dd-hero h1 {font-size:clamp(31px,4.4vw,48px); line-height:1.15; font-weight:720; letter-spacing:-.04em;
 margin:0; padding:0; color:var(--dd-text);}
.dd-hero p {font-size:15px; margin:13px 0 25px; color:var(--dd-muted);}
.st-key-feature-grid [data-testid="stHorizontalBlock"] {gap:13px;}
.st-key-feature-grid .stButton button {width:100%; min-height:113px; justify-content:flex-start;
 align-items:flex-start; padding:15px; text-align:left; border-radius:12px; transition:transform .15s, border-color .15s;}
.st-key-feature-grid .stButton button:hover {transform:translateY(-2px);}
.st-key-feature-grid .stButton button [data-testid="stMarkdownContainer"] {text-align:left;}
.st-key-feature-grid .stButton button p {font-size:12px; line-height:1.55; color:var(--dd-muted); margin:0;}
.st-key-feature-grid .stButton button strong {font-size:14px; color:var(--dd-text);}
.st-key-feature-grid .stButton button [data-testid="stIconMaterial"] {color:var(--dd-secondary);}
.dd-try {font-size:12px; font-weight:600; color:var(--dd-muted); margin:10px 0 2px; text-align:center;}
.st-key-suggestions .stButton button {border-radius:999px; min-height:30px; padding:4px 7px; background:transparent;}
.st-key-suggestions .stButton button p {font-size:11px; color:var(--dd-muted);}
[data-testid="stChatMessage"] {background:transparent; border:0; padding:11px 0; gap:12px;}
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {min-width:0;}
[data-testid="stChatMessageAvatarUser"] {background:var(--dd-card); color:var(--dd-text);}
[data-testid="stChatMessageAvatarAssistant"] {background:var(--dd-primary); color:#fff;}
.dd-user {background:var(--dd-card); border:1px solid var(--dd-border); border-radius:12px;
 padding:13px 15px; color:var(--dd-text); white-space:pre-wrap; overflow-wrap:anywhere;}
.dd-msg-label {font-size:12px; font-weight:650; margin-bottom:6px; color:var(--dd-secondary);}
.dd-time {font-size:11px; color:var(--dd-muted); margin:7px 0;}
[data-testid="stCode"], [data-testid="stCodeBlock"] {background:var(--dd-code)!important; border:1px solid var(--dd-border); border-radius:8px;}
.stMarkdown :not(pre)>code {background:var(--dd-card); color:var(--dd-secondary);}
[data-testid="stExpander"] details {border:1px solid var(--dd-border); border-radius:8px; background:var(--dd-card);}
[data-testid="stExpander"] summary {color:var(--dd-text);}
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {background:var(--dd-main)!important;}
[data-testid="stBottomBlockContainer"] {max-width:800px; margin:0 auto; padding-top:8px;}
[data-testid="stChatInput"] {border:1px solid var(--dd-border)!important; border-radius:12px; background:var(--dd-card)!important;}
[data-testid="stChatInput"] textarea {background:var(--dd-card)!important; color:var(--dd-text)!important;}
[data-testid="stChatInput"] textarea::placeholder {color:var(--dd-muted);}
[data-testid="stChatInputSubmitButton"] {background:var(--dd-primary); color:white; border-radius:8px;}
[data-testid="stChatInputSubmitButton"]:disabled {opacity:.35;}
[role="dialog"], [data-testid="stPopoverBody"] {background:var(--dd-sidebar); color:var(--dd-text);}
hr {border-color:var(--dd-border);}
@media (max-width:700px) {
 [data-testid="stMainBlockContainer"] {padding:3rem .8rem 1rem;}
 .st-key-topbar .st-key-header-palette {display:none;}
 .dd-hero h1 {font-size:32px;}
 .st-key-welcome {padding-top:22px;}
 .st-key-feature-grid [data-testid="stHorizontalBlock"], .st-key-suggestions [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
 .st-key-feature-grid [data-testid="stColumn"] {min-width:100%!important; flex:1 1 100%!important;}
 .st-key-suggestions [data-testid="stColumn"] {min-width:45%!important; flex:1 1 45%!important;}
}
"""

apply_theme()

# INDEX STATUS — the layout is also available when the backend is not ready.
index_error = None
try:
    index = get_index_info()
except Exception as exc:
    index_error = f"{type(exc).__name__}: {exc}"
    index = {"libraries": {}, "pages": 0, "chunks": 0, "embedding": "Unavailable", "llm": "Unavailable", "top_k": "Unavailable"}
indexed = index["libraries"]
ready = index_error is None and index["chunks"] > 0
# Include extra indexed frameworks if the user expands their documents.
choices = LIBRARIES + [label for label in indexed.values() if label.casefold() not in {name.casefold() for name in LIBRARIES}]
if s.library != ALL and s.library.casefold() not in indexed:
    select_library(ALL)


def section(title):
    st.markdown(f'<div class="dd-section">{escaped(title)}</div>', unsafe_allow_html=True)


def palette_buttons(location):
    columns = st.columns(5, gap="small")
    for col, (theme_id, values) in zip(columns, THEMES.items()):
        with col, st.container(key=f"swatch-{location}-{theme_id}"):
            st.button(values[0], key=f"theme-{location}-{theme_id}", help=values[0],
                      on_click=set_theme, args=(theme_id,))


def render_settings(location):
    st.markdown("**Backend settings**")
    st.caption("Direct Python integration · LangChain / Chroma")
    st.write("Index status:", "Ready" if ready else "Not ready")
    st.write("Language model:", index["llm"])
    st.write("Embedding model:", index["embedding"])
    st.write("Retrieved chunks (TOP_K):", index["top_k"])
    if index_error:
        st.error(index_error)
    st.caption("Start Ollama if your existing RAG chain uses a local Ollama model.")
    st.button("Refresh documentation index", key=f"refresh-index-{location}", icon=":material/refresh:", on_click=refresh_index, use_container_width=True)


def markdown_export(chat):
    lines = ["# " + chat["title"], "", "Library: " + chat["library"], ""]
    for message in chat["messages"]:
        lines += ["## " + ("You" if message["role"] == "user" else "DevDocs AI"), "", message["content"], ""]
        if message.get("sources"):
            lines += ["**Sources**", ""]
            for source in message["sources"]:
                lines.append(f"- {source['title']}: {source['url']}")
            lines.append("")
    return "\n".join(lines)


# SIDEBAR
with st.sidebar:
    st.markdown('''<div class="dd-brand"><div class="dd-logo">&lt;/&gt;</div><div><div class="dd-brand-name">DevDocs AI</div><div class="dd-brand-sub">RAG Assistant</div></div></div>''', unsafe_allow_html=True)
    with st.container(key="new-chat"):
        st.button("New Conversation", icon=":material/add:", key="new-conversation", on_click=new_chat, use_container_width=True)
    section("Theme Palette")
    palette_buttons("sidebar")
    st.caption(THEMES[s.theme][0])
    # Dynamic documentation ingestion: uses your existing Chroma index.
    with st.expander("Add Documentation", expanded=False):
        if os.getenv("DEVDOCS_ENABLE_WEB_INGEST", "") != "1":
            st.caption("Web ingestion is disabled. Enable it for trusted local use as described in the README.")
        else:
            with st.form("add-documentation-form", clear_on_submit=False):
                requested_library = st.text_input("Library or PyPI package name", placeholder="e.g. requests")
                raw_urls = st.text_area(
                    "Documentation URLs (optional)",
                    placeholder="https://requests.readthedocs.io/en/latest/user/quickstart/",
                    help="One public HTTPS documentation page per line; leave blank to try PyPI's listed documentation URL. Maximum 8 pages.",
                )
                add_docs = st.form_submit_button("Index Documentation", use_container_width=True)
            if add_docs:
                if not requested_library.strip():
                    st.error("Please enter a library name.")
                else:
                    try:
                        from src.web_document_loader import add_library_documentation
                        library_name = indexed.get(requested_library.strip().casefold(), requested_library.strip())
                        with st.spinner("Downloading, splitting and indexing documentation…"):
                            report = add_library_documentation(library_name, raw_urls.splitlines())
                        s["ingestion_notice"] = report
                        refresh_index()
                        new_chat()
                        s.library = report["library"]
                        st.rerun()
                    except Exception as exc:
                        # A write error can happen after some chunks were added.
                        get_index_info.clear()
                        st.error(f"Indexing failed: {type(exc).__name__}: {exc}")
                        st.caption("Check your URLs, local embedding model and vector database, then retry.")
        if s.get("ingestion_notice"):
            report = s["ingestion_notice"]
            st.success(f"{report['library']}: {report['pages']} page(s), {report['chunks']} chunk(s) submitted to the index.")
            with st.container(key="ingested-pages"):
                for url in report["urls"]:
                    st.caption(url)
    section("Documentation")
    with st.container(key="library-list"):
        for lib in choices:
            available = lib == ALL or lib.casefold() in indexed
            selected = lib == s.library
            # Each wrapper key is distinct; the selected row receives a separate class.
            with st.container(key="lib-active" if selected else f"lib-{choices.index(lib)}"):
                label = lib if lib == ALL else f"{lib}  ·  {'Indexed' if available else 'N/A'}"
                st.button(label, key=f"choose-library-{lib}", icon=":material/layers:" if lib == ALL else None,
                          on_click=select_library, args=(lib,), disabled=not available, use_container_width=True)
    section("History")
    with st.container(key="history-list"):
        if not s.conversations:
            st.markdown('<div class="dd-empty">No conversations yet</div>', unsafe_allow_html=True)
        for chat in sorted(s.conversations.values(), key=lambda item: item["updatedAt"], reverse=True):
            cid = chat["id"]
            title_col, delete_col = st.columns([5, 1], gap="small")
            with title_col, st.container(key="chat-active" if cid == s.active_id else f"chat-{cid}"):
                st.button(chat["title"], key=f"history-{cid}", help=chat["title"], on_click=open_chat, args=(cid,), use_container_width=True)
            with delete_col:
                st.button("", icon=":material/delete_outline:", key=f"delete-{cid}", help="Delete conversation", on_click=delete_chat, args=(cid,))
    metrics = [
        ("Indexed libraries", len(indexed) if not index_error else "—"),
        ("Unique pages", f"{index['pages']:,}" if not index_error else "—"),
        ("Indexed chunks", f"{index['chunks']:,}" if not index_error else "—"),
        ("Selected", "All" if s.library == ALL else s.library),
    ]
    stat_html = "".join(f'<div class="dd-stat"><span>{escaped(k)}</span><b>{escaped(v)}</b></div>' for k, v in metrics)
    st.markdown(f'''<div class="dd-kb"><h4>Knowledge Base</h4>{stat_html}<div class="dd-models">CPU · {escaped(index["embedding"])}<br>AI · {escaped(index["llm"])}</div></div>''', unsafe_allow_html=True)
    status_color = "var(--dd-success)" if ready else "#F59E0B"
    status = "Documentation index ready" if ready else "Backend / index not ready"
    st.markdown(f'<div style="font-size:11px;padding:3px 2px;color:{status_color}">● &nbsp;{status}</div>', unsafe_allow_html=True)
    with st.popover("Backend Settings", icon=":material/settings:", use_container_width=True):
        render_settings("sidebar")
    active = s.conversations.get(s.active_id)
    if active:
        with st.popover("Export Conversation", icon=":material/download:", use_container_width=True):
            st.download_button("Download Markdown (.md)", markdown_export(active), file_name="devdocs-conversation.md", mime="text/markdown", key="export-md", use_container_width=True)
            st.download_button("Download JSON (.json)", json.dumps(active, indent=2, ensure_ascii=False), file_name="devdocs-conversation.json", mime="application/json", key="export-json", use_container_width=True)
    st.markdown('<div class="dd-credit">Built by <b style="color:var(--dd-text)">Zenic Tandel</b></div>', unsafe_allow_html=True)


# TOP HEADER
with st.container(key="topbar"):
    left, middle, right = st.columns([5, 1.6, 1.8], gap="small", vertical_alignment="center")
    with left:
        title = active["title"] if active else "DevDocs AI"
        st.markdown(f'<div class="dd-top-title"><span>{escaped(title)}</span><span class="dd-tag">{escaped(s.library)}</span></div>', unsafe_allow_html=True)
    with middle, st.container(key="header-palette"):
        palette_buttons("header")
    with right:
        with st.popover("API Settings", icon=":material/dns:", use_container_width=True):
            render_settings("header")

if not ready:
    st.warning("The documentation index is not ready. Run your existing indexing script, then use API Settings → Refresh documentation index.")
    if index_error:
        with st.expander("Backend details"):
            st.code(index_error, language="text")


def feature_target(preferred, original_prompt, generic_prompt):
    # A beginner who only indexed FastAPI can still use all four feature cards.
    lib = s.library
    if lib == ALL:
        lib = preferred if preferred.casefold() in indexed else next(iter(indexed.values()), ALL)
    return (original_prompt if lib.casefold() == preferred.casefold() else generic_prompt.format(library=lib)), lib


# WORKSPACE
with st.container(key="workspace"):
    if not active:
        with st.container(key="welcome"):
            st.markdown('''<div class="dd-hero"><div class="dd-pill">✦ &nbsp; Intelligent Developer Documentation Assistant</div><h1>Documentation, simplified.</h1><p>Ask questions. Explore APIs. Build better software.</p></div>''', unsafe_allow_html=True)
            with st.container(key="feature-grid"):
                for start in (0, 2):
                    cols = st.columns(2, gap="small")
                    for col, (fid, title, desc, icon, preferred, original_prompt, generic_prompt) in zip(cols, FEATURES[start:start + 2]):
                        prompt, lib = feature_target(preferred, original_prompt, generic_prompt)
                        with col:
                            st.button(f":material/{icon}:  **{title}**\n\n{desc}", key=f"feature-{fid}", disabled=not ready, on_click=queue_question, args=(prompt, lib), use_container_width=True)
            st.markdown('<div class="dd-try">Try asking</div>', unsafe_allow_html=True)
            with st.container(key="suggestions"):
                cols = st.columns(4, gap="small")
                for col, (label, question, lib) in zip(cols, SUGGESTIONS):
                    with col:
                        st.button(label, key=f"suggest-{lib}", help=question if lib.casefold() in indexed else f"Index {lib} first", disabled=not ready or lib.casefold() not in indexed,
                                  on_click=queue_question, args=(question, lib), use_container_width=True)
    else:
        for message in active["messages"]:
            is_user = message["role"] == "user"
            with st.chat_message(message["role"], avatar=None if is_user else ":material/code:"):
                if is_user:
                    st.markdown(f'<div class="dd-user">{escaped(message["content"])}</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="dd-msg-label">DevDocs AI</div>', unsafe_allow_html=True)
                    if message.get("error"):
                        st.error(message["content"])
                        st.button("Retry answer", key=f'retry-{message["id"]}', icon=":material/refresh:", disabled=not ready or s.pending is not None,
                                  on_click=retry_answer, args=(active["id"], message["id"], message["question"], message["library"]))
                    else:
                        st.markdown(message["content"])
                        st.markdown(f'<div class="dd-time">✓ &nbsp; Generated in {message["seconds"]:.2f}s · {escaped(message["library"])}</div>', unsafe_allow_html=True)
                        if message["sources"]:
                            with st.expander(f'Sources · {len(message["sources"])}'):
                                for source in message["sources"]:
                                    st.text(source["title"])
                                    try:
                                        parsed = urlsplit(source["url"])
                                        is_web = parsed.scheme in ("http", "https") and bool(parsed.netloc)
                                    except ValueError:
                                        is_web = False
                                    if is_web:
                                        st.markdown(f'<a href="{escaped(source["url"])}" target="_blank" rel="noopener noreferrer" style="color:var(--dd-secondary);font-size:13px">Open documentation ↗</a>', unsafe_allow_html=True)
                                    elif source["url"]:
                                        st.caption(source["url"])

    # A pending request comes from a feature card, suggestion, retry, or chat input.
    # One backend call per submission; results stay in session state on reruns.
    if s.pending is not None:
        pending = s.pending.copy()
        start = time.perf_counter()
        result = {
            "id": uuid4().hex, "role": "assistant", "timestamp": now(),
            "question": pending["question"], "library": pending["library"], "sources": [],
        }
        with st.chat_message("assistant", avatar=":material/code:"):
            with st.spinner("Searching documentation and generating answer…"):
                try:
                    answer, sources = ask_backend(pending["question"], pending["library"], indexed)
                    result.update(content=answer, sources=sources, error=False)
                except Exception as exc:
                    result.update(content=f"Could not generate an answer. {type(exc).__name__}: {exc}", error=True)
        result["seconds"] = time.perf_counter() - start
        chat = s.conversations.get(pending["chat_id"])
        if chat:
            chat["messages"].append(result)
            chat["updatedAt"] = now()
        s.pending = None
        st.rerun()


# Native sticky composer at the bottom of the main workspace.
question = st.chat_input(f"Ask about {s.library if s.library != ALL else 'FastAPI, Python, Pandas, or Streamlit'}…",
                         disabled=not ready or s.pending is not None, key="question-input")
if question:
    queue_question(question)
    st.rerun()
