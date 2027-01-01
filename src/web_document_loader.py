"""Load public documentation pages, split, and add to the existing Chroma index.

Use only in a trusted local DevDocs AI installation. This module is intentionally
disabled unless DEVDOCS_ENABLE_WEB_INGEST=1. For public deployment, do not enable
arbitrary URL fetching without additional network controls and authentication.
"""
import hashlib
import ipaddress
import json
import os
import re
import socket
import time
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_PAGES = 8
MAX_CHUNKS = 500
PAGE_BYTES = 2 * 1024 * 1024
JSON_BYTES = 12 * 1024 * 1024
HEADERS = {"User-Agent": "DevDocsAI/1.0 (developer documentation reader)"}


def web_ingestion_enabled():
    return os.getenv("DEVDOCS_ENABLE_WEB_INGEST", "").strip() == "1"


def validate_public_url(url, *, pypi_lookup=False):
    """Basic defense against accidental requests to local/private services."""
    parts = urlsplit(url.strip())
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.port not in (None, 443)
    ):
        raise ValueError("Use a public HTTPS URL with no credentials or custom port.")
    hostname = parts.hostname.rstrip(".").lower()
    # Optional exact-host allowlist for documentation pages, including redirects.
    allowed = {
        item.strip().rstrip(".").lower()
        for item in os.getenv("DEVDOCS_DOC_HOSTS", "").split(",")
        if item.strip()
    }
    if pypi_lookup:
        if hostname != "pypi.org":
            raise ValueError("PyPI lookup redirected to an unexpected host.")
    elif allowed and hostname not in allowed:
        raise ValueError(f"Documentation host is not allowed: {hostname}")
    addresses = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    if not addresses or any(
        not ipaddress.ip_address(item[4][0].split("%")[0]).is_global
        for item in addresses
    ):
        raise ValueError("Local, private and non-public network addresses are not allowed.")
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", parts.query, ""))


def fetch_public(url, *, max_bytes=PAGE_BYTES, pypi_lookup=False):
    """GET one bounded public response; validate every redirect before following."""
    if not web_ingestion_enabled():
        raise RuntimeError("Web ingestion is disabled. Enable it only for trusted local use.")
    started = time.monotonic()
    with requests.Session() as session:
        session.trust_env = False  # Do not inherit proxy credentials or netrc auth.
        for _ in range(5):
            url = validate_public_url(url, pypi_lookup=pypi_lookup)
            with session.get(url, headers=HEADERS, timeout=(5, 15),
                             allow_redirects=False, stream=True) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    target = response.headers.get("Location")
                    if not target:
                        raise ValueError("The documentation URL returned an invalid redirect.")
                    url = urljoin(url, target)
                    continue
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                expected = ("application/json",) if pypi_lookup else ("text/html", "application/xhtml+xml", "text/plain")
                if not any(kind in content_type for kind in expected):
                    raise ValueError(f"Unsupported content type: {content_type or 'unknown'}. Use HTML documentation pages.")
                body = bytearray()
                for block in response.iter_content(chunk_size=16384):
                    if time.monotonic() - started > 30:
                        raise TimeoutError("The documentation request exceeded its time limit.")
                    body.extend(block)
                    if len(body) > max_bytes:
                        raise ValueError("The response is too large. Choose a smaller documentation page.")
                return bytes(body), url, content_type
    raise ValueError("Too many redirects.")


def find_documentation_url(package_name):
    """Look for a documentation link in the package's PyPI project metadata."""
    package_name = package_name.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", package_name):
        raise ValueError("Enter a valid PyPI package name or provide the documentation URLs manually.")
    endpoint = f"https://pypi.org/pypi/{quote(package_name)}/json"
    try:
        raw, _, _ = fetch_public(endpoint, max_bytes=JSON_BYTES, pypi_lookup=True)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            raise ValueError("Package not found on PyPI. Paste its documentation URL manually.") from exc
        raise
    info = json.loads(raw).get("info", {})
    project_urls = info.get("project_urls") or {}
    candidates = [value for label, value in project_urls.items()
                  if "documentation" in label.casefold() or label.casefold().strip() in ("docs", "doc")]
    if info.get("docs_url"):
        candidates.insert(0, info["docs_url"])
    for url in candidates:
        if isinstance(url, str) and url.startswith("https://"):
            return url
    raise ValueError("PyPI does not list a HTTPS documentation URL. Paste the official documentation page manually.")


def load_documentation(library, url):
    """Convert a public web page into one LangChain Document."""
    if not library.strip():
        raise ValueError("Enter a library name.")
    raw, final_url, content_type = fetch_public(url)
    title = library
    if "text/plain" in content_type:
        text = raw.decode("utf-8", errors="replace").strip()
    else:
        soup = BeautifulSoup(raw, "html.parser")
        if soup.title:
            title = soup.title.get_text(" ", strip=True) or library
        # Select the main article when possible and remove common page chrome.
        main = soup.select_one("main, [role='main'], article") or soup.body or soup
        for unwanted in main.select("script, style, nav, header, footer, aside, form, noscript, svg"):
            unwanted.decompose()
        # Preserve indentation and line breaks inside highlighted code blocks.
        for pre in main.find_all("pre"):
            pre.replace_with("\n" + pre.get_text() + "\n")
        text = main.get_text(separator="\n", strip=True)
    if len(text.strip()) < 40:
        raise ValueError("No useful documentation content found. Try an actual article instead of a landing page.")
    return Document(
        page_content=text,
        metadata={"library": library.strip(), "source": final_url, "url": final_url, "title": title},
    )


def add_library_documentation(library, urls, *, vector_store=None):
    """Add selected documentation pages to the *existing* vector store.

    If URLs are empty, use the docs link listed in the package's PyPI metadata.
    This indexes individual pages, not an entire website.
    """
    if not web_ingestion_enabled():
        raise RuntimeError("Enable web ingestion explicitly before adding documentation.")
    library = library.strip()
    if not library or len(library) > 100:
        raise ValueError("Enter a library name between 1 and 100 characters.")
    url_list = list(dict.fromkeys(url.strip() for url in urls if url.strip()))
    if not url_list:
        url_list = [find_documentation_url(library)]
    if len(url_list) > MAX_PAGES:
        raise ValueError(f"Add at most {MAX_PAGES} documentation pages per submission.")

    # Download all requested pages first; don't write partial results on a fetch failure.
    docs_by_url = {}
    for url in url_list:
        doc = load_documentation(library, url)
        docs_by_url[doc.metadata["source"]] = doc

    # Change these values to match your original project's text splitter if different.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(list(docs_by_url.values()))
    if not chunks:
        raise ValueError("No text chunks were created.")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"Too many chunks ({len(chunks)}). Choose fewer or shorter documentation pages.")

    if vector_store is None:
        from src.vector_store import load_vector_store
        vector_store = load_vector_store()

    # Deterministic IDs prevent duplicate copies when the same unchanged page
    # is submitted again through this loader. The Chroma integration upserts.
    ids = []
    for chunk in chunks:
        key = "\0".join((library, chunk.metadata["source"], chunk.page_content))
        ids.append("web-" + hashlib.sha256(key.encode("utf-8")).hexdigest())
    # Remove duplicate IDs within this submission before calling Chroma.
    unique = dict(zip(ids, chunks))
    chunk_ids = list(unique)
    chunk_docs = list(unique.values())
    for start in range(0, len(chunk_docs), 40):
        vector_store.add_documents(chunk_docs[start:start + 40], ids=chunk_ids[start:start + 40])

    return {"library": library, "pages": len(docs_by_url), "chunks": len(chunk_ids),
            "urls": list(docs_by_url)}
