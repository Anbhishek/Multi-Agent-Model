from __future__ import annotations

import asyncio
from io import BytesIO
from urllib.parse import urlparse
from uuid import uuid4

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
import httpx
from pypdf import PdfReader

from app.events import emit_agent_event
from app.knowledge.extractor import extract_graph_elements
from app.knowledge.graph_store import get_graph_store
from app.knowledge.store import get_knowledge_store


def extract_pdf_text(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def extract_docx_text(data: bytes) -> str:
    doc = DocxDocument(BytesIO(data))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def parse_html_content(html: str, fallback_title: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else fallback_title
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    lines = [line.strip() for line in main.get_text("\n").splitlines() if line.strip()]
    return title[:180], "\n".join(lines)


async def fetch_url_text(url: str) -> tuple[str, str]:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must start with http:// or https:// and include a valid host.")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7",
        "Accept-Language": "en-US,en;q=0.9",
    }

    async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers=headers) as client:
        response = await client.get(url.strip())
        if response.status_code >= 400:
            raise ValueError(f"Website returned HTTP {response.status_code} for {parsed.netloc}.")

    content_type = response.headers.get("content-type", "").lower()
    if "application/pdf" in content_type or parsed.path.lower().endswith(".pdf"):
        text = await asyncio.to_thread(extract_pdf_text, response.content)
        title = parsed.path.split("/")[-1] or parsed.netloc
        return title, text
    if "text/plain" in content_type:
        return parsed.netloc, response.text
    return parse_html_content(response.text, parsed.netloc)


async def ingest_knowledge(
    *,
    title: str,
    content: str,
    doc_id: str | None = None,
    source_type: str = "text",
    source_uri: str = "",
    owner_user_id: str = "admin",
) -> dict:
    """Store document chunks in Qdrant, extract graph entities, and notify live UI."""
    resolved_doc_id = doc_id or str(uuid4())
    store_result = await asyncio.to_thread(
        get_knowledge_store().add_document,
        title,
        content,
        doc_id=resolved_doc_id,
        source_type=source_type,
        source_uri=source_uri,
        owner_user_id=owner_user_id,
    )

    nodes, edges = await extract_graph_elements(
        doc_id=resolved_doc_id,
        title=title,
        content=content,
        source_type=source_type,
    )
    graph_result = await asyncio.to_thread(
        get_graph_store().upsert_graph,
        doc_id=resolved_doc_id,
        nodes=nodes,
        edges=edges,
        replace_doc=True,
        owner_user_id=owner_user_id,
    )

    await emit_agent_event(
        "knowledge_updated",
        "knowledge",
        "completed",
        f"Indexed '{title}' ({store_result['chunks_added']} chunks, {graph_result['nodes_upserted']} graph nodes)",
        metadata={"doc_id": resolved_doc_id, "source_type": source_type},
        admin_only=(source_type != "daily_pulse"),
    )
    return {**store_result, "graph": graph_result}
