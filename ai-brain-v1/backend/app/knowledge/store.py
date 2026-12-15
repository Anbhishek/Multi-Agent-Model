from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import re
from uuid import NAMESPACE_URL, uuid4, uuid5
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from app.config import get_settings

COLLECTION = "brain_knowledge"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384


def chunk_text(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    """Split text cleanly along paragraph/sentence boundaries with overlap."""
    clean = re.sub(r"\r\n?", "\n", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", clean) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            step = max(200, max_chars - overlap)
            for idx in range(0, len(para), step):
                part = para[idx : idx + max_chars].strip()
                if part:
                    chunks.append(part)
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}\n\n{para}".strip() if tail and len(tail) + len(para) + 2 <= max_chars else para

    if current:
        chunks.append(current)
    return chunks


class KnowledgeStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = QdrantClient(path=str(settings.resolved_qdrant_path))
        self.embedder = TextEmbedding(model_name=EMBEDDING_MODEL)

        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

    def add_document(
        self,
        title: str,
        content: str,
        *,
        doc_id: str | None = None,
        source_type: str = "text",
        source_uri: str = "",
        owner_user_id: str = "admin",
    ) -> dict:
        clean = content.strip()
        if not clean:
            raise ValueError("Document content cannot be empty.")

        resolved_doc_id = doc_id or str(uuid4())
        # Replace existing chunks if re-ingesting the same logical doc_id (e.g. daily pulse).
        self.delete_document(
            resolved_doc_id,
            owner_user_id=owner_user_id if owner_user_id not in {"admin", "public"} else None,
        )

        chunks = chunk_text(clean, max_chars=900, overlap=150)
        vectors = list(self.embedder.embed(chunks))
        created_at = datetime.now(timezone.utc).isoformat()
        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            point_id = str(uuid5(NAMESPACE_URL, f"{resolved_doc_id}:{index}"))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={
                        "doc_id": resolved_doc_id,
                        "owner_user_id": owner_user_id,
                        "title": title,
                        "source_type": source_type,
                        "source_uri": source_uri,
                        "created_at": created_at,
                        "text": chunk,
                        "chunk_index": index,
                    },
                )
            )

        self.client.upsert(collection_name=COLLECTION, points=points)
        return {
            "doc_id": resolved_doc_id,
            "owner_user_id": owner_user_id,
            "title": title,
            "source_type": source_type,
            "source_uri": source_uri,
            "chunks_added": len(points),
            "created_at": created_at,
        }

    def list_documents(
        self, limit: int = 500, *, owner_user_id: str | None = None
    ) -> list[dict]:
        docs: dict[str, dict] = {}
        offset = None
        while True:
            query_filter = (
                models.Filter(
                    must=[
                        models.FieldCondition(
                            key="owner_user_id",
                            match=models.MatchValue(value=owner_user_id),
                        )
                    ]
                )
                if owner_user_id
                else None
            )
            records, offset = self.client.scroll(
                collection_name=COLLECTION,
                limit=min(100, limit),
                offset=offset,
                with_payload=True,
                with_vectors=False,
                scroll_filter=query_filter,
            )
            for rec in records:
                payload = rec.payload or {}
                title = payload.get("title", "Untitled")
                doc_id = payload.get("doc_id") or f"legacy:{title}"
                entry = docs.get(doc_id)
                if entry is None:
                    docs[doc_id] = {
                        "doc_id": doc_id,
                        "title": title,
                        "owner_user_id": payload.get("owner_user_id", "admin"),
                        "source_type": payload.get("source_type", "text"),
                        "source_uri": payload.get("source_uri", ""),
                        "chunks": 1,
                        "created_at": payload.get("created_at", ""),
                    }
                else:
                    entry["chunks"] += 1
            if offset is None or len(docs) >= limit:
                break
        return sorted(docs.values(), key=lambda d: d.get("created_at", ""), reverse=True)

    def delete_document(self, doc_id: str, *, owner_user_id: str | None = None) -> None:
        must = [
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=doc_id),
            )
        ]
        if owner_user_id:
            must.append(
                models.FieldCondition(
                    key="owner_user_id",
                    match=models.MatchValue(value=owner_user_id),
                )
            )
        self.client.delete(
            collection_name=COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=must)
            ),
        )

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        public_only: bool = False,
        owner_user_id: str | None = None,
    ) -> list[dict]:
        vector = list(self.embedder.embed([query]))[0].tolist()
        daily_condition = models.FieldCondition(
            key="source_type", match=models.MatchValue(value="daily_pulse")
        )
        if public_only:
            query_filter = models.Filter(must=[daily_condition])
        elif owner_user_id:
            query_filter = models.Filter(
                should=[
                    models.FieldCondition(
                        key="owner_user_id",
                        match=models.MatchValue(value=owner_user_id),
                    ),
                    daily_condition,
                ]
            )
        else:
            query_filter = None
        result = self.client.query_points(
            collection_name=COLLECTION,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        matches = []
        for point in result.points:
            payload = point.payload or {}
            matches.append({
                "doc_id": payload.get("doc_id", ""),
                "owner_user_id": payload.get("owner_user_id", "admin"),
                "title": payload.get("title", "Untitled"),
                "source_type": payload.get("source_type", "text"),
                "text": payload.get("text", ""),
                "score": point.score,
            })
        return matches


@lru_cache
def get_knowledge_store() -> KnowledgeStore:
    return KnowledgeStore()
