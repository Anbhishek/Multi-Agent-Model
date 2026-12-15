from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, Field
from app.llm import get_llm


class ExtractedEntity(BaseModel):
    name: str = Field(description="Short entity or concept name (2-5 words max).")
    type: Literal["concept", "entity", "market", "news", "technology"] = "concept"
    summary: str = Field(description="One-sentence context for this entity.")
    neural_path: Literal["knowledge", "reasoning", "research", "general"] = "knowledge"


class ExtractedRelation(BaseModel):
    source: str
    relation: str = Field(description="Short UPPERCASE verb phrase like USES, PART_OF, IMPACTS.")
    target: str


class GraphExtraction(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list, max_length=10)
    relations: list[ExtractedRelation] = Field(default_factory=list, max_length=14)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")[:80] or "item"


def _fallback_extract(title: str, content: str) -> tuple[list[dict], list[dict]]:
    """Deterministic keyword/heading extraction when LLM extraction is unavailable."""
    candidates = re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}(?:\s+[A-Z][A-Za-z0-9\-]{2,}){0,2}\b", content)
    unique: list[str] = []
    seen = {_slug(title)}
    for cand in candidates:
        slug = _slug(cand)
        if slug not in seen and len(slug) > 2:
            seen.add(slug)
            unique.append(cand)
        if len(unique) >= 6:
            break

    entities = [
        {
            "id": f"ent-{_slug(name)}",
            "label": name,
            "type": "entity",
            "summary": f"Mentioned in {title}",
            "neural_path": "knowledge",
        }
        for name in unique
    ]
    return entities, []


async def extract_graph_elements(
    *,
    doc_id: str,
    title: str,
    content: str,
    source_type: str = "document",
) -> tuple[list[dict], list[dict]]:
    """Extract entities & relationships for a document and attach them to neural pathways."""
    doc_node_id = f"doc-{_slug(doc_id)}"
    doc_summary = content.strip().replace("\n", " ")[:180]
    doc_node = {
        "id": doc_node_id,
        "label": title[:48],
        "type": "document" if source_type != "daily_pulse" else "daily_pulse",
        "summary": doc_summary,
        "value": source_type.upper(),
        "neural_path": "knowledge",
    }

    snippet = content.strip()[:4500]
    prompt = (
        "Extract the key entities/concepts (up to 7) and directed relationships (up to 10) "
        "from the document below to populate a 3D neural knowledge graph.\n"
        "Assign each entity a neural_path:\n"
        "- knowledge: factual notes, data, definitions\n"
        "- reasoning: architecture, algorithms, workflows, logic\n"
        "- research: trends, comparisons, discoveries, market/news topics\n"
        "- general: broad background topics\n\n"
        f"TITLE: {title}\n"
        f"CONTENT:\n{snippet}"
    )

    entities: list[dict] = []
    relations: list[dict] = []

    try:
        extractor = get_llm().with_structured_output(GraphExtraction)
        result = await extractor.ainvoke(prompt)
        label_to_id: dict[str, str] = {}
        for item in result.entities[:8]:
            eid = f"ent-{_slug(item.name)}"
            label_to_id[item.name.lower()] = eid
            entities.append({
                "id": eid,
                "label": item.name[:42],
                "type": item.type,
                "summary": item.summary[:220],
                "value": "",
                "neural_path": item.neural_path,
            })
        for rel in result.relations[:12]:
            src_id = label_to_id.get(rel.source.lower(), f"ent-{_slug(rel.source)}")
            tgt_id = label_to_id.get(rel.target.lower(), f"ent-{_slug(rel.target)}")
            if src_id != tgt_id:
                relations.append({
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "relation": rel.relation,
                })
    except Exception:
        entities, relations = _fallback_extract(title, content)

    nodes = [doc_node, *entities]
    edges = list(relations)
    for ent in entities:
        edges.append({
            "source_id": doc_node_id,
            "target_id": ent["id"],
            "relation": "CONTAINS",
        })

    return nodes, edges
