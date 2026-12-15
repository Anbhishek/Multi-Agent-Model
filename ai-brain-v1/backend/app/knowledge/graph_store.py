from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import re
import sqlite3
import threading
from typing import Any

from app.config import get_settings


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug[:80] or "node"


class KnowledgeGraphStore:
    """Dual-mode Knowledge Graph backed by Neo4j when configured, or local SQLite."""

    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = settings.resolved_graph_db_path
        self._lock = threading.Lock()
        self._neo4j_driver = None
        self.backend = "local_sqlite"

        self._init_sqlite()
        if settings.neo4j_uri and settings.neo4j_password:
            try:
                from neo4j import GraphDatabase

                driver = GraphDatabase.driver(
                    settings.neo4j_uri,
                    auth=(settings.neo4j_user, settings.neo4j_password),
                )
                driver.verify_connectivity()
                self._neo4j_driver = driver
                self.backend = "neo4j"
            except Exception:
                self._neo4j_driver = None
                self.backend = "local_sqlite"

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kg_nodes (
                    id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    node_type TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    value TEXT NOT NULL DEFAULT '',
                    neural_path TEXT NOT NULL DEFAULT 'knowledge',
                    doc_id TEXT NOT NULL DEFAULT '',
                    owner_user_id TEXT NOT NULL DEFAULT 'admin',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kg_edges (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    doc_id TEXT NOT NULL DEFAULT '',
                    owner_user_id TEXT NOT NULL DEFAULT 'admin',
                    weight REAL NOT NULL DEFAULT 1.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            for table in ("kg_nodes", "kg_edges"):
                cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if "owner_user_id" not in cols:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN owner_user_id TEXT NOT NULL DEFAULT 'admin'"
                    )
                conn.execute(
                    f"UPDATE {table} SET owner_user_id = 'public' WHERE doc_id = 'daily-pulse-today'"
                )
            conn.commit()

    def upsert_graph(
        self,
        *,
        doc_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        replace_doc: bool = True,
        owner_user_id: str = "admin",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        resolved_nodes: dict[str, dict[str, Any]] = {}
        for node in nodes:
            original_id = node.get("id") or _slugify(node["label"])
            node_id = (
                original_id
                if owner_user_id in {"admin", "public"}
                else f"{owner_user_id}:{doc_id}:{original_id}"
            )
            resolved_nodes[original_id] = {**node, "id": node_id}
        resolved_edges: list[dict[str, Any]] = []

        with self._lock, self._connect_sqlite() as conn:
            if replace_doc and doc_id:
                conn.execute(
                    "DELETE FROM kg_edges WHERE doc_id = ? AND owner_user_id = ?",
                    (doc_id, owner_user_id),
                )
                conn.execute(
                    "DELETE FROM kg_nodes WHERE doc_id = ? AND owner_user_id = ?",
                    (doc_id, owner_user_id),
                )

            for node in resolved_nodes.values():
                node_id = node["id"]
                conn.execute(
                    """
                    INSERT INTO kg_nodes
                    (id, label, node_type, summary, value, neural_path, doc_id, owner_user_id, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        label = excluded.label,
                        node_type = excluded.node_type,
                        summary = CASE WHEN excluded.summary != '' THEN excluded.summary ELSE kg_nodes.summary END,
                        value = CASE WHEN excluded.value != '' THEN excluded.value ELSE kg_nodes.value END,
                        neural_path = excluded.neural_path,
                        doc_id = CASE WHEN excluded.doc_id != '' THEN excluded.doc_id ELSE kg_nodes.doc_id END,
                        owner_user_id = excluded.owner_user_id,
                        updated_at = excluded.updated_at
                    """,
                    (
                        node_id,
                        node["label"],
                        node.get("type", "entity"),
                        node.get("summary", ""),
                        node.get("value", ""),
                        node.get("neural_path", "knowledge"),
                        doc_id,
                        owner_user_id,
                        now,
                    ),
                )

            for edge in edges:
                src_orig = edge.get("source_id") or _slugify(edge["source"])
                tgt_orig = edge.get("target_id") or _slugify(edge["target"])
                src = resolved_nodes.get(src_orig, {}).get("id", src_orig)
                tgt = resolved_nodes.get(tgt_orig, {}).get("id", tgt_orig)
                rel = edge.get("relation", "RELATED_TO").upper().replace(" ", "_")
                resolved_edges.append({**edge, "source_id": src, "target_id": tgt})
                edge_id = f"{owner_user_id}:{src}::{rel}::{tgt}"
                conn.execute(
                    """
                    INSERT INTO kg_edges
                    (id, source_id, target_id, relation, doc_id, owner_user_id, weight, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        doc_id = excluded.doc_id,
                        owner_user_id = excluded.owner_user_id,
                        weight = excluded.weight,
                        updated_at = excluded.updated_at
                    """,
                    (
                        edge_id,
                        src,
                        tgt,
                        rel,
                        doc_id,
                        owner_user_id,
                        float(edge.get("weight", 1.0)),
                        now,
                    ),
                )
            conn.commit()

        if self._neo4j_driver is not None:
            self._sync_neo4j(
                doc_id=doc_id,
                nodes=list(resolved_nodes.values()),
                edges=resolved_edges,
                replace_doc=replace_doc,
                owner_user_id=owner_user_id,
            )

        return {"nodes_upserted": len(nodes), "edges_upserted": len(edges), "backend": self.backend}

    def _sync_neo4j(
        self,
        *,
        doc_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        replace_doc: bool,
        owner_user_id: str = "admin",
    ) -> None:
        if self._neo4j_driver is None:
            return
        with self._neo4j_driver.session() as session:
            if replace_doc and doc_id:
                session.run(
                    "MATCH (n:KnowledgeNode {doc_id: $doc_id, owner_user_id: $owner_user_id}) DETACH DELETE n",
                    doc_id=doc_id,
                    owner_user_id=owner_user_id,
                )
            for node in nodes:
                node_id = node.get("id") or _slugify(node["label"])
                session.run(
                    """
                    MERGE (n:KnowledgeNode {id: $id})
                    SET n.label = $label,
                        n.node_type = $node_type,
                        n.summary = $summary,
                        n.value = $value,
                        n.neural_path = $neural_path,
                        n.doc_id = $doc_id,
                        n.owner_user_id = $owner_user_id
                    """,
                    id=node_id,
                    label=node["label"],
                    node_type=node.get("type", "entity"),
                    summary=node.get("summary", ""),
                    value=node.get("value", ""),
                    neural_path=node.get("neural_path", "knowledge"),
                    doc_id=doc_id,
                    owner_user_id=owner_user_id,
                )
            for edge in edges:
                src = edge.get("source_id") or _slugify(edge["source"])
                tgt = edge.get("target_id") or _slugify(edge["target"])
                rel = edge.get("relation", "RELATED_TO").upper().replace(" ", "_")
                session.run(
                    """
                    MATCH (a:KnowledgeNode {id: $src}), (b:KnowledgeNode {id: $tgt})
                    MERGE (a)-[r:CONNECTED {relation: $rel}]->(b)
                    SET r.doc_id = $doc_id, r.owner_user_id = $owner_user_id, r.weight = $weight
                    """,
                    src=src,
                    tgt=tgt,
                    rel=rel,
                    doc_id=doc_id,
                    owner_user_id=owner_user_id,
                    weight=float(edge.get("weight", 1.0)),
                )

    def delete_document_graph(self, doc_id: str, *, owner_user_id: str | None = None) -> None:
        with self._lock, self._connect_sqlite() as conn:
            suffix = " AND owner_user_id = ?" if owner_user_id else ""
            params = (doc_id, owner_user_id) if owner_user_id else (doc_id,)
            conn.execute(f"DELETE FROM kg_edges WHERE doc_id = ?{suffix}", params)
            conn.execute(f"DELETE FROM kg_nodes WHERE doc_id = ?{suffix}", params)
            conn.commit()
        if self._neo4j_driver is not None:
            with self._neo4j_driver.session() as session:
                if owner_user_id:
                    session.run(
                        "MATCH (n:KnowledgeNode {doc_id: $doc_id, owner_user_id: $owner_user_id}) DETACH DELETE n",
                        doc_id=doc_id,
                        owner_user_id=owner_user_id,
                    )
                else:
                    session.run(
                        "MATCH (n:KnowledgeNode {doc_id: $doc_id}) DETACH DELETE n", doc_id=doc_id
                    )

    def get_graph(
        self,
        limit_nodes: int = 120,
        *,
        public_only: bool = False,
        owner_user_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect_sqlite() as conn:
            if public_only:
                node_rows = conn.execute(
                    """
                    SELECT id, label, node_type, summary, value, neural_path, doc_id, updated_at
                    FROM kg_nodes
                    WHERE doc_id = 'daily-pulse-today'
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (limit_nodes,),
                ).fetchall()
            elif owner_user_id:
                node_rows = conn.execute(
                    """
                    SELECT id, label, node_type, summary, value, neural_path, doc_id, updated_at
                    FROM kg_nodes
                    WHERE owner_user_id IN (?, 'public')
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (owner_user_id, limit_nodes),
                ).fetchall()
            else:
                node_rows = conn.execute(
                    """
                    SELECT id, label, node_type, summary, value, neural_path, doc_id, updated_at
                    FROM kg_nodes
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (limit_nodes,),
                ).fetchall()
            node_ids = {row["id"] for row in node_rows}
            if owner_user_id and not public_only:
                edge_rows = conn.execute(
                    """
                    SELECT id, source_id, target_id, relation, doc_id, weight
                    FROM kg_edges WHERE owner_user_id IN (?, 'public')
                    """,
                    (owner_user_id,),
                ).fetchall()
            elif public_only:
                edge_rows = conn.execute(
                    "SELECT id, source_id, target_id, relation, doc_id, weight FROM kg_edges WHERE owner_user_id = 'public'"
                ).fetchall()
            else:
                edge_rows = conn.execute(
                    "SELECT id, source_id, target_id, relation, doc_id, weight FROM kg_edges"
                ).fetchall()

        nodes = [
            {
                "id": row["id"],
                "label": row["label"],
                "type": row["node_type"],
                "summary": row["summary"],
                "value": row["value"],
                "neural_path": row["neural_path"],
                "doc_id": row["doc_id"],
                "updated_at": row["updated_at"],
            }
            for row in node_rows
        ]
        edges = [
            {
                "id": row["id"],
                "source": row["source_id"],
                "target": row["target_id"],
                "relation": row["relation"],
                "doc_id": row["doc_id"],
                "weight": row["weight"],
            }
            for row in edge_rows
            if row["source_id"] in node_ids and row["target_id"] in node_ids
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "backend": self.backend,
                "scope": "public_daily_pulse" if public_only else "admin_full",
            },
        }

    def search_subgraph(
        self,
        query: str,
        limit: int = 8,
        *,
        public_only: bool = False,
        owner_user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2]
        if not tokens:
            return []

        graph = self.get_graph(
            limit_nodes=200, public_only=public_only, owner_user_id=owner_user_id
        )
        nodes_by_id = {n["id"]: n for n in graph["nodes"]}

        scored: list[tuple[int, dict[str, Any]]] = []
        for node in graph["nodes"]:
            haystack = f"{node['label']} {node['type']} {node['summary']} {node['value']}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0:
                scored.append((score, node))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_nodes = [node for _, node in scored[:limit]]

        results: list[dict[str, Any]] = []
        for node in top_nodes:
            neighbors = []
            for edge in graph["edges"]:
                if edge["source"] == node["id"] and edge["target"] in nodes_by_id:
                    neighbors.append(f"{edge['relation']} -> {nodes_by_id[edge['target']]['label']}")
                elif edge["target"] == node["id"] and edge["source"] in nodes_by_id:
                    neighbors.append(f"{nodes_by_id[edge['source']]['label']} -> {edge['relation']}")
            results.append({
                **node,
                "connections": neighbors[:6],
            })
        return results


@lru_cache
def get_graph_store() -> KnowledgeGraphStore:
    return KnowledgeGraphStore()
