from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.knowledge.daily_pulse import _build_pulse_graph, _build_pulse_payload
from app.knowledge.graph_store import KnowledgeGraphStore
from app.knowledge.ingest import parse_html_content
from app.knowledge.store import KnowledgeStore, chunk_text
from app.main import app


def test_chunk_text_respects_paragraphs():
    text = ("Paragraph one with details.\n\n" * 30).strip()
    chunks = chunk_text(text, max_chars=250, overlap=50)
    assert len(chunks) > 2
    assert all(len(c) <= 250 for c in chunks)


def test_parse_html_content_strips_scripts():
    html = "<html><head><title>Market Brief</title><script>alert(1)</script></head><body><h1>Gold</h1><p>Price rises today.</p></body></html>"
    title, text = parse_html_content(html, "fallback")
    assert title == "Market Brief"
    assert "alert(1)" not in text
    assert "Price rises today." in text


def test_graph_store_upsert_search_and_delete(tmp_path):
    db_file = tmp_path / "kg.db"
    with patch("app.knowledge.graph_store.get_settings") as mock_settings:
        mock_settings.return_value = SimpleNamespace(
            resolved_graph_db_path=db_file,
            neo4j_uri="",
            neo4j_user="neo4j",
            neo4j_password="",
        )
        store = KnowledgeGraphStore()
        res = store.upsert_graph(
            doc_id="doc-1",
            nodes=[
                {"id": "n-gold", "label": "Gold (XAU)", "type": "market", "summary": "Live gold price", "value": "$3700/oz", "neural_path": "knowledge"},
                {"id": "n-fx", "label": "USD / INR", "type": "market", "summary": "FX rate", "value": "85.0", "neural_path": "reasoning"},
            ],
            edges=[
                {"source_id": "n-fx", "target_id": "n-gold", "relation": "INFLUENCES"},
            ],
        )
        assert res["nodes_upserted"] == 2
        graph = store.get_graph()
        assert graph["stats"]["node_count"] == 2
        assert graph["stats"]["edge_count"] == 1

        hits = store.search_subgraph("gold price")
        assert len(hits) == 1
        assert hits[0]["id"] == "n-gold"
        assert any("INFLUENCES" in c for c in hits[0]["connections"])

        store.delete_document_graph("doc-1")
        assert store.get_graph()["stats"]["node_count"] == 0


def test_vector_search_filters_to_owner_and_public_daily_pulse():
    class FakeVector(list):
        def tolist(self):
            return list(self)

    class FakeEmbedder:
        def embed(self, _texts):
            return [FakeVector([0.0] * 384)]

    class FakeClient:
        query_filter = None

        def query_points(self, **kwargs):
            self.query_filter = kwargs["query_filter"]
            return SimpleNamespace(points=[])

    store = KnowledgeStore.__new__(KnowledgeStore)
    store.embedder = FakeEmbedder()
    store.client = FakeClient()

    assert store.search("private topic", owner_user_id="alice-id") == []
    should_keys = {condition.key for condition in store.client.query_filter.should}
    assert should_keys == {"owner_user_id", "source_type"}


def test_daily_pulse_payload_and_graph():
    pulse = _build_pulse_payload(
        gold={"price": 3700.0},
        silver={"price": 43.0},
        fx={"rates": {"INR": 85.0, "EUR": 0.92, "GBP": 0.78}},
        btc={"data": {"amount": "47500.00"}},
        weather={"current": {"temperature_2m": 26.5, "relative_humidity_2m": 60, "weather_code": 1}},
        world_news=[{"title": "Global tech summit opens", "link": "https://example.com", "published": ""}],
        regional_news=[{"title": "Markets steady ahead of policy meeting", "link": "https://example.org", "published": ""}],
    )
    assert pulse["gold_usd_oz"] == 3700.0
    assert pulse["gold_inr_10g"] is not None
    assert "Gold (XAU) Spot Price" in pulse["brief_text"]

    nodes, edges = _build_pulse_graph(pulse)
    ids = {n["id"] for n in nodes}
    assert {"daily-pulse-hub", "daily-gold", "daily-silver", "daily-fx", "daily-btc", "daily-weather"}.issubset(ids)
    assert any(e["target_id"] == "daily-gold" for e in edges)


def test_upload_rejects_unsupported_extension():
    client = TestClient(app)
    response = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert response.status_code == 400


def test_hybrid_rag_knowledge_agent_uses_graph_and_vectors():
    fake_store = MagicMock()
    fake_store.search.return_value = [
        {"doc_id": "daily-pulse-today", "title": "Daily Pulse", "source_type": "daily_pulse", "text": "Gold is $3700/oz.", "score": 0.95}
    ]
    fake_graph = MagicMock()
    fake_graph.search_subgraph.return_value = [
        {"id": "daily-gold", "label": "Gold (XAU)", "type": "market", "value": "$3700/oz", "summary": "Spot gold", "connections": ["USD / INR -> INFLUENCES"]}
    ]

    captured_prompts: list[str] = []

    class FakeLLM:
        def with_structured_output(self, schema):
            class R:
                async def ainvoke(self, p):
                    from app.graph.workflow import RoutingDecision
                    return RoutingDecision(agents=["knowledge"], reason="Daily price query")
            return R()

        async def ainvoke(self, prompt: str):
            captured_prompts.append(prompt)
            return SimpleNamespace(content="Gold is $3,700/oz today per Daily Pulse.")

    with (
        patch("app.graph.workflow.get_llm", return_value=FakeLLM()),
        patch("app.graph.workflow.get_knowledge_store", return_value=fake_store),
        patch("app.graph.workflow.get_graph_store", return_value=fake_graph),
        patch("app.graph.workflow.refresh_daily_pulse", return_value={}),
    ):
        client = TestClient(app)
        res = client.post("/chat", json={"message": "What is today's gold price?"})

    assert res.status_code == 200
    assert "Gold (XAU)" in captured_prompts[0]
    assert "KNOWLEDGE GRAPH ENTITIES" in captured_prompts[0]
