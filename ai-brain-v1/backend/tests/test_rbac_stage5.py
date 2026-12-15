from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.config import get_settings
from app.auth import _users_db_path, create_user_token, register_user
from app.knowledge.graph_store import KnowledgeGraphStore
from app.memory.store import MemoryStore
from app.main import app


def test_guest_must_sign_in_for_account_data():
    client = TestClient(app)
    assert client.get("/documents").status_code == 401
    assert client.post("/documents", json={"title": "Secret", "content": "Private"}).status_code == 401
    assert client.post("/documents/upload", files={"file": ("a.txt", BytesIO(b"hi"), "text/plain")}).status_code == 401
    assert client.post("/documents/url", json={"url": "https://example.com"}).status_code == 401
    assert client.get("/sessions").status_code == 401
    assert client.get("/memories").status_code == 401
    assert client.get("/auth/me").json()["role"] == "user"


def test_admin_login_and_scoped_knowledge_graph(tmp_path):
    db_file = tmp_path / "rbac_kg.db"
    with patch("app.knowledge.graph_store.get_settings") as mock_settings:
        mock_settings.return_value = SimpleNamespace(
            resolved_graph_db_path=db_file,
            neo4j_uri="",
            neo4j_user="neo4j",
            neo4j_password="",
        )
        kg = KnowledgeGraphStore()
        kg.upsert_graph(
            doc_id="daily-pulse-today",
            nodes=[{"id": "daily-gold", "label": "Gold", "type": "market", "summary": "Public gold", "value": "$3700", "neural_path": "knowledge"}],
            edges=[],
        )
        kg.upsert_graph(
            doc_id="private-doc-1",
            nodes=[{"id": "secret-node", "label": "Private Secret", "type": "document", "summary": "Admin only", "value": "", "neural_path": "reasoning"}],
            edges=[],
        )
        kg.upsert_graph(
            doc_id="alice-doc",
            nodes=[{"id": "shared", "label": "Alice Secret", "type": "document", "summary": "Alice only"}],
            edges=[],
            owner_user_id="alice-id",
        )
        kg.upsert_graph(
            doc_id="bob-doc",
            nodes=[{"id": "shared", "label": "Bob Secret", "type": "document", "summary": "Bob only"}],
            edges=[],
            owner_user_id="bob-id",
        )
        assert [node["label"] for node in kg.get_graph(owner_user_id="alice-id")["nodes"] if node["type"] == "document"] == ["Alice Secret"]
        assert [node["label"] for node in kg.get_graph(owner_user_id="bob-id")["nodes"] if node["type"] == "document"] == ["Bob Secret"]

        with patch("app.main.get_graph_store", return_value=kg):
            client = TestClient(app)
            assert client.post("/auth/login", json={"passcode": "wrong-pass"}).status_code == 401

            login = client.post("/auth/login", json={"passcode": get_settings().admin_passcode})
            assert login.status_code == 200
            token = login.json()["access_token"]

            public_graph = client.get("/knowledge/graph").json()
            assert public_graph["stats"]["scope"] == "public_daily_pulse"
            assert [n["id"] for n in public_graph["nodes"]] == ["daily-gold"]

            admin_graph = client.get("/knowledge/graph", headers={"Authorization": f"Bearer {token}"}).json()
            assert admin_graph["stats"]["scope"] == "admin_full"
            assert {n["label"] for n in admin_graph["nodes"]} == {
                "Gold",
                "Private Secret",
                "Alice Secret",
                "Bob Secret",
            }


def test_user_sessions_are_isolated_by_account(tmp_path):
    database = tmp_path / "accounts.db"
    settings = SimpleNamespace(
        resolved_memory_db_path=database,
        admin_passcode="admin-secret",
        admin_token_secret="test-signing-secret",
        gemini_api_key="",
    )
    _users_db_path.cache_clear()
    try:
        with patch("app.auth.get_settings", return_value=settings):
            alice = register_user("alice", "alice-password-123")
            bob = register_user("bob", "bob-password-123")
            bob_token = create_user_token(bob)

        with patch("app.memory.store.get_settings", return_value=settings):
            memory = MemoryStore()
            with (
                patch("app.main.get_memory_store", return_value=memory),
                patch("app.auth.get_settings", return_value=settings),
            ):
                client = TestClient(app)
                alice_login = client.post(
                    "/auth/login",
                    json={"username": "alice", "password": "alice-password-123"},
                )
                assert alice_login.status_code == 200
                alice_headers = {"Authorization": f"Bearer {alice_login.json()['access_token']}"}
                bob_headers = {"Authorization": f"Bearer {bob_token}"}
                created = client.post("/sessions", json={"title": "Alice private chat"}, headers=alice_headers)
                assert created.status_code == 200
                session_id = created.json()["session"]["id"]
                assert client.get("/sessions", headers=bob_headers).json()["sessions"] == []
                assert client.get(f"/sessions/{session_id}", headers=alice_headers).status_code == 200
                assert client.get(f"/sessions/{session_id}", headers=bob_headers).status_code == 404

                document = {
                    "doc_id": "alice-doc",
                    "title": "Alice private file",
                    "source_type": "text",
                    "owner_user_id": alice["id"],
                    "chunks": 1,
                }
                fake_knowledge = MagicMock()
                fake_knowledge.list_documents.side_effect = lambda owner_user_id=None: (
                    [document] if owner_user_id == alice["id"] else []
                )
                with patch("app.main.get_knowledge_store", return_value=fake_knowledge):
                    alice_docs = client.get("/documents", headers=alice_headers)
                    bob_docs = client.get("/documents", headers=bob_headers)
                assert alice_docs.json()["documents"] == [document]
                assert bob_docs.json()["documents"] == []
    finally:
        _users_db_path.cache_clear()


def test_public_chat_enforces_public_only_rag():
    fake_store = MagicMock()
    fake_store.search.return_value = [
        {"doc_id": "daily-pulse-today", "title": "Daily Pulse", "source_type": "daily_pulse", "text": "Gold price today", "score": 0.9}
    ]
    fake_graph = MagicMock()
    fake_graph.search_subgraph.return_value = []

    class FakeLLM:
        def with_structured_output(self, schema):
            class R:
                async def ainvoke(self, p):
                    from app.graph.workflow import RoutingDecision
                    return RoutingDecision(agents=["knowledge"], reason="Public news check")
            return R()

        async def ainvoke(self, prompt: str):
            return SimpleNamespace(content="Public daily answer.")

    with (
        patch("app.graph.workflow.get_llm", return_value=FakeLLM()),
        patch("app.graph.workflow.get_knowledge_store", return_value=fake_store),
        patch("app.graph.workflow.get_graph_store", return_value=fake_graph),
        patch("app.graph.workflow.refresh_daily_pulse", return_value={}),
    ):
        client = TestClient(app)
        res = client.post("/chat", json={"message": "What is today's gold price?"})
        assert res.status_code == 200
        assert res.json()["access_role"] == "user"
        fake_store.search.assert_called_once()
        assert fake_store.search.call_args.kwargs["public_only"] is True
        assert fake_graph.search_subgraph.call_args.kwargs["public_only"] is True
