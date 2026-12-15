from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.llm import extract_message_text
from app.auth import create_admin_token
from app.main import app
from app.memory.store import MemoryStore


def test_extract_message_text_handles_gemini_block_lists():
    raw_msg = SimpleNamespace(
        content=[
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "Hello from Gemini!", "extras": {"signature": "abc123"}},
        ]
    )
    assert extract_message_text(raw_msg) == "Hello from Gemini!"
    assert extract_message_text(SimpleNamespace(content="Plain text")) == "Plain text"


def test_memory_store_sessions_and_user_memories(tmp_path):
    db_file = tmp_path / "memory.db"
    with patch("app.memory.store.get_settings") as mock_settings:
        mock_settings.return_value = SimpleNamespace(resolved_memory_db_path=db_file)
        store = MemoryStore()

        session = store.ensure_session()
        sid = session["id"]
        store.add_message(session_id=sid, role="user", content="I am building Brain3D in Bengaluru.")
        store.add_message(session_id=sid, role="assistant", content="Great project!", route="general")

        sessions = store.list_sessions()
        assert len(sessions) == 1
        assert "Brain3D" in sessions[0]["title"]
        assert sessions[0]["message_count"] == 2

        store.upsert_memory("project", "User is building Brain3D.", source_session_id=sid)
        store.upsert_memory("project", "User is building Brain3D.", source_session_id=sid)
        memories = store.list_memories()
        assert len(memories) == 1

        ctx = store.build_memory_context(sid)
        assert "LONG-TERM USER MEMORY" in ctx
        assert "RECENT CONVERSATION HISTORY" in ctx

        store.delete_memory(memories[0]["id"])
        assert store.list_memories() == []
        store.delete_session(sid)
        assert store.list_sessions() == []


def test_chat_persists_session_and_uses_live_research(tmp_path):
    db_file = tmp_path / "chat_mem.db"

    with patch("app.memory.store.get_settings") as mock_settings:
        mock_settings.return_value = SimpleNamespace(resolved_memory_db_path=db_file)
        mem_store = MemoryStore()

        class FakeLLM:
            def with_structured_output(self, schema):
                class R:
                    async def ainvoke(self, p):
                        if "memories" in getattr(schema, "model_fields", {}):
                            from app.memory.store import MemoryExtraction
                            return MemoryExtraction(memories=[])
                        from app.graph.workflow import RoutingDecision
                        return RoutingDecision(agents=["research"], reason="Live web query")
                return R()

            async def ainvoke(self, prompt: str):
                return SimpleNamespace(
                    content=[{"type": "text", "text": "Synthesized clean live answer.", "extras": {"signature": "sig"}}]
                )

        async def fake_web_search(query: str, max_results: int = 6):
            return [{"source": "Google News", "title": "Live Gold Update", "snippet": "Gold steady today", "url": "https://news.google.com"}]

        with (
            patch("app.main.get_memory_store", return_value=mem_store),
            patch("app.graph.workflow.get_llm", return_value=FakeLLM()),
            patch("app.memory.store.get_llm", return_value=FakeLLM()),
            patch("app.graph.workflow.search_web_live", side_effect=fake_web_search),
        ):
            client = TestClient(app)
            headers = {"Authorization": f"Bearer {create_admin_token()}"}
            res = client.post(
                "/chat",
                json={"message": "Search latest gold news"},
                headers=headers,
            )
            assert res.status_code == 200
            data = res.json()
            assert data["answer"] == "Synthesized clean live answer."
            assert data["session_id"]
            assert any("Google News" in s["title"] for s in data["sources"])

            hist = client.get(f"/sessions/{data['session_id']}", headers=headers)
            assert hist.status_code == 200
            assert len(hist.json()["messages"]) == 2
