from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.graph.workflow import RoutingDecision, SubtaskItem, build_brain, fallback_route
from app.main import app


class FakeStructuredRouter:
    def __init__(self, decision: RoutingDecision | Exception):
        self.decision = decision

    async def ainvoke(self, prompt: str):
        if isinstance(self.decision, Exception):
            raise self.decision
        return self.decision


class FakeLLM:
    def __init__(self, decision: RoutingDecision | Exception):
        self.decision = decision
        self.calls: list[str] = []

    def with_structured_output(self, schema):
        return FakeStructuredRouter(self.decision)

    async def ainvoke(self, prompt: str):
        self.calls.append(prompt)
        if "Synthesizer" in prompt:
            return SimpleNamespace(content="Synthesized parallel answer with sources.")
        if "Reasoning Agent" in prompt:
            return SimpleNamespace(content="Reasoning analysis output.")
        if "Knowledge Agent" in prompt:
            return SimpleNamespace(content="Knowledge grounded output from Doc A.")
        return SimpleNamespace(content="General response output.")


def test_list_agents():
    client = TestClient(app)
    response = client.get("/agents")
    assert response.status_code == 200
    ids = [item["id"] for item in response.json()["agents"]]
    assert ids == ["supervisor", "knowledge", "reasoning", "research", "general", "synthesizer"]


def test_fallback_route_parallel_detection():
    agents, _, _ = fallback_route("Compare my uploaded notes and design an architecture plan")
    assert "knowledge" in agents
    assert "reasoning" in agents
    assert "research" in agents


def test_parallel_orchestration_flow():
    decision = RoutingDecision(
        agents=["knowledge", "reasoning"],
        reason="Need grounded notes plus architectural reasoning.",
        subtasks=[
            SubtaskItem(agent="knowledge", instruction="Retrieve architecture notes"),
            SubtaskItem(agent="reasoning", instruction="Propose next steps"),
        ],
    )
    fake_llm = FakeLLM(decision)
    fake_store = MagicMock()
    fake_store.search.return_value = [
        {"title": "Doc A", "text": "Chunk 1", "score": 0.91},
        {"title": "Doc A", "text": "Chunk 2", "score": 0.78},
        {"title": "Doc B", "text": "Chunk 3", "score": 0.84},
    ]

    with (
        patch("app.graph.workflow.get_llm", return_value=fake_llm),
        patch("app.graph.workflow.get_knowledge_store", return_value=fake_store),
    ):
        client = TestClient(app)
        response = client.post("/chat", json={"message": "Use my notes to design v2"})

    assert response.status_code == 200
    data = response.json()
    assert data["execution_mode"] == "parallel"
    assert data["agents_used"] == ["knowledge", "reasoning"]
    assert data["route"] == "knowledge+reasoning"
    assert data["answer"] == "Synthesized parallel answer with sources."
    assert len(data["agent_outputs"]) == 2
    assert [s["title"] for s in data["sources"]] == ["Doc A", "Doc B"]
    assert data["sources"][0]["score"] == 0.91


def test_supervisor_fallback_on_router_failure():
    fake_llm = FakeLLM(RuntimeError("Structured output unavailable"))
    with patch("app.graph.workflow.get_llm", return_value=fake_llm):
        client = TestClient(app)
        response = client.post("/chat", json={"message": "Hello there"})

    assert response.status_code == 200
    data = response.json()
    assert data["execution_mode"] == "single"
    assert data["agents_used"] == ["general"]
    assert data["answer"] == "General response output."
