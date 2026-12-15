from operator import add
from typing import Annotated, Literal, TypedDict


class AgentOutput(TypedDict):
    agent: str
    subtask: str
    content: str
    sources: list[dict]


class WorkerTaskState(TypedDict):
    run_id: str
    session_id: str
    access_role: Literal["admin", "user"]
    owner_user_id: str
    query: str
    agent: str
    subtask: str
    memory_context: str


class BrainState(TypedDict, total=False):
    run_id: str
    session_id: str
    access_role: Literal["admin", "user"]
    owner_user_id: str
    query: str
    memory_context: str
    route: str
    selected_agents: list[str]
    execution_mode: Literal["single", "parallel"]
    routing_reason: str
    subtasks: dict[str, str]
    agent_outputs: Annotated[list[AgentOutput], add]
    raw_sources: Annotated[list[dict], add]
    sources: list[dict]
    context: str
    answer: str
