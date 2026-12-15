import asyncio
from typing import Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Overwrite, Send

from app.events import emit_agent_event
from app.graph.state import AgentOutput, BrainState, WorkerTaskState
from app.knowledge.daily_pulse import refresh_daily_pulse
from app.knowledge.graph_store import get_graph_store
from app.knowledge.store import get_knowledge_store
from app.knowledge.web_search import search_web_live
from app.llm import extract_message_text, get_llm

VALID_AGENTS = ("knowledge", "reasoning", "research", "general")
AgentLiteral = Literal["knowledge", "reasoning", "research", "general"]

DAILY_QUERY_TERMS = (
    "today", "gold", "silver", "price", "news", "headline", "headlines",
    "weather", "btc", "bitcoin", "usd", "inr", "fx", "exchange rate",
    "market", "happened today", "daily",
)

LIVE_SEARCH_TERMS = (
    "latest", "current", "today", "news", "search", "google", "internet",
    "price", "weather", "happened", "recent", "2026", "live",
)

AGENT_PROMPTS: dict[str, str] = {
    "reasoning": (
        "You are the Reasoning Agent in AI Brain, specializing in structured analysis, "
        "system architecture, debugging, step-by-step logic, and concrete implementation plans. "
        "Break problems down rigorously and highlight edge cases or trade-offs."
    ),
    "research": (
        "You are the Research Agent in AI Brain, specializing in live web research synthesis, "
        "deep conceptual explanations, technical comparisons, and evaluating alternatives. "
        "When live web results are supplied, cite titles/sources clearly and note uncertainty."
    ),
    "general": (
        "You are the General Agent in AI Brain, a helpful general-purpose assistant. "
        "Be accurate, concise, explain uncertainty, and structure complex answers clearly."
    ),
}


class SubtaskItem(BaseModel):
    agent: AgentLiteral
    instruction: str = Field(description="Focused instruction for this agent.")


class RoutingDecision(BaseModel):
    agents: list[AgentLiteral] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 specialist agents to run (multiple agents run in parallel).",
    )
    reason: str = Field(description="Short explanation for selecting these agents.")
    subtasks: list[SubtaskItem] = Field(
        default_factory=list,
        description="Optional per-agent tailored instructions.",
    )


def fallback_route(query: str) -> tuple[list[str], str, dict[str, str]]:
    """Deterministic fallback router used if structured LLM routing fails."""
    lowered = query.lower()
    knowledge_terms = (
        "uploaded", "document", "documents", "knowledge base", "in my files",
        "according to my notes", "from the file", "what did i upload", "my notes",
        *DAILY_QUERY_TERMS,
    )
    reasoning_terms = (
        "architect", "design", "debug", "plan", "step by step", "implement",
        "roadmap", "fix", "error", "optimize",
    )
    research_terms = (
        "compare", "versus", "vs", "tradeoff", "trade-off", "research",
        "deep dive", "evaluate", "pros and cons", "latest", "search", "news",
    )

    selected: list[str] = []
    if any(term in lowered for term in knowledge_terms):
        selected.append("knowledge")
    if any(term in lowered for term in reasoning_terms):
        selected.append("reasoning")
    if any(term in lowered for term in research_terms):
        selected.append("research")
    if not selected:
        selected = ["general"]

    selected = selected[:3]
    reason = "Keyword fallback routing based on query intent."
    return selected, reason, {agent: query for agent in selected}


def _normalize_routing(decision: RoutingDecision, query: str) -> tuple[list[str], str, dict[str, str]]:
    seen: set[str] = set()
    selected: list[str] = []
    for agent in decision.agents:
        if agent in VALID_AGENTS and agent not in seen:
            seen.add(agent)
            selected.append(agent)

    if not selected:
        return fallback_route(query)

    subtasks = {agent: query for agent in selected}
    for item in decision.subtasks:
        if item.agent in seen and item.instruction.strip():
            subtasks[item.agent] = item.instruction.strip()

    reason = decision.reason.strip() or f"Routed to {', '.join(selected)}."
    return selected[:3], reason, subtasks


async def supervisor(state: BrainState) -> dict:
    """Analyze the request with Gemini and route to one or more parallel agents."""
    run_id = state.get("run_id", "")
    query = state["query"]
    memory_context = state.get("memory_context", "")

    await emit_agent_event(
        "agent_started",
        "supervisor",
        "running",
        "Analyzing request and planning agent execution",
        run_id=run_id,
    )

    memory_block = f"\nMEMORY CONTEXT:\n{memory_context[:1200]}\n" if memory_context else ""
    routing_prompt = (
        "You are the Supervisor Orchestrator for AI Brain, a multi-agent system.\n"
        "Select 1 to 3 specialist agents best suited to answer the user's request.\n"
        "Available agents:\n"
        "- knowledge: Searches the local Qdrant vector store, Neo4j/SQLite knowledge graph, "
        "uploaded files (PDF/DOCX/notes/URLs), AND today's live Daily Pulse (gold/silver prices, "
        "FX rates, Bitcoin, local weather, major news headlines). Include whenever the user asks "
        "about their files, notes, stored knowledge, or today's prices/news/weather/events.\n"
        "- reasoning: Deep technical analysis, system architecture, debugging, math/logic, or step-by-step plans.\n"
        "- research: Live internet search (Google News, DuckDuckGo, Wikipedia), comparisons, trade-offs, and synthesis.\n"
        "- general: Simple greetings, quick factual Q&A, or everyday conversational tasks.\n\n"
        "Use multiple agents (up to 3) ONLY when combining perspectives genuinely improves the answer "
        "(e.g., querying user notes + architectural reasoning, or daily market context + live research). "
        "For simple questions, pick 1 agent.\n"
        f"{memory_block}\n"
        f"USER QUERY:\n{query}"
    )

    try:
        router = get_llm().with_structured_output(RoutingDecision)
        decision = await router.ainvoke(routing_prompt)
        selected, reason, subtasks = _normalize_routing(decision, query)
    except Exception:
        selected, reason, subtasks = fallback_route(query)

    execution_mode: Literal["single", "parallel"] = "parallel" if len(selected) > 1 else "single"
    route_label = "+".join(selected)

    await emit_agent_event(
        "agent_completed",
        "supervisor",
        "completed",
        f"Selected {', '.join(selected)} ({execution_mode}): {reason}",
        run_id=run_id,
        metadata={
            "selected_agents": selected,
            "execution_mode": execution_mode,
            "reason": reason,
        },
    )
    return {
        "route": route_label,
        "selected_agents": selected,
        "execution_mode": execution_mode,
        "routing_reason": reason,
        "subtasks": subtasks,
        "agent_outputs": Overwrite([]),
        "raw_sources": Overwrite([]),
    }


def dispatch_agents(state: BrainState) -> list[Send]:
    """Fan out execution to all selected agents concurrently via LangGraph Send."""
    run_id = state.get("run_id", "")
    session_id = state.get("session_id", "")
    access_role = state.get("access_role", "user")
    owner_user_id = state.get("owner_user_id", "public")
    query = state["query"]
    memory_context = state.get("memory_context", "")
    subtasks = state.get("subtasks") or {}
    selected = state.get("selected_agents") or ["general"]
    return [
        Send(
            agent,
            {
                "run_id": run_id,
                "session_id": session_id,
                "access_role": access_role,
                "owner_user_id": owner_user_id,
                "query": query,
                "agent": agent,
                "subtask": subtasks.get(agent, query),
                "memory_context": memory_context,
            },
        )
        for agent in selected
    ]


async def _run_llm_worker(state: WorkerTaskState, agent_name: str, start_msg: str) -> dict:
    run_id = state.get("run_id", "")
    task = state.get("subtask") or state["query"]
    memory_context = state.get("memory_context", "")

    await emit_agent_event("agent_started", agent_name, "running", start_msg, run_id=run_id)
    try:
        system_instruction = AGENT_PROMPTS[agent_name]
        mem_section = f"\n\n{memory_context}" if memory_context else ""
        prompt = (
            f"{system_instruction}{mem_section}\n\n"
            f"ORIGINAL USER REQUEST:\n{state['query']}\n\n"
            f"ASSIGNED TASK:\n{task}"
        )
        response = await get_llm().ainvoke(prompt)
        content = extract_message_text(response)
    except Exception as exc:
        await emit_agent_event("agent_error", agent_name, "error", str(exc), run_id=run_id)
        raise

    await emit_agent_event(
        "agent_completed",
        agent_name,
        "completed",
        f"{agent_name.capitalize()} response ready",
        run_id=run_id,
    )
    output: AgentOutput = {
        "agent": agent_name,
        "subtask": task,
        "content": content,
        "sources": [],
    }
    return {"agent_outputs": [output], "raw_sources": []}


async def knowledge_agent(state: WorkerTaskState) -> dict:
    """Hybrid RAG over Qdrant vectors, Knowledge Graph relationships, and Daily Pulse."""
    run_id = state.get("run_id", "")
    task = state.get("subtask") or state["query"]
    memory_context = state.get("memory_context", "")
    owner_user_id = state.get("owner_user_id", "public")
    public_only = state.get("access_role", "user") != "admin" and (
        owner_user_id == "public" or owner_user_id.startswith("guest:")
    )
    lowered = f"{state['query']} {task}".lower()

    await emit_agent_event(
        "agent_started",
        "knowledge",
        "running",
        "Searching public Daily Pulse & Knowledge Graph" if public_only else "Searching Qdrant vectors and Knowledge Graph",
        run_id=run_id,
    )
    try:
        if any(term in lowered for term in DAILY_QUERY_TERMS):
            try:
                await refresh_daily_pulse(force=False)
            except Exception:
                pass

        matches, graph_hits = await asyncio.gather(
            asyncio.to_thread(
                get_knowledge_store().search,
                task,
                5,
                public_only=public_only,
                owner_user_id=owner_user_id if not public_only and owner_user_id != "admin" else None,
            ),
            asyncio.to_thread(
                get_graph_store().search_subgraph,
                task,
                6,
                public_only=public_only,
                owner_user_id=owner_user_id if not public_only and owner_user_id != "admin" else None,
            ),
        )

        vector_context = "\n\n".join(
            f"Source: {item['title']} ({item.get('source_type', 'text')})\nContent: {item['text']}"
            for item in matches
        )
        graph_context = "\n".join(
            f"- {hit['label']} [{hit['type']}]"
            + (f" = {hit['value']}" if hit.get("value") else "")
            + (f" | {hit['summary']}" if hit.get("summary") else "")
            + (f" | Links: {'; '.join(hit['connections'])}" if hit.get("connections") else "")
            for hit in graph_hits
        )

        combined_context = "\n\n".join(
            part for part in (
                f"VECTOR CHUNKS:\n{vector_context}" if vector_context else "",
                f"KNOWLEDGE GRAPH ENTITIES:\n{graph_context}" if graph_context else "",
            )
            if part
        )

        sources = [{"title": item["title"], "score": item["score"]} for item in matches]

        if not combined_context:
            answer = (
                "No matching material was found in the local knowledge base or graph. "
                "Upload a note, PDF, DOCX, URL, or sync Today's Daily Pulse first."
            )
        else:
            mem_section = f"{memory_context}\n\n" if memory_context else ""
            prompt = (
                "You are the Knowledge Agent in AI Brain using Hybrid RAG (vector retrieval + knowledge graph). "
                "Answer using the supplied context and graph connections. "
                "If the context does not contain the full answer, state what is missing. "
                "Mention the source title(s) you used.\n\n"
                f"{mem_section}{combined_context}\n\n"
                f"USER QUESTION:\n{task}"
            )
            response = await get_llm().ainvoke(prompt)
            answer = extract_message_text(response)
    except Exception as exc:
        await emit_agent_event("agent_error", "knowledge", "error", str(exc), run_id=run_id)
        raise

    await emit_agent_event(
        "agent_completed",
        "knowledge",
        "completed",
        f"Retrieved {len(matches)} vector chunks & {len(graph_hits)} graph entities",
        run_id=run_id,
    )
    output: AgentOutput = {
        "agent": "knowledge",
        "subtask": task,
        "content": answer,
        "sources": sources,
    }
    return {
        "context": combined_context,
        "raw_sources": sources,
        "agent_outputs": [output],
    }


async def reasoning_agent(state: WorkerTaskState) -> dict:
    return await _run_llm_worker(
        state, "reasoning", "Analyzing structure, trade-offs, and step-by-step logic"
    )


async def research_agent(state: WorkerTaskState) -> dict:
    """Research specialist combining live web search (Google News, DuckDuckGo, Wikipedia) with Gemini."""
    run_id = state.get("run_id", "")
    task = state.get("subtask") or state["query"]
    memory_context = state.get("memory_context", "")
    lowered = f"{state['query']} {task}".lower()

    await emit_agent_event(
        "agent_started",
        "research",
        "running",
        "Searching live web sources and synthesizing research",
        run_id=run_id,
    )
    web_hits: list[dict] = []
    try:
        if any(term in lowered for term in LIVE_SEARCH_TERMS) or len(task.split()) >= 3:
            try:
                web_hits = await search_web_live(task, max_results=6)
            except Exception:
                web_hits = []

        web_context = "\n".join(
            f"- [{item['source']}] {item['title']}: {item['snippet']}"
            + (f" ({item['url']})" if item.get("url") else "")
            for item in web_hits
        )
        mem_section = f"{memory_context}\n\n" if memory_context else ""
        web_section = f"LIVE WEB SEARCH RESULTS:\n{web_context}\n\n" if web_context else ""
        prompt = (
            f"{AGENT_PROMPTS['research']}\n\n"
            f"{mem_section}{web_section}"
            f"ORIGINAL USER REQUEST:\n{state['query']}\n\n"
            f"ASSIGNED TASK:\n{task}"
        )
        response = await get_llm().ainvoke(prompt)
        content = extract_message_text(response)
    except Exception as exc:
        await emit_agent_event("agent_error", "research", "error", str(exc), run_id=run_id)
        raise

    sources = [{"title": f"{item['source']}: {item['title']}", "score": 0.85} for item in web_hits[:4]]
    await emit_agent_event(
        "agent_completed",
        "research",
        "completed",
        f"Research ready ({len(web_hits)} live web results)",
        run_id=run_id,
    )
    output: AgentOutput = {
        "agent": "research",
        "subtask": task,
        "content": content,
        "sources": sources,
    }
    return {"agent_outputs": [output], "raw_sources": sources}


async def general_agent(state: WorkerTaskState) -> dict:
    return await _run_llm_worker(
        state, "general", "Generating a general response with Gemini"
    )


def _deduplicate_sources(sources: list[dict]) -> list[dict]:
    best_by_title: dict[str, dict] = {}
    for item in sources:
        title = item.get("title", "Untitled")
        score = float(item.get("score", 0.0))
        existing = best_by_title.get(title)
        if existing is None or score > float(existing.get("score", 0.0)):
            best_by_title[title] = {"title": title, "score": score}
    return sorted(best_by_title.values(), key=lambda s: float(s["score"]), reverse=True)


async def synthesizer(state: BrainState) -> dict:
    """Merge parallel agent outputs and deduplicate sources into one final answer."""
    run_id = state.get("run_id", "")
    outputs = state.get("agent_outputs") or []
    merged_sources = _deduplicate_sources(state.get("raw_sources") or [])

    if not outputs:
        return {"answer": "No agent output was generated.", "sources": merged_sources}

    if len(outputs) == 1:
        return {"answer": outputs[0]["content"], "sources": merged_sources}

    await emit_agent_event(
        "agent_started",
        "synthesizer",
        "running",
        f"Synthesizing outputs from {len(outputs)} parallel agents",
        run_id=run_id,
    )

    sections = "\n\n".join(
        f"### {item['agent'].upper()} AGENT (Task: {item['subtask']})\n{item['content']}"
        for item in outputs
    )
    synthesis_prompt = (
        "You are the Synthesizer in AI Brain. Combine the parallel specialist outputs below "
        "into one clear, unified, non-redundant final response for the user. "
        "Preserve grounded source citations and resolve any overlap cleanly.\n\n"
        f"USER QUERY:\n{state['query']}\n\n"
        f"SPECIALIST OUTPUTS:\n{sections}"
    )
    try:
        response = await get_llm().ainvoke(synthesis_prompt)
        final_answer = extract_message_text(response)
    except Exception as exc:
        await emit_agent_event("agent_error", "synthesizer", "error", str(exc), run_id=run_id)
        raise

    await emit_agent_event(
        "agent_completed",
        "synthesizer",
        "completed",
        "Merged parallel agent outputs into final response",
        run_id=run_id,
    )
    return {"answer": final_answer, "sources": merged_sources}


def build_brain(checkpointer=None):
    graph = StateGraph(BrainState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("knowledge", knowledge_agent)
    graph.add_node("reasoning", reasoning_agent)
    graph.add_node("research", research_agent)
    graph.add_node("general", general_agent)
    graph.add_node("synthesizer", synthesizer)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        dispatch_agents,
        ["knowledge", "reasoning", "research", "general"],
    )
    graph.add_edge("knowledge", "synthesizer")
    graph.add_edge("reasoning", "synthesizer")
    graph.add_edge("research", "synthesizer")
    graph.add_edge("general", "synthesizer")
    graph.add_edge("synthesizer", END)
    return graph.compile(checkpointer=checkpointer)
