import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from app.auth import (
    Role,
    authenticate_user,
    create_admin_token,
    create_user_token,
    list_users,
    require_admin,
    require_authenticated_user,
    resolve_identity,
    resolve_role,
    register_user,
    verify_admin_passcode,
    verify_admin_token,
)
from app.config import get_settings
from app.events import connect, disconnect, emit_agent_event
from app.graph.workflow import build_brain
from app.knowledge.daily_pulse import get_cached_daily_pulse, refresh_daily_pulse
from app.knowledge.graph_store import get_graph_store
from app.knowledge.ingest import (
    extract_docx_text,
    extract_pdf_text,
    fetch_url_text,
    ingest_knowledge,
)
from app.knowledge.store import get_knowledge_store
from app.memory.store import get_memory_store

settings = get_settings()
brain = build_brain()

AGENT_REGISTRY = [
    {"id": "supervisor", "name": "Supervisor", "role": "LLM query analysis & dynamic routing"},
    {"id": "knowledge", "name": "Knowledge", "role": "Hybrid RAG: Qdrant vectors + Knowledge Graph"},
    {"id": "reasoning", "name": "Reasoning", "role": "Architecture, debugging & step-by-step logic"},
    {"id": "research", "name": "Research", "role": "Live web search (Google News/DDG/Wiki) & synthesis"},
    {"id": "general", "name": "General", "role": "Fast conversational & general responses"},
    {"id": "synthesizer", "name": "Synthesizer", "role": "Merges parallel agent outputs & sources"},
]

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety cap for local laptop ingestion.


def _account_owner(identity: dict[str, str]) -> str:
    if identity["role"] == "admin":
        return "admin"
    if identity["user_id"] == "public":
        raise HTTPException(status_code=401, detail="Sign in to access your account.")
    return identity["user_id"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncSqliteSaver.from_conn_string(str(settings.resolved_checkpoint_db_path)) as saver:
        app.state.brain = build_brain(checkpointer=saver)
        yield


app = FastAPI(
    title="AI Brain API",
    version="0.5.0",
    description="Local-first multi-agent AI system with Anatomical 3D Brain, Role-Based Access Control, Hybrid RAG, and Persistent Memory.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginRequest(BaseModel):
    username: str = Field(default="", max_length=40)
    password: str = Field(default="", max_length=200)
    passcode: str = Field(default="", max_length=200)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=8, max_length=200)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    session_id: str | None = Field(default=None, max_length=100)


class SessionCreateRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=80)


class DocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=200000)


class UrlIngestRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    title: str | None = Field(default=None, max_length=200)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "ai-brain-api",
        "version": "0.5.0",
    }


@app.post("/auth/login")
async def login(request: LoginRequest):
    if request.passcode:
        if not verify_admin_passcode(request.passcode):
            raise HTTPException(status_code=401, detail="Invalid admin passcode.")
        return {"access_token": create_admin_token(), "role": "admin", "username": "Admin"}
    user = authenticate_user(request.username, request.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return {
        "access_token": create_user_token(user),
        "role": "user",
        "username": user["username"],
        "user_id": user["id"],
    }


@app.post("/auth/register")
async def register(request: RegisterRequest):
    try:
        user = register_user(request.username, request.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "access_token": create_user_token(user),
        "role": "user",
        "username": user["username"],
        "user_id": user["id"],
    }


@app.get("/auth/me")
async def auth_me(identity: dict[str, str] = Depends(resolve_identity)):
    return {"role": identity["role"], "username": identity["username"], "user_id": identity["user_id"]}


@app.get("/admin/users")
async def admin_users(_: Role = Depends(require_admin)):
    await asyncio.to_thread(get_memory_store)
    return {"users": await asyncio.to_thread(list_users)}


@app.get("/agents")
async def list_agents():
    return {"agents": AGENT_REGISTRY}


@app.get("/sessions")
async def list_sessions(identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = None if identity["role"] == "admin" else _account_owner(identity)
    sessions = await asyncio.to_thread(get_memory_store().list_sessions, owner_user_id=owner_id)
    return {"sessions": sessions}


@app.post("/sessions")
async def create_session(request: SessionCreateRequest, identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = _account_owner(identity)
    session = await asyncio.to_thread(
        get_memory_store().ensure_session,
        None,
        request.title,
        owner_role=identity["role"],
        owner_user_id=owner_id,
    )
    return {"session": session}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str, identity: dict[str, str] = Depends(resolve_identity)):
    memory = get_memory_store()
    owner_id = _account_owner(identity)
    try:
        session = await asyncio.to_thread(
            memory.ensure_session,
            session_id,
            owner_role=identity["role"],
            owner_user_id=owner_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    messages = await asyncio.to_thread(memory.get_session_messages, session_id)
    return {"session": session, "messages": messages}


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str, identity: dict[str, str] = Depends(resolve_identity)):
    memory = get_memory_store()
    owner_id = _account_owner(identity)
    try:
        await asyncio.to_thread(
            memory.ensure_session,
            session_id,
            owner_role=identity["role"],
            owner_user_id=owner_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    await asyncio.to_thread(memory.delete_session, session_id)
    return {"status": "deleted", "session_id": session_id}


@app.get("/memories")
async def list_memories(identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = None if identity["role"] == "admin" else _account_owner(identity)
    memories = await asyncio.to_thread(get_memory_store().list_memories, owner_user_id=owner_id)
    return {"memories": memories}


@app.delete("/memories/{memory_id}")
async def delete_memory(memory_id: str, _: Role = Depends(require_admin)):
    await asyncio.to_thread(get_memory_store().delete_memory, memory_id)
    return {"status": "deleted", "memory_id": memory_id}


@app.post("/chat")
async def chat(request: ChatRequest, identity: dict[str, str] = Depends(resolve_identity)):
    run_id = str(uuid4())
    role: Role = "admin" if identity["role"] == "admin" else "user"
    owner_id = (
        "admin"
        if role == "admin"
        else identity["user_id"]
        if identity["user_id"] != "public"
        else f"guest:{uuid4()}"
    )
    memory = get_memory_store()
    try:
        session = await asyncio.to_thread(
            memory.ensure_session,
            request.session_id,
            owner_role=role,
            owner_user_id=owner_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    session_id = session["id"]
    memory_context = await asyncio.to_thread(
        memory.build_memory_context,
        session_id,
        include_long_term=True,
        owner_user_id=owner_id,
    )

    await asyncio.to_thread(
        memory.add_message,
        session_id=session_id,
        role="user",
        content=request.message,
        owner_user_id=owner_id,
        owner_role=role,
    )

    active_brain = getattr(app.state, "brain", None) or brain
    try:
        result = await active_brain.ainvoke(
            {
                "run_id": run_id,
                "session_id": session_id,
                "access_role": role,
                "owner_user_id": owner_id,
                "query": request.message,
                "memory_context": memory_context,
                "route": "",
                "selected_agents": [],
                "execution_mode": "single",
                "routing_reason": "",
                "subtasks": {},
                "context": "",
                "answer": "",
            },
            config={"configurable": {"thread_id": session_id}},
        )

        answer = result.get("answer", "")
        route = result.get("route", "unknown")
        agents_used = result.get("selected_agents", [])
        execution_mode = result.get("execution_mode", "single")
        routing_reason = result.get("routing_reason", "")
        sources = result.get("sources", [])

        await asyncio.to_thread(
            memory.add_message,
            session_id=session_id,
            role="assistant",
            content=answer,
            route=route,
            agents_used=agents_used,
            execution_mode=execution_mode,
            routing_reason=routing_reason,
            sources=sources,
            owner_user_id=owner_id,
            owner_role=role,
        )
        learned = await memory.extract_and_save_memories(
            session_id, request.message, answer, owner_user_id=owner_id
        )

        return {
            "run_id": run_id,
            "session_id": session_id,
            "access_role": role,
            "answer": answer,
            "route": route,
            "agents_used": agents_used,
            "execution_mode": execution_mode,
            "routing_reason": routing_reason,
            "agent_outputs": [
                {
                    "agent": item.get("agent", ""),
                    "subtask": item.get("subtask", ""),
                    "content": item.get("content", ""),
                }
                for item in result.get("agent_outputs", [])
            ],
            "sources": sources,
            "memories_learned": learned,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/documents")
async def list_documents(identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = None if identity["role"] == "admin" else _account_owner(identity)
    docs = await asyncio.to_thread(
        get_knowledge_store().list_documents, owner_user_id=owner_id
    )
    return {"documents": docs}


@app.post("/documents")
async def add_document(request: DocumentRequest, identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = _account_owner(identity)
    try:
        result = await ingest_knowledge(
            title=request.title,
            content=request.content,
            source_type="text",
            owner_user_id=owner_id,
        )
        await asyncio.to_thread(get_memory_store().record_document, result, owner_id)
        return {"status": "stored", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...), identity: dict[str, str] = Depends(resolve_identity)
):
    filename = file.filename or "uploaded_file"
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".docx", ".txt", ".md"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload .pdf, .docx, .txt, or .md.",
        )
    owner_id = _account_owner(identity)

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")

    try:
        if ext == ".pdf":
            text = await asyncio.to_thread(extract_pdf_text, raw)
            source_type = "pdf"
        elif ext == ".docx":
            text = await asyncio.to_thread(extract_docx_text, raw)
            source_type = "docx"
        else:
            text = raw.decode("utf-8", errors="replace")
            source_type = "text"

        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract readable text from file.")

        result = await ingest_knowledge(
            title=filename,
            content=text,
            source_type=source_type,
            source_uri=filename,
            owner_user_id=owner_id,
        )
        await asyncio.to_thread(get_memory_store().record_document, result, owner_id)
        return {"status": "stored", **result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/documents/url")
async def ingest_url(request: UrlIngestRequest, identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = _account_owner(identity)
    try:
        extracted_title, text = await fetch_url_text(request.url)
        if not text.strip():
            raise HTTPException(status_code=400, detail="No readable text found at that URL.")
        result = await ingest_knowledge(
            title=request.title or extracted_title,
            content=text,
            source_type="url",
            source_uri=request.url,
            owner_user_id=owner_id,
        )
        await asyncio.to_thread(get_memory_store().record_document, result, owner_id)
        return {"status": "stored", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, identity: dict[str, str] = Depends(resolve_identity)):
    owner_id = None if identity["role"] == "admin" else _account_owner(identity)
    memory = get_memory_store()
    if owner_id and not await asyncio.to_thread(memory.can_access_document, doc_id, owner_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        await asyncio.gather(
            asyncio.to_thread(
                get_knowledge_store().delete_document, doc_id, owner_user_id=owner_id
            ),
            asyncio.to_thread(
                get_graph_store().delete_document_graph, doc_id, owner_user_id=owner_id
            ),
        )
        await asyncio.to_thread(memory.delete_document_record, doc_id)
        await emit_agent_event(
            "knowledge_updated",
            "knowledge",
            "completed",
            f"Removed document {doc_id} from vector store and graph",
            metadata={"doc_id": doc_id, "deleted": True},
            admin_only=True,
        )
        return {"status": "deleted", "doc_id": doc_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/knowledge/graph")
async def get_knowledge_graph(limit: int = 120, identity: dict[str, str] = Depends(resolve_identity)):
    clamped = max(1, min(limit, 300))
    if identity["role"] == "admin":
        return await asyncio.to_thread(get_graph_store().get_graph, clamped)
    return await asyncio.to_thread(
        get_graph_store().get_graph,
        clamped,
        owner_user_id=identity["user_id"] if identity["user_id"] != "public" else None,
        public_only=identity["user_id"] == "public",
    )


@app.get("/daily-pulse")
async def get_daily_pulse(refresh: bool = False):
    cached = get_cached_daily_pulse()
    if refresh or cached is None:
        return await refresh_daily_pulse(force=refresh)
    return cached


@app.post("/daily-pulse/refresh")
async def trigger_daily_pulse_refresh():
    return await refresh_daily_pulse(force=True)


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket, token: str | None = Query(default=None)):
    role: Role = "admin" if verify_admin_token(token) else "user"
    await connect(websocket, role=role)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        disconnect(websocket)
    except Exception:
        disconnect(websocket)
