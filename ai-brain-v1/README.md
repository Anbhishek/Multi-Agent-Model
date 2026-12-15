# AI Brain v1 — Local-first multi-agent starter

A local development starter with:
- FastAPI backend
- Separate user accounts and admin passcode sign-in
- Account-scoped conversations, uploaded documents, memories, and knowledge graphs
- LangGraph supervisor routing
- Gemini cloud model calls
- Qdrant persistent local vector store
- FastEmbed local embeddings
- React + Three.js neural/knowledge graph visualization
- WebSocket agent activity events

## Architecture notes

The backend, Qdrant data and frontend run locally. Gemini calls go to Google's cloud API.
The first version has a supervisor, a knowledge agent and a general agent. The supervisor
uses simple deterministic routing to keep the first milestone debuggable. Replace this
with an LLM-based router after the baseline works.

## Requirements

- Windows 11
- Python 3.11 or 3.12
- Node.js 20+
- VS Code
- Gemini API key
- Internet connection for Gemini and the first FastEmbed model download

## 1. Backend setup (PowerShell)

Open PowerShell in the `backend` directory:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `backend/.env` and add your Gemini API key.

Start the API:

```powershell
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs
Health: http://127.0.0.1:8000/health

Keep this backend terminal running while using the frontend. If sign-in says it cannot reach the API,
open a terminal in `backend`, activate `.venv`, and run `uvicorn app.main:app --reload`.

## 2. Frontend setup

Open a second terminal in `frontend`:

```powershell
npm install
npm run dev
```

Open the Vite URL, normally http://localhost:5173.

## 3. First test

1. Check `/health`.
2. Create a User account in the sign-in screen, then ask a question in chat.
3. Attach a PDF, DOCX, TXT, or Markdown file and ask a question about it.
4. Open **3D Knowledge** to inspect your private brain and graph.
5. Sign in as Admin to review accounts, conversations, memories, indexed documents, and the complete graph.

The first use of FastEmbed downloads its embedding model. This is expected.

## 4. Local data

- Qdrant persistent data: `backend/data/qdrant/`
- Accounts, sessions, memories, and document ownership metadata: `backend/data/memory.db`
- Uploaded document chunks: stored in Qdrant payloads
- API keys: `backend/.env` (never commit this file)

User passwords are stored as salted PBKDF2 hashes. Signed access tokens expire after 24 hours.
Set a unique `ADMIN_PASSCODE` and `ADMIN_TOKEN_SECRET` in `backend/.env` before deployment.

## 5. Important v1 limitations

- The supervisor uses keyword-based routing, not autonomous planning yet.
- Knowledge ingestion supports PDF, DOCX, TXT, Markdown, notes, and URLs.
- The 3D brain is a procedural neural visualization, not a medical/biological brain scan.
- The knowledge graph is persisted locally in SQLite; Neo4j can be enabled in configuration.
- No web-browsing, shell execution, email sending or other side-effect tools are enabled.
- Configure HTTPS, rate limiting, account-recovery policy, and production-grade secret management before public deployment.

## Next engineering milestones

1. Account recovery and administrator-managed account lifecycle.
2. Production deployment hardening, monitoring, and evaluation.
3. Human approval gates, tool permissions, retries, and token budgets.
