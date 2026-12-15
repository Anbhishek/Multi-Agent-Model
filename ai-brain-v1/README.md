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

- Windows 10/11 with PowerShell
- Git
- Python 3.11 or newer
- Node.js 20 or newer
- A Gemini API key
- Internet access for package installation, Gemini, and the first embedding-model download

## Share the project and run it on another Windows laptop

Share this repository link with collaborators:
https://github.com/Anbhishek/Multi-Agent-Model

This is a **source-code link**, not a hosted application URL. Each laptop runs its own local
instance and stores its own accounts, conversations, and documents; this setup does not sync data
between laptops. Every installer must provide their own Gemini API key.

### Requirements

- Git
- Python 3.11 or newer
- Node.js 20 or newer
- A Gemini API key from https://aistudio.google.com/apikey

### Install and start

Open PowerShell and run:

```powershell
git clone https://github.com/Anbhishek/Multi-Agent-Model.git
Set-Location .\Multi-Agent-Model\ai-brain-v1
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
.\start.ps1
```

`setup.ps1` creates the Python environment, installs backend and frontend packages, and securely
prompts for that laptop's Gemini API key and admin passcode. Secrets are written only to
`backend/.env`, which is ignored by Git. `start.ps1` opens separate backend and frontend terminals
and launches the browser at http://127.0.0.1:5173. Keep both terminals open while using the app;
close them to stop it. On first use, the local embedding model may also need to download.

Create a User account on the sign-in page. Admin sign-in uses the passcode entered during setup.
To start again later, open PowerShell in `Multi-Agent-Model\ai-brain-v1` and run `.\start.ps1`.

The backend health endpoint is http://127.0.0.1:8000/health and API docs are at
http://127.0.0.1:8000/docs.

### Manual start (optional)

In one PowerShell window, from `ai-brain-v1\backend`, run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second window, from `ai-brain-v1\frontend`, run:

```powershell
npm run dev -- --host 127.0.0.1
```

Then open http://127.0.0.1:5173.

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
