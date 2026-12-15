import { ChangeEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { BrainCircuit, FileUp, LogOut, MessageSquarePlus, Paperclip, Send, X } from "lucide-react";
import BrainScene, { GraphEdge, GraphNode } from "./BrainScene";

type Role = "admin" | "user";
type ChatMessage = {
  role: "user" | "assistant";
  text: string;
  sources?: string[];
  agents?: string[];
};
type Session = {
  id: string;
  title: string;
  owner_username?: string;
  owner_user_id?: string;
  message_count?: number;
};
type StoredDoc = {
  doc_id: string;
  title: string;
  source_type: string;
  owner_user_id?: string;
  chunks: number;
  created_at?: string;
};
type UserRecord = {
  id: string;
  username: string;
  created_at: string;
  sessions: number;
  documents: number;
};
type Memory = {
  id: string;
  category: string;
  fact: string;
  owner_username?: string;
};

const API = "http://127.0.0.1:8000";
const EMPTY_GRAPH: { nodes: GraphNode[]; edges: GraphEdge[] } = { nodes: [], edges: [] };

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem("ai_brain_access_token") || "");
  const [role, setRole] = useState<Role>("user");
  const [username, setUsername] = useState("");
  const [authView, setAuthView] = useState<"user" | "admin">("user");
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [loginName, setLoginName] = useState("");
  const [password, setPassword] = useState("");
  const [adminPasscode, setAdminPasscode] = useState("");
  const [authError, setAuthError] = useState("");
  const [authBusy, setAuthBusy] = useState(false);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sessionId, setSessionId] = useState("");
  const [documents, setDocuments] = useState<StoredDoc[]>([]);
  const [users, setUsers] = useState<UserRecord[]>([]);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [adminSession, setAdminSession] = useState("");
  const [adminMessages, setAdminMessages] = useState<ChatMessage[]>([]);
  const [graph, setGraph] = useState(EMPTY_GRAPH);
  const [graphScope, setGraphScope] = useState("");
  const [showBrain, setShowBrain] = useState(false);
  const [graphMode, setGraphMode] = useState<"brain" | "knowledge">("brain");
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<{
    id: string;
    source: string;
    target: string;
    relation: string;
  } | null>(null);
  const [agentStatus, setAgentStatus] = useState("READY");
  const [uploadStatus, setUploadStatus] = useState("");
  const [adminTitle, setAdminTitle] = useState("");
  const [adminContent, setAdminContent] = useState("");
  const [adminUrl, setAdminUrl] = useState("");
  const [adminIngestStatus, setAdminIngestStatus] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const adminFileInput = useRef<HTMLInputElement>(null);

  const headers = useCallback(
    (): Record<string, string> => (token ? { Authorization: `Bearer ${token}` } : {}),
    [token],
  );

  const apiError = async (response: Response) => {
    const body = await response.json().catch(() => ({}));
    return body.detail || `Request failed (HTTP ${response.status})`;
  };

  const loadGraph = useCallback(async () => {
    const response = await fetch(`${API}/knowledge/graph?limit=300`, { headers: headers() });
    if (!response.ok) throw new Error(await apiError(response));
    const data = await response.json();
    if (localStorage.getItem("ai_brain_access_token") !== token) return;
    setGraph({ nodes: data.nodes || [], edges: data.edges || [] });
    setGraphScope(data.stats?.scope || "");
  }, [headers, token]);

  const loadSessions = useCallback(async () => {
    const response = await fetch(`${API}/sessions`, { headers: headers() });
    if (!response.ok) throw new Error(await apiError(response));
    if (localStorage.getItem("ai_brain_access_token") !== token) return;
    setSessions((await response.json()).sessions || []);
  }, [headers, token]);

  const loadDocuments = useCallback(async () => {
    const response = await fetch(`${API}/documents`, { headers: headers() });
    if (!response.ok) throw new Error(await apiError(response));
    if (localStorage.getItem("ai_brain_access_token") !== token) return;
    setDocuments((await response.json()).documents || []);
  }, [headers, token]);

  const loadAdminData = useCallback(async () => {
    const [usersRes, sessionsRes, documentsRes, memoriesRes] = await Promise.all([
      fetch(`${API}/admin/users`, { headers: headers() }),
      fetch(`${API}/sessions`, { headers: headers() }),
      fetch(`${API}/documents`, { headers: headers() }),
      fetch(`${API}/memories`, { headers: headers() }),
    ]);
    for (const response of [usersRes, sessionsRes, documentsRes, memoriesRes]) {
      if (!response.ok) throw new Error(await apiError(response));
    }
    const [userData, sessionData, documentData, memoryData] = await Promise.all([
      usersRes.json(),
      sessionsRes.json(),
      documentsRes.json(),
      memoriesRes.json(),
    ]);
    if (localStorage.getItem("ai_brain_access_token") !== token) return;
    setUsers(userData.users || []);
    setSessions(sessionData.sessions || []);
    setDocuments(documentData.documents || []);
    setMemories(memoryData.memories || []);
  }, [headers, token]);

  useEffect(() => {
    if (!token) return;
    let active = true;
    (async () => {
      try {
        const [meRes, graphRes] = await Promise.all([
          fetch(`${API}/auth/me`, { headers: headers() }),
          fetch(`${API}/knowledge/graph?limit=300`, { headers: headers() }),
        ]);
        if (!meRes.ok) throw new Error("Your session has expired. Please sign in again.");
        const me = await meRes.json();
        const graphData = await graphRes.json();
        if (!active) return;
        const resolvedRole: Role = me.role === "admin" ? "admin" : "user";
        setRole(resolvedRole);
        setUsername(me.username || "");
        setGraph({ nodes: graphData.nodes || [], edges: graphData.edges || [] });
        setGraphScope(graphData.stats?.scope || "");
        if (resolvedRole === "admin") {
          await loadAdminData();
        } else {
          await Promise.all([loadSessions(), loadDocuments()]);
        }
      } catch {
        if (active) {
          localStorage.removeItem("ai_brain_access_token");
          setToken("");
        }
      }
    })();
    return () => {
      active = false;
    };
  }, [token, headers, loadAdminData, loadDocuments, loadSessions]);

  useEffect(() => {
    if (!token || role !== "admin") return;
    const socket = new WebSocket(`ws://127.0.0.1:8000/ws/events?token=${encodeURIComponent(token)}`);
    socket.onmessage = (event) => {
      const data = JSON.parse(event.data) as { type?: string; agent?: string };
      if (data.type === "agent_started") setAgentStatus(`${data.agent || "AGENT"} ACTIVE`);
      if (data.type === "agent_completed" || data.type === "agent_error") {
        setAgentStatus("READY");
      }
      if (data.type === "knowledge_updated") {
        void loadGraph();
        void loadAdminData();
      }
    };
    return () => socket.close();
  }, [token, role, loadAdminData, loadGraph]);

  async function authenticate(event: FormEvent) {
    event.preventDefault();
    setAuthError("");
    setAuthBusy(true);
    try {
      const register = authView === "user" && authMode === "register";
      const endpoint = register ? "/auth/register" : "/auth/login";
      const body = authView === "admin"
        ? { passcode: adminPasscode }
        : { username: loginName, password };
      const response = await fetch(`${API}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok) throw new Error(await apiError(response));
      const data = await response.json();
      localStorage.setItem("ai_brain_access_token", data.access_token);
      setRole(data.role);
      setUsername(data.username || "");
      setToken(data.access_token);
      setMessages([]);
      setSessionId("");
      setSessions([]);
      setDocuments([]);
      setUsers([]);
      setMemories([]);
      setGraph(EMPTY_GRAPH);
      setGraphScope("");
      setSelectedNode(null);
      setSelectedEdge(null);
      setPassword("");
      setAdminPasscode("");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unable to sign in.";
      setAuthError(
        message === "Failed to fetch"
          ? "Cannot reach the AI Brain API at 127.0.0.1:8000. Start the backend, then try again."
          : message,
      );
    } finally {
      setAuthBusy(false);
    }
  }

  function signOut() {
    localStorage.removeItem("ai_brain_access_token");
    setToken("");
    setRole("user");
    setUsername("");
    setMessages([]);
    setSessions([]);
    setDocuments([]);
    setUsers([]);
    setMemories([]);
    setSessionId("");
    setAdminSession("");
    setAdminMessages([]);
    setBusy(false);
    setUploadStatus("");
    setAdminIngestStatus("");
    setGraph(EMPTY_GRAPH);
    setGraphScope("");
    setSelectedNode(null);
    setSelectedEdge(null);
    setShowBrain(false);
  }

  async function selectSession(id: string) {
    const requestToken = token;
    setSessionId(id);
    if (!id) {
      setMessages([]);
      return;
    }
    try {
      const response = await fetch(`${API}/sessions/${encodeURIComponent(id)}`, { headers: headers() });
      if (!response.ok) throw new Error(await apiError(response));
      const data = await response.json();
      if (localStorage.getItem("ai_brain_access_token") !== requestToken) return;
      setMessages((data.messages || []).map((item: {
        role: "user" | "assistant";
        content: string;
        sources?: { title: string }[];
        agents_used?: string[];
      }) => ({
        role: item.role,
        text: item.content,
        sources: (item.sources || []).map((source) => source.title),
        agents: item.agents_used || [],
      })));
    } catch (error) {
      setUploadStatus(error instanceof Error ? error.message : "Could not load conversation.");
    }
  }

  async function sendMessage(event?: FormEvent) {
    event?.preventDefault();
    const message = input.trim();
    if (!message || busy) return;
    setMessages((current) => [...current, { role: "user", text: message }]);
    setInput("");
    setBusy(true);
    const requestToken = token;
    setAgentStatus("THINKING");
    try {
      const response = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { ...headers(), "Content-Type": "application/json" },
        body: JSON.stringify({ message, session_id: sessionId || null }),
      });
      if (!response.ok) throw new Error(await apiError(response));
      const data = await response.json();
      if (localStorage.getItem("ai_brain_access_token") !== requestToken) return;
      setSessionId(data.session_id);
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          text: data.answer,
          sources: (data.sources || []).map((source: { title: string }) => source.title),
          agents: data.agents_used || [],
        },
      ]);
      await loadSessions();
    } catch (error) {
      setMessages((current) => [
        ...current,
        { role: "assistant", text: `I couldn’t complete that request: ${error instanceof Error ? error.message : "Unknown error"}` },
      ]);
    } finally {
      setBusy(false);
      setAgentStatus("READY");
    }
  }

  async function uploadForUser(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    const requestToken = token;
    setUploadStatus(`Uploading ${file.name}…`);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${API}/documents/upload`, {
        method: "POST",
        headers: headers(),
        body: form,
      });
      if (!response.ok) throw new Error(await apiError(response));
      if (localStorage.getItem("ai_brain_access_token") !== requestToken) return;
      await Promise.all([loadDocuments(), loadGraph()]);
      setUploadStatus(`${file.name} is ready. Ask a question about it.`);
    } catch (error) {
      if (localStorage.getItem("ai_brain_access_token") !== requestToken) return;
      setUploadStatus(error instanceof Error ? error.message : "Upload failed.");
    } finally {
      event.target.value = "";
    }
  }

  async function uploadForAdmin(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setAdminIngestStatus(`Processing ${file.name}…`);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${API}/documents/upload`, {
        method: "POST",
        headers: headers(),
        body: form,
      });
      if (!response.ok) throw new Error(await apiError(response));
      setAdminIngestStatus(`${file.name} indexed successfully.`);
      await Promise.all([loadAdminData(), loadGraph()]);
    } catch (error) {
      setAdminIngestStatus(error instanceof Error ? error.message : "Upload failed.");
    } finally {
      event.target.value = "";
    }
  }

  async function addAdminNote(event: FormEvent) {
    event.preventDefault();
    setAdminIngestStatus("Indexing note…");
    try {
      const response = await fetch(`${API}/documents`, {
        method: "POST",
        headers: { ...headers(), "Content-Type": "application/json" },
        body: JSON.stringify({ title: adminTitle, content: adminContent }),
      });
      if (!response.ok) throw new Error(await apiError(response));
      setAdminTitle("");
      setAdminContent("");
      setAdminIngestStatus("Note indexed successfully.");
      await Promise.all([loadAdminData(), loadGraph()]);
    } catch (error) {
      setAdminIngestStatus(error instanceof Error ? error.message : "Note could not be indexed.");
    }
  }

  async function addAdminUrl(event: FormEvent) {
    event.preventDefault();
    setAdminIngestStatus("Fetching and indexing webpage…");
    try {
      const response = await fetch(`${API}/documents/url`, {
        method: "POST",
        headers: { ...headers(), "Content-Type": "application/json" },
        body: JSON.stringify({ url: adminUrl }),
      });
      if (!response.ok) throw new Error(await apiError(response));
      setAdminUrl("");
      setAdminIngestStatus("Webpage indexed successfully.");
      await Promise.all([loadAdminData(), loadGraph()]);
    } catch (error) {
      setAdminIngestStatus(error instanceof Error ? error.message : "Webpage could not be indexed.");
    }
  }

  async function deleteDocument(docId: string) {
    const response = await fetch(`${API}/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
      headers: headers(),
    });
    if (!response.ok) {
      setAdminIngestStatus(await apiError(response));
      return;
    }
    await Promise.all([loadAdminData(), loadGraph()]);
  }

  async function inspectAdminSession(id: string) {
    setAdminSession(id);
    if (!id) {
      setAdminMessages([]);
      return;
    }
    const response = await fetch(`${API}/sessions/${encodeURIComponent(id)}`, { headers: headers() });
    if (!response.ok) {
      setAdminMessages([{ role: "assistant", text: await apiError(response) }]);
      return;
    }
    const data = await response.json();
    setAdminMessages((data.messages || []).map((item: { role: "user" | "assistant"; content: string }) => ({
      role: item.role,
      text: item.content,
    })));
  }

  async function deleteMemory(id: string) {
    const response = await fetch(`${API}/memories/${encodeURIComponent(id)}`, {
      method: "DELETE",
      headers: headers(),
    });
    if (!response.ok) {
      setAdminIngestStatus(await apiError(response));
      return;
    }
    setMemories((current) => current.filter((memory) => memory.id !== id));
  }

  function chooseNode(node: GraphNode | null) {
    setSelectedNode(node);
    setSelectedEdge(null);
  }

  if (!token) {
    return (
      <main className="auth-page">
        <section className="auth-card">
          <div className="auth-brand"><BrainCircuit size={25} /><span>AI BRAIN</span></div>
          <p className="eyebrow">YOUR PERSONAL KNOWLEDGE WORKSPACE</p>
          <h1>{authView === "admin" ? "Admin sign in" : authMode === "register" ? "Create your account" : "Welcome back"}</h1>
          <p className="auth-description">Chat with your own documents, keep your conversations private, and open the 3D knowledge view whenever you need it.</p>
          <div className="auth-tabs">
            <button className={authView === "user" ? "active" : ""} onClick={() => { setAuthView("user"); setAuthError(""); }}>User</button>
            <button className={authView === "admin" ? "active" : ""} onClick={() => { setAuthView("admin"); setAuthError(""); }}>Admin</button>
          </div>
          <form onSubmit={authenticate} className="auth-form">
            {authView === "user" ? (
              <>
                <label>Username<input autoComplete="username" value={loginName} onChange={(event) => setLoginName(event.target.value)} required minLength={3} /></label>
                <label>Password<input autoComplete={authMode === "register" ? "new-password" : "current-password"} type="password" value={password} onChange={(event) => setPassword(event.target.value)} required minLength={authMode === "register" ? 8 : 1} /></label>
              </>
            ) : (
              <label>Admin passcode<input type="password" value={adminPasscode} onChange={(event) => setAdminPasscode(event.target.value)} required /></label>
            )}
            {authError && <p className="form-error">{authError}</p>}
            <button className="primary-button auth-submit" disabled={authBusy}>
              {authBusy ? "Please wait…" : authView === "admin" ? "Enter admin dashboard" : authMode === "register" ? "Create account" : "Sign in"}
            </button>
          </form>
          {authView === "user" && (
            <button className="auth-switch" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setAuthError(""); }}>
              {authMode === "login" ? "New here? Create an account" : "Already have an account? Sign in"}
            </button>
          )}
          <p className="auth-footnote">Each account has a private chat history, uploaded files, and knowledge graph.</p>
        </section>
      </main>
    );
  }

  if (role === "admin") {
    const ownerName = (id?: string) =>
      id === "admin" ? "Admin" : users.find((item) => item.id === id)?.username || id || "—";
    return (
      <main className="admin-shell">
        <header className="app-topbar">
          <div className="brand-lockup"><BrainCircuit /><div><b>AI BRAIN</b><small>ADMIN CONSOLE · FULL DATA ACCESS</small></div></div>
          <div className="topbar-actions"><span className="status-light">{agentStatus}</span><button className="ghost-button" onClick={signOut}><LogOut size={15} /> Sign out</button></div>
        </header>

        <section className="admin-overview">
          <div><p className="eyebrow">SYSTEM OVERVIEW</p><h1>Knowledge operations</h1><p className="muted">User-owned data stays isolated; the admin console can inspect every account’s indexed data and activity.</p></div>
          <div className="stat-grid">
            <div className="stat-card"><strong>{users.length}</strong><span>ACCOUNTS</span></div>
            <div className="stat-card"><strong>{documents.length}</strong><span>DOCUMENTS</span></div>
            <div className="stat-card"><strong>{sessions.length}</strong><span>CONVERSATIONS</span></div>
            <div className="stat-card"><strong>{graph.nodes.length} / {graph.edges.length}</strong><span>GRAPH NODES / EDGES</span></div>
          </div>
        </section>

        <section className="admin-main-grid">
          <section className="panel admin-graph-panel">
            <div className="section-heading"><div><p className="eyebrow">LIVE 3D REPRESENTATION · {graphScope || "FULL ADMIN GRAPH"}</p><h2>Brain & knowledge graph</h2></div><div className="toggle"><button className={graphMode === "brain" ? "selected" : ""} onClick={() => setGraphMode("brain")}>3D Brain</button><button className={graphMode === "knowledge" ? "selected" : ""} onClick={() => setGraphMode("knowledge")}>Knowledge</button></div></div>
            <div className="admin-scene">
              <BrainScene mode={graphMode} activeAgents={[]} nodes={graph.nodes} edges={graph.edges} selectedNodeId={selectedNode?.id || null} selectedEdgeId={selectedEdge?.id || null} onSelectNode={chooseNode} onSelectEdge={(edge) => setSelectedEdge(edge ? { id: edge.id, source: edge.sourceId, target: edge.targetId, relation: edge.relation } : null)} />
              {selectedNode && <div className="node-inspector"><div className="inspector-head"><span className="eyebrow">{selectedNode.type} · {ownerName(documents.find((doc) => doc.doc_id === selectedNode.doc_id)?.owner_user_id)}</span><button className="close-btn" onClick={() => chooseNode(null)}>×</button></div><h3>{selectedNode.label}</h3><p>{selectedNode.summary || "Knowledge graph node."}</p></div>}
              {selectedEdge && <div className="node-inspector"><div className="inspector-head"><span className="eyebrow">GRAPH RELATION</span><button className="close-btn" onClick={() => setSelectedEdge(null)}>×</button></div><h3>{selectedEdge.relation}</h3><p>{selectedEdge.source} ↔ {selectedEdge.target}</p></div>}
            </div>
            <div className="scene-footer"><span>SELECT A NODE OR EDGE TO INSPECT</span><span>DRAG TO ROTATE · SCROLL TO ZOOM</span></div>
          </section>
          <aside className="admin-side">
            <section className="panel admin-ingest">
              <p className="eyebrow">ADMIN KNOWLEDGE BASE</p><h2>Ingest knowledge</h2>
              <form onSubmit={addAdminNote}>
                <input value={adminTitle} onChange={(event) => setAdminTitle(event.target.value)} placeholder="Note title" required />
                <textarea value={adminContent} onChange={(event) => setAdminContent(event.target.value)} placeholder="Paste text to index…" rows={3} required />
                <button className="primary-button" disabled={!adminTitle.trim() || !adminContent.trim()}>Index note</button>
              </form>
              <input ref={adminFileInput} type="file" accept=".pdf,.docx,.txt,.md" onChange={uploadForAdmin} hidden />
              <button className="ghost-button full-width" onClick={() => adminFileInput.current?.click()}><FileUp size={15} /> Upload PDF, DOCX, TXT, or MD</button>
              <form className="admin-url-form" onSubmit={(event) => void addAdminUrl(event)}>
                <input type="url" value={adminUrl} onChange={(event) => setAdminUrl(event.target.value)} placeholder="https://example.com/article" required />
                <button className="ghost-button" disabled={!adminUrl.trim()}>Index URL</button>
              </form>
              {adminIngestStatus && <p className="upload-note">{adminIngestStatus}</p>}
            </section>
            <section className="panel admin-agent-card"><p className="eyebrow">ORCHESTRATION</p><h2>Agent activity</h2><p className="muted"><span className="pulse" /> {agentStatus}</p><p className="muted">Hybrid retrieval remains enabled: vector search, extracted graph entities, and source citations.</p></section>
          </aside>
        </section>

        <section className="admin-data-grid">
          <section className="panel data-panel"><div className="section-heading"><div><p className="eyebrow">ACCOUNT ISOLATION</p><h2>Users</h2></div></div>
            <div className="table-scroll"><table><thead><tr><th>Username</th><th>Created</th><th>Chats</th><th>Documents</th></tr></thead><tbody>
              {users.map((user) => <tr key={user.id}><td>{user.username}</td><td>{new Date(user.created_at).toLocaleDateString()}</td><td>{user.sessions}</td><td>{user.documents}</td></tr>)}
              {!users.length && <tr><td colSpan={4}>No user accounts yet.</td></tr>}
            </tbody></table></div>
          </section>
          <section className="panel data-panel"><div className="section-heading"><div><p className="eyebrow">INDEXED SOURCES</p><h2>Documents</h2></div><span className="count-pill">{documents.length}</span></div>
            <div className="table-scroll"><table><thead><tr><th>Title</th><th>Owner</th><th>Type</th><th>Chunks</th><th></th></tr></thead><tbody>
              {documents.map((doc) => <tr key={doc.doc_id}><td title={doc.title}>{doc.title}</td><td>{ownerName(doc.owner_user_id)}</td><td><span className="doc-tag">{doc.source_type}</span></td><td>{doc.chunks}</td><td><button className="icon-button" title="Delete document" onClick={() => void deleteDocument(doc.doc_id)}>×</button></td></tr>)}
              {!documents.length && <tr><td colSpan={5}>No indexed documents.</td></tr>}
            </tbody></table></div>
          </section>
          <section className="panel data-panel"><div className="section-heading"><div><p className="eyebrow">PERSISTENT CHAT DATA</p><h2>Conversations</h2></div></div>
            <div className="table-scroll"><table><thead><tr><th>Title</th><th>Owner</th><th>Messages</th><th></th></tr></thead><tbody>
              {sessions.map((session) => <tr key={session.id}><td title={session.title}>{session.title}</td><td>{session.owner_username || ownerName(session.owner_user_id)}</td><td>{session.message_count || 0}</td><td><button className="text-button" onClick={() => void inspectAdminSession(session.id)}>View</button></td></tr>)}
              {!sessions.length && <tr><td colSpan={4}>No conversations.</td></tr>}
            </tbody></table></div>
            {adminSession && <div className="conversation-preview"><div className="inspector-head"><b>{sessions.find((session) => session.id === adminSession)?.title || "Conversation"}</b><button className="close-btn" onClick={() => { setAdminSession(""); setAdminMessages([]); }}>×</button></div>{adminMessages.map((message, index) => <p key={index}><b>{message.role === "user" ? "USER" : "AI"}:</b> {message.text}</p>)}</div>}
          </section>
          <section className="panel data-panel"><div className="section-heading"><div><p className="eyebrow">LONG-TERM MEMORY</p><h2>Stored user memories</h2></div></div>
            <div className="memory-list">{memories.map((memory) => <div className="memory-row" key={memory.id}><span className="doc-tag">{memory.category}</span><span className="memory-fact">{memory.fact}</span><small>{memory.owner_username || "Admin"}</small><button className="icon-button" onClick={() => void deleteMemory(memory.id)}>×</button></div>)}{!memories.length && <p className="muted">No stored memories.</p>}</div>
          </section>
        </section>
        <footer className="app-footer">AI BRAIN · ADMIN DATA VIEW · HYBRID RETRIEVAL ACTIVE</footer>
      </main>
    );
  }

  return (
    <main className="user-app">
      <aside className="chat-sidebar">
        <div className="sidebar-brand"><BrainCircuit /><b>AI BRAIN</b></div>
        <button className="new-chat-button" onClick={() => { setSessionId(""); setMessages([]); setUploadStatus(""); }}><MessageSquarePlus size={16} /> New chat</button>
        <p className="eyebrow sidebar-label">RECENT</p>
        <nav className="history-list">
          {sessions.map((session) => <button key={session.id} className={`history-item ${session.id === sessionId ? "active" : ""}`} onClick={() => void selectSession(session.id)}><span>{session.title || "New chat"}</span></button>)}
          {!sessions.length && <p className="muted history-empty">Your conversations will appear here.</p>}
        </nav>
        <div className="sidebar-bottom"><span className="account-avatar">{username.slice(0, 1).toUpperCase() || "U"}</span><span className="account-name">{username}</span><button className="icon-button" title="Sign out" onClick={signOut}><LogOut size={16} /></button></div>
      </aside>
      <section className="chat-main">
        <header className="chat-topbar"><div><span className="online-dot" />Private workspace</div><span className="user-greeting">{username}</span></header>
        <div className={`conversation ${messages.length ? "" : "conversation-empty"}`}>
          {messages.length === 0 ? (
            <div className="welcome-block"><div className="welcome-icon"><BrainCircuit /></div><h1>What can I help you understand?</h1><p>Ask a question, or upload a document to search your own knowledge.</p>
              <div className="suggestion-row"><button onClick={() => setInput("Summarize the document I uploaded")}>Summarize my document</button><button onClick={() => setInput("What patterns connect my knowledge?")}>Explore knowledge patterns</button></div>
            </div>
          ) : messages.map((message, index) => (
            <article key={index} className={`chat-message ${message.role}`}>
              {message.role === "assistant" && <div className="assistant-mark"><BrainCircuit size={17} /></div>}
              <div className="message-content"><p>{message.text}</p>{message.sources?.length ? <div className="source-list">Sources: {message.sources.join(" · ")}</div> : null}{message.agents?.length ? <div className="agent-caption">{message.agents.join(" · ")}</div> : null}</div>
            </article>
          ))}
          {busy && <div className="chat-message assistant"><div className="assistant-mark"><BrainCircuit size={17} /></div><div className="typing-indicator"><i /><i /><i /></div></div>}
        </div>
        <div className="composer-wrap">
          {uploadStatus && <div className={`upload-note ${uploadStatus.toLowerCase().includes("could not") || uploadStatus.toLowerCase().includes("failed") ? "error" : ""}`}>{uploadStatus}</div>}
          <form className="user-composer" onSubmit={(event) => void sendMessage(event)}>
            <input ref={fileInput} type="file" accept=".pdf,.docx,.txt,.md" onChange={uploadForUser} hidden />
            <button type="button" className="composer-icon" title="Attach a document" onClick={() => fileInput.current?.click()}><Paperclip size={18} /></button>
            <textarea value={input} rows={1} placeholder="Message AI Brain…" onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(); } }} />
            <button type="submit" className="send-button" disabled={!input.trim() || busy} title="Send message"><Send size={17} /></button>
          </form>
          <div className="composer-actions"><span>Answers use your private files, knowledge graph, and live research.</span><button className="brain-open-button" onClick={() => setShowBrain(true)}><BrainCircuit size={17} /> 3D Knowledge</button></div>
          <p className="composer-disclaimer">AI Brain can make mistakes. Check important information.</p>
        </div>
      </section>
      {showBrain && (
        <div className="brain-overlay" role="dialog" aria-modal="true" aria-label="3D knowledge viewer">
          <section className="brain-modal">
            <header className="brain-modal-header"><div><p className="eyebrow">YOUR PRIVATE KNOWLEDGE MAP</p><h2>3D Brain & knowledge graph</h2></div><button className="icon-button close-modal" onClick={() => setShowBrain(false)} aria-label="Close 3D view"><X /></button></header>
            <div className="section-heading graph-toolbar"><p className="muted">{graph.nodes.length} nodes · {graph.edges.length} connections · private to {username}</p><div className="toggle"><button className={graphMode === "brain" ? "selected" : ""} onClick={() => setGraphMode("brain")}>3D Brain</button><button className={graphMode === "knowledge" ? "selected" : ""} onClick={() => setGraphMode("knowledge")}>Knowledge graph</button></div></div>
            <div className="user-scene"><BrainScene mode={graphMode} activeAgents={[]} nodes={graph.nodes} edges={graph.edges} selectedNodeId={selectedNode?.id || null} selectedEdgeId={selectedEdge?.id || null} onSelectNode={chooseNode} onSelectEdge={(edge) => setSelectedEdge(edge ? { id: edge.id, source: edge.sourceId, target: edge.targetId, relation: edge.relation } : null)} /></div>
            {selectedNode && <div className="graph-inspector"><div><b>{selectedNode.label}</b><p>{selectedNode.summary || "Connected knowledge node."}</p></div><button className="icon-button" onClick={() => chooseNode(null)}><X size={15} /></button></div>}
            {!graph.nodes.length && graphMode === "knowledge" && <p className="empty-graph-note">Upload a document and ask questions to build your private knowledge graph.</p>}
            <footer className="scene-footer"><span>SELECT A NODE TO INSPECT</span><span>DRAG TO ROTATE · SCROLL TO ZOOM</span></footer>
          </section>
        </div>
      )}
    </main>
  );
}
