from datetime import datetime, timezone
from fastapi import WebSocket
from typing import Any

_connections: dict[WebSocket, str] = {}


async def connect(websocket: WebSocket, role: str = "user") -> None:
    await websocket.accept()
    _connections[websocket] = role


def disconnect(websocket: WebSocket) -> None:
    _connections.pop(websocket, None)


async def publish(event: dict[str, Any], *, admin_only: bool = False) -> None:
    stale: list[WebSocket] = []
    for socket, role in list(_connections.items()):
        if admin_only and role != "admin":
            continue
        try:
            await socket.send_json(event)
        except Exception:
            stale.append(socket)
    for socket in stale:
        disconnect(socket)


async def emit_agent_event(
    event_type: str,
    agent: str,
    status: str,
    message: str,
    *,
    run_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    admin_only: bool = False,
) -> None:
    """Publish a structured WebSocket event for live UI orchestration tracking."""
    payload: dict[str, Any] = {
        "type": event_type,
        "agent": agent,
        "status": status,
        "message": message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if run_id:
        payload["run_id"] = run_id
    if metadata:
        payload["metadata"] = metadata
    await publish(payload, admin_only=admin_only)
