"""FastAPI application for PLASMA REST API, WebSocket live HUD events, and static UI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from plasma import __version__
from plasma.config import PlasmaConfig
from plasma.core.agent import PlasmaAgent
from plasma.core.events import PlasmaEvent
from plasma.core.hardware import get_hardware_profile

STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = "hud"


class ConfirmRequest(BaseModel):
    token: str
    approve: bool = True


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    category: str = "fact"
    tags: str = ""
    importance: int = Field(default=3, ge=1, le=5)


class ReminderCreateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    due_at: str | None = None


class WorkflowCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = ""
    steps: list[dict[str, Any]] = Field(default_factory=list)


def create_app(config: PlasmaConfig | None = None) -> FastAPI:
    """Application factory enabling clean isolated test instances."""
    agent = PlasmaAgent(config=config)
    app = FastAPI(title="PLASMA Personal AI Assistant", version=__version__)
    app.state.agent = agent

    clients: set[WebSocket] = set()

    async def broadcast(event: PlasmaEvent) -> None:
        if not clients:
            return
        payload = event.to_dict()
        dead: list[WebSocket] = []
        for ws in list(clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    agent.events.subscribe(broadcast)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "online",
            "name": agent.config.name,
            "version": __version__,
            "provider": agent.provider.name,
            "model": agent.provider.model,
            "state": agent.events.state.value,
            "memory_stats": agent.memory.stats(),
        }

    @app.get("/api/system")
    async def system_telemetry() -> dict[str, Any]:
        profile = get_hardware_profile()
        return profile.to_dict()

    @app.post("/api/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        turn = await agent.handle_message_async(req.message, session_id=req.session_id)
        return {
            "reply": turn.reply,
            "provider": turn.provider,
            "model": turn.model,
            "tool_events": turn.tool_events,
            "pending_confirmations": turn.pending_confirmations,
        }

    @app.post("/api/confirm")
    async def confirm(req: ConfirmRequest) -> dict[str, Any]:
        result = await agent.resolve_confirmation(req.token, req.approve)
        return result

    @app.get("/api/messages")
    async def list_messages(session_id: str = "hud", limit: int = 40) -> dict[str, Any]:
        return {"messages": agent.memory.get_recent_messages(session_id=session_id, limit=limit)}

    @app.delete("/api/messages")
    async def clear_messages(session_id: str = "hud") -> dict[str, Any]:
        deleted = agent.memory.clear_session(session_id=session_id)
        return {"cleared": deleted}

    @app.get("/api/memories")
    async def list_memories(q: str = "", limit: int = 50) -> dict[str, Any]:
        items = agent.memory.recall(q, limit=limit) if q else agent.memory.list_memories(limit=limit)
        return {"memories": items}

    @app.post("/api/memories")
    async def create_memory(req: MemoryCreateRequest) -> dict[str, Any]:
        item = agent.memory.remember(
            content=req.content,
            category=req.category,
            tags=req.tags,
            importance=req.importance,
        )
        return {"memory": item}

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: int) -> dict[str, Any]:
        ok = agent.memory.forget(memory_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": memory_id}

    @app.get("/api/reminders")
    async def list_reminders(include_done: bool = False) -> dict[str, Any]:
        return {"reminders": agent.memory.list_reminders(include_done=include_done)}

    @app.post("/api/reminders")
    async def create_reminder(req: ReminderCreateRequest) -> dict[str, Any]:
        item = agent.memory.add_reminder(text=req.text, due_at=req.due_at)
        return {"reminder": item}

    @app.post("/api/reminders/{reminder_id}/complete")
    async def complete_reminder(reminder_id: int) -> dict[str, Any]:
        ok = agent.memory.complete_reminder(reminder_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Reminder not found")
        return {"completed": reminder_id}

    @app.get("/api/workflows")
    async def list_workflows() -> dict[str, Any]:
        return {"workflows": agent.workflows.load_all()}

    @app.post("/api/workflows")
    async def create_workflow(req: WorkflowCreateRequest) -> dict[str, Any]:
        wf = agent.workflows.upsert(req.name, req.description, req.steps)
        return {"workflow": wf}

    @app.post("/api/workflows/{name}/run")
    async def run_workflow(name: str) -> dict[str, Any]:
        res = await asyncio.to_thread(agent.registry.execute, "run_workflow", {"name": name})
        return {"ok": res.ok, "output": res.output}

    @app.get("/api/tools")
    async def list_tools() -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "category": t.category,
                    "risk": t.risk.value,
                }
                for t in agent.registry.list_tools()
            ]
        }

    @app.get("/api/audit")
    async def list_audit(limit: int = 40) -> dict[str, Any]:
        return {"entries": agent.memory.get_audit_log(limit=limit)}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        await ws.send_json(
            {
                "type": "state",
                "data": {"state": agent.events.state.value, "detail": "HUD connected"},
            }
        )
        try:
            while True:
                data = await ws.receive_json()
                if data.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            clients.discard(ws)
        except Exception:
            clients.discard(ws)

    return app


app = create_app()
