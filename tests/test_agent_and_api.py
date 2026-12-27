"""Integration tests for PlasmaAgent and FastAPI Web HUD endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from plasma.config import PlasmaConfig
from plasma.server.app import create_app


def _make_client(tmp_path: Path) -> TestClient:
    cfg = PlasmaConfig(
        data_dir=tmp_path / "data",
        safe_root=tmp_path,
        llm_backend="local",
        require_confirmation=True,
    )
    app = create_app(config=cfg)
    return TestClient(app)


def test_health_index_and_system_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    assert client.get("/").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "online"

    sys_info = client.get("/api/system")
    assert sys_info.status_code == 200
    assert "recommendation" in sys_info.json()


def test_chat_memory_and_reminder_flow(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r1 = client.post("/api/chat", json={"message": "remember that my project is called PLASMA"})
    assert r1.status_code == 200
    assert "Saved memory" in r1.json()["reply"]

    r2 = client.post("/api/chat", json={"message": "recall PLASMA"})
    assert r2.status_code == 200
    assert "PLASMA" in r2.json()["reply"]

    r3 = client.post("/api/chat", json={"message": "remind me to benchmark Whisper on GPU"})
    assert r3.status_code == 200
    assert "Added reminder" in r3.json()["reply"]

    reminders = client.get("/api/reminders").json()["reminders"]
    assert len(reminders) == 1

    # Confirm gate for shell command
    r4 = client.post("/api/chat", json={"message": "run command echo plasma_ok"})
    assert r4.status_code == 200
    pending = r4.json()["pending_confirmations"]
    assert len(pending) == 1

    approved = client.post("/api/confirm", json={"token": pending[0]["token"], "approve": True})
    assert approved.status_code == 200
    assert "plasma_ok" in approved.json()["output"]

    # Workflow invocation through router (regression test for tool arg named `name`)
    wf = client.post("/api/chat", json={"message": "run workflow system_briefing"})
    assert wf.status_code == 200
    assert "Workflow `system_briefing` results" in wf.json()["reply"]
