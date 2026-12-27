"""Tests for safety guardrails, sandboxed file tools, code analyzer, and workflow runner."""

from pathlib import Path

import pytest

from plasma.core.safety import RiskLevel, classify_command_risk, resolve_safe_path
from plasma.memory.store import MemoryStore
from plasma.tools.automation_tools import WorkflowStore
from plasma.tools.builtin import build_default_registry


def test_command_risk_classification() -> None:
    assert classify_command_risk("echo hello")[0] == RiskLevel.SAFE
    assert classify_command_risk("rm old_file.txt")[0] == RiskLevel.CONFIRM
    assert classify_command_risk("rm -rf /")[0] == RiskLevel.BLOCKED
    assert classify_command_risk("shutdown now")[0] == RiskLevel.BLOCKED


def test_path_traversal_blocked(tmp_path: Path) -> None:
    safe_root = tmp_path / "workspace"
    safe_root.mkdir()
    ok = resolve_safe_path("notes/todo.txt", safe_root)
    assert ok == (safe_root / "notes/todo.txt").resolve()

    with pytest.raises(PermissionError):
        resolve_safe_path("../../etc/passwd", safe_root)


def test_tools_file_code_and_confirmation(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "plasma.db")
    wf = WorkflowStore(tmp_path / "workflows.json")
    reg = build_default_registry(memory=mem, workflows=wf, safe_root=tmp_path, require_confirmation=True)
    try:
        # Unconfirmed risky write_file should ask confirmation
        res_pending = reg.execute("write_file", {"path": "sample.py", "content": "def greet():\n    return 'hi'\n"})
        assert not res_pending.ok
        assert res_pending.requires_confirmation

        # Confirmed write succeeds
        res_ok = reg.execute(
            "write_file",
            {"path": "sample.py", "content": "def greet():\n    return 'hi'\n"},
            confirmed=True,
        )
        assert res_ok.ok

        # AST analyzer sees the function
        analysis = reg.execute("analyze_python_file", {"path": "sample.py"})
        assert analysis.ok
        assert "greet" in analysis.output

        # Workflow executes cleanly
        wf_res = reg.execute("run_workflow", {"name": "system_briefing"})
        assert wf_res.ok
        assert "get_current_time" in wf_res.output
    finally:
        mem.close()
