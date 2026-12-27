"""Automation workflow engine: save and run reusable multi-step PLASMA routines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from plasma.core.safety import RiskLevel
from plasma.tools.registry import ToolRegistry

DEFAULT_WORKFLOWS: dict[str, dict[str, Any]] = {
    "system_briefing": {
        "description": "Full JARVIS-style morning briefing: time, hardware/GPU telemetry, and open reminders.",
        "steps": [
            {"tool": "get_current_time", "args": {}},
            {"tool": "get_system_status", "args": {}},
            {"tool": "list_reminders", "args": {}},
        ],
    },
    "workspace_scan": {
        "description": "Inspect top-level files and locate Python source files in the workspace.",
        "steps": [
            {"tool": "list_files", "args": {"path": "."}},
            {"tool": "search_files", "args": {"pattern": "*.py", "path": "."}},
        ],
    },
}


class WorkflowStore:
    """JSON-backed store for multi-step automation workflows."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.save_all(DEFAULT_WORKFLOWS)

    def load_all(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return dict(DEFAULT_WORKFLOWS)

    def save_all(self, workflows: dict[str, dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(workflows, indent=2), encoding="utf-8")

    def upsert(self, name: str, description: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
        workflows = self.load_all()
        key = name.strip().lower().replace(" ", "_")
        workflows[key] = {"description": description.strip(), "steps": steps}
        self.save_all(workflows)
        return workflows[key]

    def delete(self, name: str) -> bool:
        workflows = self.load_all()
        key = name.strip().lower().replace(" ", "_")
        if key not in workflows:
            return False
        del workflows[key]
        self.save_all(workflows)
        return True


def register_automation_tools(registry: ToolRegistry, store: WorkflowStore) -> None:
    @registry.register(
        name="list_workflows",
        description="List all saved multi-step automation workflows.",
        category="automation",
        risk=RiskLevel.SAFE,
    )
    def list_workflows() -> str:
        workflows = store.load_all()
        if not workflows:
            return "No workflows configured yet."
        lines = [f"Available workflows ({len(workflows)}):"]
        for name, spec in workflows.items():
            lines.append(f"  - `{name}` ({len(spec.get('steps', []))} steps): {spec.get('description', '')}")
        return "\n".join(lines)

    @registry.register(
        name="run_workflow",
        description="Execute a saved multi-step automation workflow by name.",
        category="automation",
        risk=RiskLevel.SAFE,
    )
    def run_workflow(name: str) -> str:
        workflows = store.load_all()
        key = name.strip().lower().replace(" ", "_")
        spec = workflows.get(key)
        if not spec:
            available = ", ".join(workflows.keys()) or "none"
            return f"Workflow `{name}` not found. Available: {available}"

        sections = [f"Workflow `{key}` results:"]
        for idx, step in enumerate(spec.get("steps", []), 1):
            tool_name = step.get("tool", "")
            args = step.get("args", {})
            res = registry.execute(tool_name, args, confirmed=False)
            status = "OK" if res.ok else ("NEEDS CONFIRM" if res.requires_confirmation else "ERR")
            sections.append(f"\n[{idx}] {tool_name} ({status}):\n{res.output}")
        return "\n".join(sections)
