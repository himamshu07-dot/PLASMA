"""Tool decorator, JSON-schema generator, and audited execution registry."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, get_type_hints

from plasma.core.safety import RiskLevel
from plasma.memory.store import MemoryStore

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass
class ToolSpec:
    """Metadata and callable wrapper for a registered PLASMA tool."""

    name: str
    description: str
    func: Callable[..., Any]
    category: str = "general"
    risk: RiskLevel = RiskLevel.SAFE
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _build_json_schema(func: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in {"self", "cls"}:
            continue
        annotation = hints.get(param_name, str)
        origin = getattr(annotation, "__origin__", None)
        json_type = _PY_TO_JSON.get(origin or annotation, "string")
        properties[param_name] = {"type": json_type, "description": param_name.replace("_", " ")}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


@dataclass
class ToolResult:
    """Normalized return object from a tool execution."""

    tool_name: str
    ok: bool
    output: str
    data: Any = None
    requires_confirmation: bool = False
    risk: str = RiskLevel.SAFE.value


class ToolRegistry:
    """Central registry of callable PLASMA tools with audit logging."""

    def __init__(self, memory: MemoryStore | None = None, require_confirmation: bool = True) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.memory = memory
        self.require_confirmation = require_confirmation

    def register(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        category: str = "general",
        risk: RiskLevel = RiskLevel.SAFE,
    ) -> Callable[..., Any]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__
            tool_desc = description or (inspect.getdoc(fn) or tool_name).splitlines()[0]
            spec = ToolSpec(
                name=tool_name,
                description=tool_desc,
                func=fn,
                category=category,
                risk=risk,
                parameters=_build_json_schema(fn),
            )
            self._tools[tool_name] = spec
            return fn

        return decorator(func) if func is not None else decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        confirmed: bool = False,
    ) -> ToolResult:
        spec = self._tools.get(name)
        call_args = dict(args or {})
        if not spec:
            return ToolResult(tool_name=name, ok=False, output=f"Unknown tool: `{name}`.")

        if spec.risk == RiskLevel.BLOCKED:
            msg = f"Tool `{name}` is blocked by PLASMA safety policy."
            if self.memory:
                self.memory.log_audit(name, call_args, "blocked", msg)
            return ToolResult(tool_name=name, ok=False, output=msg, risk=spec.risk.value)

        if spec.risk == RiskLevel.CONFIRM and self.require_confirmation and not confirmed:
            msg = f"Action `{name}` requires your confirmation before executing."
            if self.memory:
                self.memory.log_audit(name, call_args, "awaiting_confirm", msg)
            return ToolResult(
                tool_name=name,
                ok=False,
                output=msg,
                requires_confirmation=True,
                risk=spec.risk.value,
            )

        try:
            raw = spec.func(**call_args)
            if isinstance(raw, tuple) and len(raw) == 2:
                output_text, data = str(raw[0]), raw[1]
            elif isinstance(raw, dict):
                output_text, data = raw.get("output", str(raw)), raw
            else:
                output_text, data = str(raw), raw

            if self.memory:
                self.memory.log_audit(name, call_args, "ok", output_text[:500])
            return ToolResult(tool_name=name, ok=True, output=output_text, data=data, risk=spec.risk.value)
        except Exception as exc:
            err = f"Error running `{name}`: {exc}"
            if self.memory:
                self.memory.log_audit(name, call_args, "error", err[:500])
            return ToolResult(tool_name=name, ok=False, output=err, risk=spec.risk.value)
