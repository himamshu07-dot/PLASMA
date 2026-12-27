"""Convenience helper to register all built-in PLASMA tool packs."""

from __future__ import annotations

from pathlib import Path

from plasma.memory.store import MemoryStore
from plasma.tools.automation_tools import WorkflowStore, register_automation_tools
from plasma.tools.code_tools import register_code_tools
from plasma.tools.file_tools import register_file_tools
from plasma.tools.memory_tools import register_memory_tools
from plasma.tools.registry import ToolRegistry
from plasma.tools.system_tools import register_system_tools
from plasma.tools.web_tools import register_web_tools


def build_default_registry(
    memory: MemoryStore,
    workflows: WorkflowStore,
    safe_root: Path,
    require_confirmation: bool = True,
) -> ToolRegistry:
    registry = ToolRegistry(memory=memory, require_confirmation=require_confirmation)
    register_system_tools(registry, safe_root=safe_root)
    register_file_tools(registry, safe_root=safe_root)
    register_code_tools(registry, safe_root=safe_root)
    register_web_tools(registry)
    register_memory_tools(registry, memory=memory)
    register_automation_tools(registry, store=workflows)
    return registry
