"""Long-term memory and reminder tools wired to MemoryStore."""

from __future__ import annotations

from plasma.core.safety import RiskLevel
from plasma.memory.store import MemoryStore
from plasma.tools.registry import ToolRegistry


def register_memory_tools(registry: ToolRegistry, memory: MemoryStore) -> None:
    @registry.register(
        name="remember_fact",
        description="Save a useful fact, preference, or project detail into PLASMA's long-term memory.",
        category="memory",
        risk=RiskLevel.SAFE,
    )
    def remember_fact(content: str, category: str = "fact", tags: str = "") -> str:
        item = memory.remember(content=content, category=category, tags=tags)
        return f"Saved memory #{item['id']} [{item['category']}]: {item['content']}"

    @registry.register(
        name="recall_memory",
        description="Search PLASMA's persistent long-term memory by keyword or topic.",
        category="memory",
        risk=RiskLevel.SAFE,
    )
    def recall_memory(query: str = "") -> str:
        items = memory.recall(query=query, limit=10)
        if not items:
            return "No matching memories found."
        lines = [f"Found {len(items)} memory item(s):"]
        for m in items:
            lines.append(f"  #{m['id']} [{m['category']}] {m['content']}")
        return "\n".join(lines)

    @registry.register(
        name="forget_memory",
        description="Delete a saved memory by its numeric ID.",
        category="memory",
        risk=RiskLevel.SAFE,
    )
    def forget_memory(memory_id: int) -> str:
        ok = memory.forget(int(memory_id))
        return f"Deleted memory #{memory_id}." if ok else f"Memory #{memory_id} not found."

    @registry.register(
        name="add_reminder",
        description="Create a task or reminder that persists across restarts.",
        category="memory",
        risk=RiskLevel.SAFE,
    )
    def add_reminder(text: str, due_at: str = "") -> str:
        item = memory.add_reminder(text=text, due_at=due_at or None)
        due = f" (due: {item['due_at']})" if item.get("due_at") else ""
        return f"Added reminder #{item['id']}: {item['text']}{due}"

    @registry.register(
        name="list_reminders",
        description="List all open reminders and tasks.",
        category="memory",
        risk=RiskLevel.SAFE,
    )
    def list_reminders() -> str:
        items = memory.list_reminders(include_done=False)
        if not items:
            return "You have no open reminders."
        lines = [f"Open reminders ({len(items)}):"]
        for r in items:
            due = f" — due {r['due_at']}" if r.get("due_at") else ""
            lines.append(f"  #{r['id']} {r['text']}{due}")
        return "\n".join(lines)

    @registry.register(
        name="complete_reminder",
        description="Mark a reminder as done by its numeric ID.",
        category="memory",
        risk=RiskLevel.SAFE,
    )
    def complete_reminder(reminder_id: int) -> str:
        ok = memory.complete_reminder(int(reminder_id))
        return (
            f"Completed reminder #{reminder_id}."
            if ok
            else f"Reminder #{reminder_id} not found."
        )
