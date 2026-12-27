"""Core PLASMA agent loop: memory context, LLM tool-calling, safety confirmations, and events."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from plasma.config import PlasmaConfig
from plasma.core.events import AssistantState, EventBus
from plasma.core.hardware import get_hardware_profile
from plasma.llm.base import LLMProvider
from plasma.llm.local_router import LocalRouterProvider
from plasma.llm.ollama_provider import OllamaProvider
from plasma.llm.openai_provider import OpenAICompatProvider
from plasma.memory.store import MemoryStore
from plasma.tools.automation_tools import WorkflowStore
from plasma.tools.builtin import build_default_registry
from plasma.tools.registry import ToolRegistry


@dataclass
class PendingConfirmation:
    token: str
    tool_name: str
    arguments: dict[str, Any]
    reason: str
    session_id: str


@dataclass
class AgentTurnResult:
    reply: str
    provider: str
    model: str
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    pending_confirmations: list[dict[str, Any]] = field(default_factory=list)


def select_provider(config: PlasmaConfig) -> LLMProvider:
    """Choose the best available LLM backend according to config."""
    backend = config.llm_backend

    ollama = OllamaProvider(base_url=config.ollama_base_url, model=config.ollama_model)
    openai = OpenAICompatProvider(
        base_url=config.openai_base_url,
        api_key=config.openai_api_key,
        model=config.openai_model,
    )
    local = LocalRouterProvider()

    if backend == "ollama":
        return ollama if ollama.is_available() else local
    if backend == "openai":
        return openai if openai.is_available() else local
    if backend == "local":
        return local

    # auto mode: prefer local CUDA Ollama -> configured OpenAI-compat -> built-in router
    if ollama.is_available():
        return ollama
    if openai.is_available():
        return openai
    return local


class PlasmaAgent:
    """Central brain of PLASMA connecting LLM reasoning, memory, tools, and live events."""

    def __init__(self, config: PlasmaConfig | None = None) -> None:
        self.config = config or PlasmaConfig()
        self.events = EventBus()
        self.memory = MemoryStore(self.config.db_path)
        self.workflows = WorkflowStore(self.config.workflows_path)
        self.registry: ToolRegistry = build_default_registry(
            memory=self.memory,
            workflows=self.workflows,
            safe_root=self.config.safe_root,
            require_confirmation=self.config.require_confirmation,
        )
        self.provider: LLMProvider = select_provider(self.config)
        self.pending: dict[str, PendingConfirmation] = {}
        self.max_tool_steps = 5

    def refresh_provider(self) -> tuple[str, str]:
        self.provider = select_provider(self.config)
        return self.provider.name, self.provider.model

    def _system_prompt(self, user_text: str) -> str:
        hw = get_hardware_profile()
        gpu_line = (
            f"{hw.gpus[0].name} ({hw.gpus[0].vram_total_gb} GB VRAM)"
            if hw.gpus
            else "No NVIDIA GPU detected (CPU fallback)"
        )
        memories = self.memory.memory_context(query=user_text, max_items=8)
        return (
            f"You are {self.config.name}, a sharp, calm, loyal, and concise personal AI assistant "
            f"inspired by Tony Stark's JARVIS. Address the user respectfully (e.g., {self.config.user_name}).\n"
            f"Hardware: {hw.os_name}, {hw.cpu_cores} cores, {hw.ram_total_gb:.1f} GB RAM, GPU: {gpu_line}.\n"
            "You have access to local tools for system diagnostics, file management, Python code analysis, "
            "web search, persistent memory, reminders, and automation workflows. "
            "Always use tools when an action or live lookup is requested. Never fabricate tool output.\n\n"
            f"Relevant Long-Term Memories:\n{memories}"
        )

    def handle_message(self, user_text: str, session_id: str = "default") -> AgentTurnResult:
        """Synchronous convenience wrapper for CLI/tests."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.handle_message_async(user_text, session_id=session_id))
        raise RuntimeError("Use `await agent.handle_message_async(...)` inside an active event loop.")

    async def handle_message_async(self, user_text: str, session_id: str = "default") -> AgentTurnResult:
        """Process one user turn with tool-calling loop, confirmation gates, and HUD events."""
        text = user_text.strip()
        if not text:
            return AgentTurnResult(
                reply="I'm listening. What can I help you with?",
                provider=self.provider.name,
                model=self.provider.model,
            )

        await self.events.set_state(AssistantState.THINKING, f"Processing: {text[:60]}")
        self.memory.add_message("user", text, session_id=session_id)

        history = self.memory.get_recent_messages(session_id=session_id, limit=12)
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt(text)}]
        for item in history:
            if item["role"] in {"user", "assistant"}:
                messages.append({"role": item["role"], "content": item["content"]})

        tool_schemas = self.registry.openai_schemas()
        tool_events: list[dict[str, Any]] = []
        pending_list: list[dict[str, Any]] = []
        final_reply = ""

        try:
            for _ in range(self.max_tool_steps):
                resp = await asyncio.to_thread(self.provider.chat, messages, tool_schemas)
                if not resp.tool_calls:
                    final_reply = resp.content or "Done."
                    break

                # Record assistant tool-call message
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )

                for tc in resp.tool_calls:
                    await self.events.set_state(AssistantState.EXECUTING, f"Running {tc.name}")
                    result = await asyncio.to_thread(self.registry.execute, tc.name, tc.arguments)
                    event_payload = {
                        "tool": tc.name,
                        "args": tc.arguments,
                        "ok": result.ok,
                        "output": result.output,
                        "risk": result.risk,
                        "requires_confirmation": result.requires_confirmation,
                    }
                    tool_events.append(event_payload)
                    await self.events.emit("tool", **event_payload)

                    if result.requires_confirmation:
                        token = uuid.uuid4().hex[:10]
                        self.pending[token] = PendingConfirmation(
                            token=token,
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            reason=result.output,
                            session_id=session_id,
                        )
                        pending_payload = {
                            "token": token,
                            "tool": tc.name,
                            "args": tc.arguments,
                            "reason": result.output,
                        }
                        pending_list.append(pending_payload)
                        await self.events.emit("confirm_required", **pending_payload)
                        final_reply = (
                            f"Action `{tc.name}` with arguments `{json.dumps(tc.arguments)}` "
                            "is marked as state-changing. Please confirm to execute it."
                        )
                        await self.events.set_state(AssistantState.AWAITING_CONFIRM, tc.name)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": "Awaiting user confirmation.",
                            }
                        )
                        break

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": result.output,
                        }
                    )

                if pending_list:
                    break
            else:
                final_reply = tool_events[-1]["output"] if tool_events else "Completed tool steps."
        except Exception as exc:
            await self.events.set_state(AssistantState.ERROR, str(exc))
            final_reply = f"I encountered an error while processing that request: {exc}"

        self.memory.add_message(
            "assistant", final_reply, session_id=session_id, tool_calls=tool_events or None
        )
        await self.events.emit(
            "reply",
            text=final_reply,
            provider=self.provider.name,
            model=self.provider.model,
            tools=tool_events,
        )
        if not pending_list:
            await self.events.set_state(AssistantState.IDLE, "Ready")

        return AgentTurnResult(
            reply=final_reply,
            provider=self.provider.name,
            model=self.provider.model,
            tool_events=tool_events,
            pending_confirmations=pending_list,
        )

    async def resolve_confirmation(self, token: str, approve: bool) -> dict[str, Any]:
        """Approve or reject a pending risky tool action."""
        item = self.pending.pop(token, None)
        if not item:
            return {"ok": False, "output": "Confirmation token expired or not found."}

        if not approve:
            self.memory.log_audit(item.tool_name, item.arguments, "cancelled", "Rejected by user.")
            await self.events.set_state(AssistantState.IDLE, "Action cancelled")
            return {"ok": True, "approved": False, "tool": item.tool_name, "output": f"Cancelled `{item.tool_name}`."}

        await self.events.set_state(AssistantState.EXECUTING, f"Confirmed {item.tool_name}")
        result = await asyncio.to_thread(
            self.registry.execute, item.tool_name, item.arguments, confirmed=True
        )
        await self.events.emit(
            "tool",
            tool=item.tool_name,
            args=item.arguments,
            ok=result.ok,
            output=result.output,
            risk=result.risk,
            confirmed=True,
        )
        self.memory.add_message(
            "assistant",
            f"Confirmed `{item.tool_name}`:\n{result.output}",
            session_id=item.session_id,
        )
        await self.events.set_state(AssistantState.IDLE, "Ready")
        return {
            "ok": result.ok,
            "approved": True,
            "tool": item.tool_name,
            "output": result.output,
        }
