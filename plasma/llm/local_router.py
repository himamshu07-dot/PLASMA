"""Zero-dependency smart intent router so PLASMA works immediately even without Ollama or API keys."""

from __future__ import annotations

import re
import uuid
from typing import Any

from plasma.llm.base import LLMResponse, ToolCall


class LocalRouterProvider:
    """Deterministic intent-to-tool router used when no external LLM backend is online."""

    name = "local"
    model = "intent-router-v1"

    def is_available(self) -> bool:
        return True

    def _call(self, tool_name: str, /, **args: Any) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=[ToolCall(id=f"local_{uuid.uuid4().hex[:8]}", name=tool_name, arguments=args)],
            provider=self.name,
            model=self.model,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if not messages:
            return LLMResponse(content="Online and ready.", provider=self.name, model=self.model)

        last = messages[-1]
        # After a tool result has been fed back, summarize it cleanly for the user.
        if last.get("role") == "tool":
            tool_output = str(last.get("content", "")).strip()
            return LLMResponse(content=tool_output, provider=self.name, model=self.model)

        text = str(last.get("content", "")).strip()
        low = text.lower()

        # Greetings & identity
        if re.fullmatch(r"(hi|hello|hey|yo|good (morning|afternoon|evening)|wake up|plasma)[\s!.?]*", low):
            return LLMResponse(
                content=(
                    "At your service. All core PLASMA systems are online. "
                    "Ask me to check your GPU/system status, remember facts, manage files, "
                    "analyze Python code, run a workflow, or search the web."
                ),
                provider=self.name,
                model=self.model,
            )

        if any(p in low for p in ("who are you", "what can you do", "help", "commands")):
            return LLMResponse(
                content=(
                    "I am PLASMA — your local-first personal AI assistant.\n"
                    "Try commands like:\n"
                    "  • `check my gpu` or `system status`\n"
                    "  • `what time is it`\n"
                    "  • `remember that my favorite language is Python`\n"
                    "  • `recall Python` or `show memories`\n"
                    "  • `remind me to study PyTorch CUDA tomorrow`\n"
                    "  • `list reminders` or `complete reminder 1`\n"
                    "  • `list files` or `search files *.py`\n"
                    "  • `analyze python file plasma/config.py`\n"
                    "  • `search code MemoryStore`\n"
                    "  • `search web CUDA programming`\n"
                    "  • `run workflow system_briefing` or `list workflows`\n"
                    "  • `open vscode` / `open terminal`\n\n"
                    "Tip: Connect Ollama with your NVIDIA GPU on your laptop for full natural-language reasoning!"
                ),
                provider=self.name,
                model=self.model,
            )

        # Explicit command prefixes MUST be checked before broad keyword fallbacks (e.g. "remind me to ... GPU")

        # Workflows
        m = re.search(r"(?:run|execute|start)\s+(?:workflow|routine|macro)\s+([a-zA-Z0-9_\- ]+)", text, re.IGNORECASE)
        if m:
            return self._call("run_workflow", name=m.group(1).strip())
        if any(k in low for k in ("list workflows", "show workflows", "my workflows", "automations")):
            return self._call("list_workflows")

        # Memory: remember
        m = re.match(r"^(?:remember(?:\s+that)?|save\s+(?:this|memory|fact)[:\s]+|note\s+that)\s+(.+)", text, re.IGNORECASE)
        if m:
            fact = m.group(1).strip()
            cat = "preference" if any(w in fact.lower() for w in ("prefer", "favorite", "like ")) else "fact"
            return self._call("remember_fact", content=fact, category=cat)

        # Memory: forget
        m = re.search(r"(?:forget|delete)\s+memory\s+#?(\d+)", low)
        if m:
            return self._call("forget_memory", memory_id=int(m.group(1)))

        # Memory: recall
        m = re.match(r"^(?:recall|what do you remember about|search memory(?: for)?)\s*(.*)", text, re.IGNORECASE)
        if m:
            return self._call("recall_memory", query=m.group(1).strip())
        if any(k in low for k in ("show memories", "list memories", "my memories")):
            return self._call("recall_memory", query="")

        # Reminders
        m = re.match(r"^remind me(?:\s+to)?\s+(.+)", text, re.IGNORECASE)
        if m:
            return self._call("add_reminder", text=m.group(1).strip())
        m = re.search(r"(?:complete|finish|done with)\s+reminder\s+#?(\d+)", low)
        if m:
            return self._call("complete_reminder", reminder_id=int(m.group(1)))
        if any(k in low for k in ("list reminders", "show reminders", "my reminders", "my tasks", "todo")):
            return self._call("list_reminders")

        # Shell command (guarded by risk/confirmation!)
        m = re.match(r"^(?:run|exec)\s+command\s+(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("run_shell_command", command=m.group(1).strip())

        # Web search
        m = re.match(r"^(?:search(?:\s+the)?\s+web(?:\s+for)?|google|look up)\s+(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("web_search", query=m.group(1).strip())

        # Briefing shortcut
        if "briefing" in low or "morning setup" in low:
            return self._call("run_workflow", name="system_briefing")

        # GPU / Hardware / System status
        if any(
            k in low
            for k in ("gpu", "nvidia", "cuda", "vram", "system status", "hardware", "cpu", "ram", "telemetry", "battery")
        ):
            return self._call("get_system_status")

        # Time & Date
        if any(k in low for k in ("what time", "current time", "what date", "today's date", "date is it")):
            return self._call("get_current_time")

        # Open application
        m = re.match(r"^(?:open|launch|start)\s+(?:app\s+)?([a-zA-Z0-9._\- ]+)$", text, re.IGNORECASE)
        if m and "workflow" not in low:
            return self._call("open_application", app_name=m.group(1).strip())

        # File tools
        m = re.match(r"^(?:search|find)\s+files?\s+(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("search_files", pattern=m.group(1).strip())
        m = re.match(r"^(?:list|show|ls)\s+(?:files?|dir|directory|folder)(?:\s+(?:in\s+)?(.+))?$", text, re.IGNORECASE)
        if m:
            return self._call("list_files", path=(m.group(1) or ".").strip())
        m = re.match(r"^(?:read|view|show)\s+file\s+(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("read_file", path=m.group(1).strip())
        m = re.match(r"^(?:create|make)\s+(?:dir|directory|folder)\s+(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("create_directory", path=m.group(1).strip())
        m = re.match(r"^organize\s+(?:dir|directory|folder)?\s*(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("organize_directory", path=m.group(1).strip(), dry_run=True)

        # Code tools
        m = re.match(r"^(?:analyze|inspect|check)\s+(?:python\s+)?(?:file\s+)?(\S+\.py)$", text, re.IGNORECASE)
        if m:
            return self._call("analyze_python_file", path=m.group(1).strip())
        m = re.match(r"^search\s+code\s+(?:for\s+)?(.+)$", text, re.IGNORECASE)
        if m:
            return self._call("search_code", query=m.group(1).strip())

        # Default helpful response
        return LLMResponse(
            content=(
                f"I heard: \"{text}\". Right now PLASMA is using the built-in local intent router "
                "(no Ollama server or external API key detected). "
                "Type `help` to see all instant commands, or launch Ollama on your NVIDIA laptop "
                "for full free-form AI reasoning and programming help!"
            ),
            provider=self.name,
            model=self.model,
        )
