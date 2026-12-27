"""Ollama local LLM provider with native tool calling (ideal for NVIDIA laptops)."""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from plasma.llm.base import LLMResponse, ToolCall


class OllamaProvider:
    """Connects to a local Ollama server (`http://localhost:11434`)."""

    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "auto") -> None:
        self.base_url = base_url.rstrip("/")
        self.requested_model = model
        self.model = model
        self._resolved = False

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=1.5)
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if not models:
                return False
            if self.requested_model != "auto" and self.requested_model in models:
                self.model = self.requested_model
            elif self.requested_model != "auto" and any(
                m.startswith(self.requested_model) for m in models
            ):
                self.model = next(m for m in models if m.startswith(self.requested_model))
            else:
                self.model = models[0]
            self._resolved = True
            return True
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            resp.raise_for_status()
            return [m.get("name", "") for m in resp.json().get("models", [])]
        except Exception:
            return []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if not self._resolved:
            self.is_available()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=90.0)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}

        parsed_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )

        return LLMResponse(
            content=msg.get("content", "") or "",
            tool_calls=parsed_calls,
            provider=self.name,
            model=self.model,
        )
