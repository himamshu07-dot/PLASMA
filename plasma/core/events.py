"""Lightweight event bus for streaming PLASMA state to CLI and Web HUD."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class AssistantState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    EXECUTING = "executing"
    SPEAKING = "speaking"
    AWAITING_CONFIRM = "awaiting_confirm"
    ERROR = "error"


@dataclass
class PlasmaEvent:
    """Structured event published during agent execution."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EventListener = Callable[[PlasmaEvent], Awaitable[None] | None]


class EventBus:
    """Async-safe pub/sub bus connecting the agent core to UIs."""

    def __init__(self) -> None:
        self._listeners: list[EventListener] = []
        self.state: AssistantState = AssistantState.IDLE

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    async def emit(self, event_type: str, **data: Any) -> None:
        event = PlasmaEvent(type=event_type, data=data)
        if event_type == "state":
            try:
                self.state = AssistantState(data.get("state", "idle"))
            except ValueError:
                self.state = AssistantState.IDLE

        for listener in list(self._listeners):
            result = listener(event)
            if asyncio.iscoroutine(result):
                await result

    async def set_state(self, state: AssistantState, detail: str = "") -> None:
        await self.emit("state", state=state.value, detail=detail)
