"""Safety guardrails, risk classification, and sandbox path validation."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path


class RiskLevel(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


# High-risk shell patterns that PLASMA refuses to execute automatically.
BLOCKED_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(?:/(?:\s|$|\*)|~(?:\s|$|/)|\*)", re.IGNORECASE),
    re.compile(r"\brm\s+-[a-z]*f[a-z]*r[a-z]*\s+(?:/(?:\s|$|\*)|~(?:\s|$|/)|\*)", re.IGNORECASE),
    re.compile(r"\bmkfs(\.[a-z0-9]+)?\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=.*of=/dev/", re.IGNORECASE),
    re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]+.*\\windows", re.IGNORECASE),
    re.compile(r"\bshutdown\b|\breboot\b|\bpoweroff\b", re.IGNORECASE),
)

# Commands that modify system state and deserve explicit confirmation.
CONFIRM_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\b|\bdel\b|\brmdir\b|\bremove-item\b", re.IGNORECASE),
    re.compile(r"\bpip\s+install\b|\bnpm\s+install\b|\bapt\b|\bwinget\b", re.IGNORECASE),
    re.compile(r"\bgit\s+(push|reset|clean|rebase)\b", re.IGNORECASE),
    re.compile(r"\bkill\b|\bpkill\b|\btaskkill\b", re.IGNORECASE),
)


def classify_command_risk(command: str) -> tuple[RiskLevel, str]:
    """Assess whether a shell command is safe, requires confirmation, or is blocked."""
    text = command.strip()
    if not text:
        return RiskLevel.BLOCKED, "Empty command."
    for pattern in BLOCKED_COMMAND_PATTERNS:
        if pattern.search(text):
            return RiskLevel.BLOCKED, f"Blocked dangerous command matching `{pattern.pattern}`."
    for pattern in CONFIRM_COMMAND_PATTERNS:
        if pattern.search(text):
            return RiskLevel.CONFIRM, f"Command modifies system or files (`{pattern.pattern}`)."
    return RiskLevel.SAFE, "Read-only or low-risk command."


def resolve_safe_path(user_path: str, safe_root: Path) -> Path:
    """Resolve a path and ensure it stays inside `safe_root` to prevent traversal."""
    root = safe_root.resolve()
    candidate = Path(user_path).expanduser()
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    else:
        candidate = candidate.resolve()

    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermissionError(
            f"Access denied: '{candidate}' is outside PLASMA safe root '{root}'. "
            "Set PLASMA_SAFE_ROOT in .env to expand access."
        ) from exc
    return candidate
