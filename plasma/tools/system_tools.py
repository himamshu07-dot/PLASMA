"""System, hardware/GPU, app launcher, and guarded shell tools."""

from __future__ import annotations

import datetime
import os
import platform
import shutil
import subprocess
from pathlib import Path

from plasma.core.hardware import format_hardware_summary, get_hardware_profile
from plasma.core.safety import RiskLevel, classify_command_risk
from plasma.tools.registry import ToolRegistry

# Cross-platform friendly app aliases -> candidate executable names / URIs
APP_ALIASES: dict[str, dict[str, list[str]]] = {
    "vscode": {"Windows": ["code.cmd", "code"], "Darwin": ["code"], "Linux": ["code"]},
    "code": {"Windows": ["code.cmd", "code"], "Darwin": ["code"], "Linux": ["code"]},
    "terminal": {
        "Windows": ["wt", "powershell", "cmd"],
        "Darwin": ["Terminal"],
        "Linux": ["gnome-terminal", "konsole", "xfce4-terminal", "xterm"],
    },
    "chrome": {
        "Windows": ["chrome"],
        "Darwin": ["Google Chrome"],
        "Linux": ["google-chrome", "chromium", "chromium-browser"],
    },
    "firefox": {"Windows": ["firefox"], "Darwin": ["Firefox"], "Linux": ["firefox"]},
    "notepad": {"Windows": ["notepad"], "Darwin": ["TextEdit"], "Linux": ["gedit", "kate", "nano"]},
    "calculator": {"Windows": ["calc"], "Darwin": ["Calculator"], "Linux": ["gnome-calculator", "kcalc"]},
    "explorer": {"Windows": ["explorer"], "Darwin": ["Finder"], "Linux": ["nautilus", "dolphin", "xdg-open"]},
    "files": {"Windows": ["explorer"], "Darwin": ["Finder"], "Linux": ["nautilus", "dolphin", "xdg-open"]},
}


def register_system_tools(registry: ToolRegistry, safe_root: Path) -> None:
    @registry.register(
        name="get_system_status",
        description="Inspect CPU, RAM, disk, battery, NVIDIA GPU/VRAM, and recommended AI models.",
        category="system",
        risk=RiskLevel.SAFE,
    )
    def get_system_status() -> tuple[str, dict]:
        profile = get_hardware_profile()
        return format_hardware_summary(profile), profile.to_dict()

    @registry.register(
        name="get_current_time",
        description="Return the current local date, time, and weekday.",
        category="system",
        risk=RiskLevel.SAFE,
    )
    def get_current_time() -> str:
        now = datetime.datetime.now().astimezone()
        return now.strftime("%A, %B %d, %Y — %I:%M:%S %p %Z")

    @registry.register(
        name="open_application",
        description="Launch a desktop application by name (e.g. vscode, chrome, terminal, calculator).",
        category="system",
        risk=RiskLevel.SAFE,
    )
    def open_application(app_name: str) -> str:
        key = app_name.strip().lower()
        system = platform.system()
        candidates = APP_ALIASES.get(key, {}).get(system, [app_name.strip()])

        if system == "Darwin":
            for cand in candidates:
                res = subprocess.run(["open", "-a", cand], capture_output=True, text=True, check=False)
                if res.returncode == 0:
                    return f"Opened application `{cand}`."
            return f"Could not find macOS application `{app_name}`."

        for cand in candidates:
            exe = shutil.which(cand)
            if exe:
                subprocess.Popen(
                    [exe],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return f"Launched `{cand}` ({exe})."
        if system == "Windows":
            try:
                os.startfile(candidates[0])  # type: ignore[attr-defined]
                return f"Launched `{candidates[0]}` via Windows shell."
            except OSError:
                pass
        return (
            f"Application `{app_name}` was not found in PATH on this {system} machine. "
            "On your laptop, make sure it is installed or add its path to PATH."
        )

    @registry.register(
        name="run_shell_command",
        description="Run a shell command inside the PLASMA safe workspace (risk-checked).",
        category="system",
        risk=RiskLevel.CONFIRM,
    )
    def run_shell_command(command: str) -> str:
        risk, reason = classify_command_risk(command)
        if risk == RiskLevel.BLOCKED:
            raise PermissionError(f"Refused to run command: {reason}")
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(safe_root),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        out = (proc.stdout or "") + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
        out = out.strip() or "(no output)"
        if len(out) > 4000:
            out = out[:4000] + "\n... [truncated]"
        return f"Exit code: {proc.returncode}\n{out}"
