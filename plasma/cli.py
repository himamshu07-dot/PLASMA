"""Rich command-line interface for PLASMA (`plasma chat`, `hud`, `voice`, `gpu`, `doctor`, `memory`)."""

from __future__ import annotations

import argparse
import sys

from plasma import __version__
from plasma.config import PlasmaConfig
from plasma.core.agent import PlasmaAgent
from plasma.core.hardware import format_hardware_summary, get_hardware_profile

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    _HAS_RICH = True
except ImportError:  # pragma: no cover
    _HAS_RICH = False


def _print(text: str, title: str | None = None) -> None:
    if _HAS_RICH:
        console = Console()
        if title:
            console.print(Panel(text, title=f"[bold cyan]{title}[/]", border_style="cyan"))
        else:
            console.print(text)
    else:
        if title:
            print(f"\n=== {title} ===")
        print(text)


def cmd_gpu() -> int:
    profile = get_hardware_profile()
    _print(format_hardware_summary(profile), title="PLASMA Hardware & NVIDIA GPU Scanner")
    return 0


def cmd_doctor() -> int:
    config = PlasmaConfig()
    agent = PlasmaAgent(config)
    profile = get_hardware_profile()

    checks = [
        ("Python Version", f"{sys.version.split()[0]}", True),
        ("NVIDIA GPU", profile.gpus[0].name if profile.gpus else "Not detected (CPU fallback)", bool(profile.gpus)),
        ("LLM Backend", f"{agent.provider.name} ({agent.provider.model})", True),
        ("Memory Store (SQLite)", str(config.db_path), True),
        ("Registered Tools", str(len(agent.registry.list_tools())), True),
        ("Workflows Loaded", str(len(agent.workflows.load_all())), True),
    ]

    for pkg in ("faster_whisper", "sounddevice", "pyttsx3", "edge_tts", "torch"):
        try:
            __import__(pkg)
            checks.append((f"Optional: {pkg}", "installed", True))
        except ImportError:
            checks.append((f"Optional: {pkg}", "not installed (optional)", False))

    if _HAS_RICH:
        table = Table(title="PLASMA System Doctor", border_style="cyan")
        table.add_column("Check", style="bold")
        table.add_column("Status")
        for label, value, ok in checks:
            color = "green" if ok else "yellow"
            table.add_row(label, f"[{color}]{value}[/]")
        Console().print(table)
    else:
        for label, value, _ in checks:
            print(f"{label:26s} {value}")
    return 0


def cmd_chat(once: str | None = None) -> int:
    agent = PlasmaAgent(PlasmaConfig())
    if once:
        turn = agent.handle_message(once, session_id="cli")
        _print(turn.reply, title=f"PLASMA • {turn.provider} ({turn.model})")
        return 0

    _print(
        f"PLASMA v{__version__} online — Backend: {agent.provider.name} ({agent.provider.model})\n"
        "Type `help` for commands, `gpu` for hardware scan, or `exit` to quit.",
        title="PLASMA Interactive Console",
    )
    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStanding by.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Standing by.")
            break
        turn = agent.handle_message(user_input, session_id="cli")
        _print(turn.reply, title=f"PLASMA • {turn.provider}")
        for p in turn.pending_confirmations:
            ans = input(f"Confirm `{p['tool']}` {p['args']}? [y/N]: ").strip().lower()
            import asyncio

            res = asyncio.run(agent.resolve_confirmation(p["token"], approve=(ans == "y")))
            _print(res["output"], title="Action Result")
    return 0


def cmd_hud(host: str | None = None, port: int | None = None) -> int:
    import uvicorn

    config = PlasmaConfig()
    bind_host = host or config.host
    bind_port = port or config.port
    _print(
        f"Starting PLASMA Web HUD at http://{bind_host}:{bind_port}\n"
        "Press Ctrl+C to stop.",
        title="PLASMA HUD Server",
    )
    uvicorn.run("plasma.server.app:app", host=bind_host, port=bind_port, reload=False)
    return 0


def cmd_voice(seconds: float = 5.0) -> int:
    from plasma.voice.runner import run_voice_loop

    agent = PlasmaAgent(PlasmaConfig())
    run_voice_loop(agent, record_seconds=seconds)
    return 0


def cmd_memory(action: str, value: str) -> int:
    agent = PlasmaAgent(PlasmaConfig())
    if action == "list":
        items = agent.memory.list_memories()
        if not items:
            _print("No saved memories yet.")
            return 0
        lines = [f"#{m['id']} [{m['category']}] {m['content']}" for m in items]
        _print("\n".join(lines), title="PLASMA Memory Vault")
        return 0
    if action == "add":
        item = agent.memory.remember(value)
        _print(f"Saved memory #{item['id']}: {item['content']}")
        return 0
    if action == "search":
        items = agent.memory.recall(value)
        if not items:
            _print("No matching memories.")
            return 0
        _print("\n".join(f"#{m['id']} [{m['category']}] {m['content']}" for m in items))
        return 0
    if action == "forget":
        ok = agent.memory.forget(int(value))
        _print("Deleted." if ok else "Not found.")
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plasma",
        description="PLASMA — Local-first, NVIDIA GPU-aware personal AI assistant.",
    )
    parser.add_argument("--version", action="version", version=f"PLASMA {__version__}")
    sub = parser.add_subparsers(dest="command")

    chat_p = sub.add_parser("chat", help="Start interactive terminal chat with PLASMA")
    chat_p.add_argument("--once", type=str, default=None, help="Run a single command and exit")

    hud_p = sub.add_parser("hud", help="Launch the futuristic PLASMA Web HUD")
    hud_p.add_argument("--host", type=str, default=None)
    hud_p.add_argument("--port", type=int, default=None)

    voice_p = sub.add_parser("voice", help="Start push-to-talk local voice assistant mode")
    voice_p.add_argument("--seconds", type=float, default=5.0)

    sub.add_parser("gpu", help="Scan NVIDIA GPU / VRAM and recommend optimal local models")
    sub.add_parser("doctor", help="Check Python, GPU, LLM backend, and optional extras")

    mem_p = sub.add_parser("memory", help="Manage PLASMA long-term memories")
    mem_p.add_argument("action", choices=["list", "add", "search", "forget"])
    mem_p.add_argument("value", nargs="?", default="")

    args = parser.parse_args(argv)

    if args.command == "gpu":
        return cmd_gpu()
    if args.command == "doctor":
        return cmd_doctor()
    if args.command == "hud":
        return cmd_hud(host=args.host, port=args.port)
    if args.command == "voice":
        return cmd_voice(seconds=args.seconds)
    if args.command == "memory":
        return cmd_memory(args.action, args.value)
    if args.command == "chat":
        return cmd_chat(once=args.once)
    return cmd_chat()


if __name__ == "__main__":
    raise SystemExit(main())
