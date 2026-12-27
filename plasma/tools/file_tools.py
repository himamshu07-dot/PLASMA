"""Sandboxed file management tools for browsing, reading, writing, searching, and organizing files."""

from __future__ import annotations

import shutil
from pathlib import Path

from plasma.core.safety import RiskLevel, resolve_safe_path
from plasma.tools.registry import ToolRegistry

_CATEGORY_MAP: dict[str, set[str]] = {
    "Documents": {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt", ".csv", ".xlsx", ".pptx"},
    "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"},
    "Videos": {".mp4", ".mkv", ".mov", ".avi", ".webm"},
    "Audio": {".mp3", ".wav", ".flac", ".ogg", ".m4a"},
    "Code": {".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".json", ".yaml", ".yml", ".rs", ".go", ".cpp", ".java"},
    "Archives": {".zip", ".tar", ".gz", ".7z", ".rar"},
}


def _category_for_suffix(suffix: str) -> str:
    ext = suffix.lower()
    for folder, exts in _CATEGORY_MAP.items():
        if ext in exts:
            return folder
    return "Other"


def register_file_tools(registry: ToolRegistry, safe_root: Path) -> None:
    @registry.register(
        name="list_files",
        description="List files and folders inside a directory relative to the PLASMA safe root.",
        category="files",
        risk=RiskLevel.SAFE,
    )
    def list_files(path: str = ".") -> str:
        target = resolve_safe_path(path, safe_root)
        if not target.exists():
            return f"Directory `{path}` does not exist."
        if not target.is_dir():
            return f"`{path}` is a file ({target.stat().st_size} bytes)."
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        if not entries:
            return f"Directory `{path}` is empty."
        lines = [f"Contents of `{target}` ({len(entries)} items):"]
        for item in entries[:80]:
            if item.is_dir():
                lines.append(f"  [DIR]  {item.name}/")
            else:
                size_kb = item.stat().st_size / 1024
                lines.append(f"  [FILE] {item.name} ({size_kb:.1f} KB)")
        if len(entries) > 80:
            lines.append(f"  ... and {len(entries) - 80} more items.")
        return "\n".join(lines)

    @registry.register(
        name="search_files",
        description="Search for files matching a glob pattern (e.g. '*.py') under a directory.",
        category="files",
        risk=RiskLevel.SAFE,
    )
    def search_files(pattern: str, path: str = ".") -> str:
        root = resolve_safe_path(path, safe_root)
        matches = [
            p for p in root.rglob(pattern)
            if ".git" not in p.parts and "__pycache__" not in p.parts and ".venv" not in p.parts
        ]
        if not matches:
            return f"No files matching `{pattern}` found under `{path}`."
        rel_lines = [f"  - {p.relative_to(safe_root)}" for p in sorted(matches)[:50]]
        header = f"Found {len(matches)} file(s) matching `{pattern}`:"
        return "\n".join([header, *rel_lines])

    @registry.register(
        name="read_file",
        description="Read text content from a file inside the safe root.",
        category="files",
        risk=RiskLevel.SAFE,
    )
    def read_file(path: str, max_chars: int = 4000) -> str:
        target = resolve_safe_path(path, safe_root)
        if not target.exists() or not target.is_file():
            return f"File `{path}` not found."
        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n... [truncated at {max_chars} chars]"
        return content

    @registry.register(
        name="write_file",
        description="Create or overwrite a text file inside the safe root.",
        category="files",
        risk=RiskLevel.CONFIRM,
    )
    def write_file(path: str, content: str) -> str:
        target = resolve_safe_path(path, safe_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to `{target.relative_to(safe_root)}`."

    @registry.register(
        name="create_directory",
        description="Create a new directory inside the safe root.",
        category="files",
        risk=RiskLevel.SAFE,
    )
    def create_directory(path: str) -> str:
        target = resolve_safe_path(path, safe_root)
        target.mkdir(parents=True, exist_ok=True)
        return f"Directory ready: `{target.relative_to(safe_root)}`."

    @registry.register(
        name="organize_directory",
        description="Preview or organize loose files in a directory into subfolders by file type.",
        category="files",
        risk=RiskLevel.CONFIRM,
    )
    def organize_directory(path: str, dry_run: bool = True) -> str:
        target = resolve_safe_path(path, safe_root)
        if not target.is_dir():
            return f"`{path}` is not a directory."
        moves: list[tuple[Path, Path]] = []
        for item in target.iterdir():
            if item.is_file() and not item.name.startswith("."):
                cat = _category_for_suffix(item.suffix)
                moves.append((item, target / cat / item.name))

        if not moves:
            return f"Nothing to organize in `{path}`."

        lines = [f"{'DRY RUN — Planned' if dry_run else 'Completed'} moves ({len(moves)} files):"]
        for src, dst in moves[:50]:
            lines.append(f"  {src.name} -> {dst.parent.name}/{dst.name}")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
        return "\n".join(lines)
