"""Programming helper tools: Python AST analyzer, code search, and project scaffolding."""

from __future__ import annotations

import ast
from pathlib import Path

from plasma.core.safety import RiskLevel, resolve_safe_path
from plasma.tools.registry import ToolRegistry


def register_code_tools(registry: ToolRegistry, safe_root: Path) -> None:
    @registry.register(
        name="analyze_python_file",
        description="Parse a Python file with AST to check syntax and list classes, functions, and imports.",
        category="code",
        risk=RiskLevel.SAFE,
    )
    def analyze_python_file(path: str) -> str:
        target = resolve_safe_path(path, safe_root)
        if not target.is_file():
            return f"File `{path}` not found."
        source = target.read_text(encoding="utf-8", errors="replace")
        line_count = len(source.splitlines())
        try:
            tree = ast.parse(source, filename=str(target))
        except SyntaxError as exc:
            return f"Syntax error in `{path}` at line {exc.lineno}: {exc.msg}"

        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        functions = [
            n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        unique_imports = sorted(set(imports))

        return "\n".join(
            [
                f"Analysis of `{path}` (Syntax OK):",
                f"  Lines: {line_count}",
                f"  Classes ({len(classes)}): {', '.join(classes) if classes else 'none'}",
                f"  Top-level functions ({len(functions)}): {', '.join(functions) if functions else 'none'}",
                f"  Imports ({len(unique_imports)}): {', '.join(unique_imports[:15]) if unique_imports else 'none'}",
            ]
        )

    @registry.register(
        name="search_code",
        description="Search for text across code files inside the PLASMA safe root.",
        category="code",
        risk=RiskLevel.SAFE,
    )
    def search_code(query: str, path: str = ".") -> str:
        root = resolve_safe_path(path, safe_root)
        needle = query.lower()
        hits: list[str] = []
        exts = {".py", ".js", ".ts", ".json", ".md", ".yaml", ".yml", ".toml", ".html", ".css"}
        for file_path in root.rglob("*"):
            if (
                not file_path.is_file()
                or file_path.suffix.lower() not in exts
                or any(part in {".git", "__pycache__", ".venv", "node_modules"} for part in file_path.parts)
            ):
                continue
            try:
                for lineno, line in enumerate(
                    file_path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
                ):
                    if needle in line.lower():
                        rel = file_path.relative_to(safe_root)
                        hits.append(f"  {rel}:{lineno}: {line.strip()[:120]}")
                        if len(hits) >= 40:
                            return f"Matches for `{query}` (showing first 40):\n" + "\n".join(hits)
            except OSError:
                continue
        if not hits:
            return f"No code matches found for `{query}` under `{path}`."
        return f"Found {len(hits)} match(es) for `{query}`:\n" + "\n".join(hits)

    @registry.register(
        name="create_python_scaffold",
        description="Generate a clean starter Python module with type hints and docstring.",
        category="code",
        risk=RiskLevel.CONFIRM,
    )
    def create_python_scaffold(name: str, purpose: str = "Utility module") -> str:
        safe_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.lower()).strip("_")
        if not safe_name:
            return "Please provide a valid module name."
        file_rel = f"{safe_name}.py"
        target = resolve_safe_path(file_rel, safe_root)
        if target.exists():
            return f"File `{file_rel}` already exists; refusing to overwrite."
        template = f'''"""{purpose}."""

from __future__ import annotations


def main() -> None:
    """Entry point for {safe_name}."""
    print("{safe_name} is ready.")


if __name__ == "__main__":
    main()
'''
        target.write_text(template, encoding="utf-8")
        return f"Created Python scaffold `{file_rel}`."
