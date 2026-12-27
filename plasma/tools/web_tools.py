"""Web search tool using DuckDuckGo Instant Answer API with graceful offline fallback."""

from __future__ import annotations

import httpx

from plasma.core.safety import RiskLevel
from plasma.tools.registry import ToolRegistry


def register_web_tools(registry: ToolRegistry) -> None:
    @registry.register(
        name="web_search",
        description="Search the web for quick answers and topic summaries via DuckDuckGo.",
        category="web",
        risk=RiskLevel.SAFE,
    )
    def web_search(query: str) -> str:
        q = query.strip()
        if not q:
            return "Please provide a search query."
        try:
            resp = httpx.get(
                "https://api.duckduckgo.com/",
                params={"q": q, "format": "json", "no_html": "1", "skip_disambig": "1"},
                timeout=8.0,
                headers={"User-Agent": "PLASMA-Assistant/0.1"},
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return (
                f"Web search unavailable right now ({exc}). "
                "When connected to the internet on your laptop, PLASMA will fetch live results."
            )

        lines: list[str] = [f"Search results for `{q}`:"]
        if data.get("AbstractText"):
            lines.append(data["AbstractText"])
            if data.get("AbstractURL"):
                lines.append(f"Source: {data['AbstractURL']}")

        related = data.get("RelatedTopics") or []
        count = 0
        for item in related:
            if isinstance(item, dict) and item.get("Text"):
                url = item.get("FirstURL", "")
                lines.append(f"  - {item['Text']}" + (f" ({url})" if url else ""))
                count += 1
                if count >= 5:
                    break

        if len(lines) == 1:
            return f"No instant summary found for `{q}`. Try a more specific topic or check live search on your laptop."
        return "\n".join(lines)
