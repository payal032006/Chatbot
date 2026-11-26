"""Tavily web search integration for up-to-date information retrieval."""

from __future__ import annotations

import re
from typing import Any

from tavily import TavilyClient

from config import Settings
from utils.helpers import safe_error_message, truncate_text


class WebSearchError(Exception):
    """User-safe exception raised when Tavily web search fails."""


_AUTO_SEARCH_PATTERNS = re.compile(
    r"\b("
    r"latest|recent|recently|today|yesterday|this week|this month|this year|"
    r"current|currently|now|live|news|update|updates|breaking|"
    r"price|stock|weather|forecast|score|standings|winner|won|"
    r"release|released|version|2025|2026|2027|who is the current"
    r")\b",
    re.IGNORECASE,
)


class WebSearchService:
    """Searches the web via Tavily API and formats grounded source snippets."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: TavilyClient | None = None

    @property
    def is_configured(self) -> bool:
        return self.settings.has_tavily_key

    def _get_client(self) -> TavilyClient:
        if not self.is_configured:
            raise WebSearchError(
                "TAVILY_API_KEY is not configured. Add your Tavily key in `.env` to enable web search."
            )
        if self._client is None:
            self._client = TavilyClient(api_key=self.settings.tavily_api_key)
        return self._client

    @staticmethod
    def should_auto_search(query: str) -> bool:
        """Heuristic to decide whether an 'Auto' search query needs fresh web results."""
        return bool(_AUTO_SEARCH_PATTERNS.search(query or ""))

    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Execute a Tavily search and return normalized source dictionaries."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        client = self._get_client()
        try:
            response = client.search(
                query=cleaned_query,
                search_depth="advanced",
                include_answer=False,
                max_results=max_results,
            )
        except Exception as exc:
            raise WebSearchError(safe_error_message(exc)) from exc

        normalized: list[dict[str, Any]] = []
        for item in response.get("results", []):
            url = (item.get("url") or "").strip()
            content = (item.get("content") or "").strip()
            title = (item.get("title") or url or "Web Source").strip()
            if not url or not content:
                continue
            normalized.append(
                {
                    "title": title,
                    "url": url,
                    "content": truncate_text(content, 700),
                    "score": item.get("score"),
                }
            )
        return normalized

    @staticmethod
    def format_search_context(results: list[dict[str, Any]]) -> str:
        """Format Tavily results into numbered context blocks for LLM grounding."""
        if not results:
            return ""
        blocks: list[str] = []
        for idx, res in enumerate(results, start=1):
            blocks.append(
                f"[{idx}] Title: {res['title']}\n"
                f"URL: {res['url']}\n"
                f"Excerpt: {res['content']}"
            )
        return "\n\n".join(blocks)
