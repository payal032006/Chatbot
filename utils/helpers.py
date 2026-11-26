"""Shared utility helpers for validation, formatting, and safe error messages."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path


def is_empty_message(text: str | None) -> bool:
    """Return True if the message is None or contains only whitespace."""
    return not text or not text.strip()


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal or invalid OS characters."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "document.pdf"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 timestamp string into a concise local time label."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_dt = dt.astimezone()
        now_local = datetime.now().astimezone()
        if local_dt.date() == now_local.date():
            return local_dt.strftime("%I:%M %p").lstrip("0")
        return local_dt.strftime("%b %d, %I:%M %p").replace(" 0", " ")
    except ValueError:
        return iso_str[:16]


def truncate_text(text: str, max_length: int = 40) -> str:
    """Truncate text cleanly with an ellipsis when longer than max_length."""
    compact = " ".join(text.split())
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 1].rstrip() + "…"


def generate_chat_title(first_message: str) -> str:
    """Build a readable conversation title from the user's first prompt."""
    cleaned = " ".join(first_message.strip().split())
    if not cleaned:
        return "New Chat"
    return truncate_text(cleaned, max_length=42)


def split_thinking_and_answer(text: str) -> tuple[str, str]:
    """Separate optional `<think>...</think>` reasoning blocks from the final answer."""
    if not text:
        return "", ""
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if not match:
        # Handle unclosed <think> if stream was truncated
        if "<think>" in text and "</think>" not in text:
            before, _, thinking = text.partition("<think>")
            return thinking.strip(), before.strip()
        return "", text.strip()

    thinking = match.group(1).strip()
    answer = (text[: match.start()] + text[match.end() :]).strip()
    return thinking, answer


def safe_error_message(exc: Exception) -> str:
    """Return a clean user-facing error message without exposing secrets or stack traces."""
    raw = str(exc) if exc else "Unknown error"
    # Redact anything resembling an API key token
    redacted = re.sub(r"(nvapi-|tvly-|Bearer\s+)[A-Za-z0-9_\-]+", r"\1***", raw)
    lower = redacted.lower()

    if "401" in lower or "unauthorized" in lower or "invalid api key" in lower or "authentication" in lower:
        return "Authentication failed. Please check that your API key in `.env` is valid and active."
    if "403" in lower or "forbidden" in lower:
        return "Access denied for this endpoint or model. Verify your NVIDIA API account permissions."
    if "404" in lower or "not found" in lower:
        return "The selected model or endpoint was not found on the NVIDIA API Catalog. Try choosing another model."
    if "429" in lower or "rate limit" in lower or "too many requests" in lower:
        return "Rate limit reached. Please wait a few seconds and try again."
    if "timeout" in lower or "timed out" in lower:
        return "The request timed out while waiting for the API. Please try again."
    if "connection" in lower or "dns" in lower or "network" in lower:
        return "Network connection error while reaching the API. Please check your internet connection."

    return f"An error occurred: {truncate_text(redacted, 220)}"
