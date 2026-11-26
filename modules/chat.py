"""NVIDIA NIM chat completion service with streaming, model filtering, and error handling."""

from __future__ import annotations

from typing import Any, Iterator

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from config import CURATED_MODELS, ModelSpec, Settings
from utils.helpers import safe_error_message


class ChatServiceError(Exception):
    """User-safe exception raised when an NVIDIA NIM API request fails."""


class NvidiaChatService:
    """Client wrapper for NVIDIA NIM OpenAI-compatible chat completions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if not self.settings.has_nvidia_key:
            raise ChatServiceError(
                "NVIDIA_API_KEY is not configured. Add your key in `.env` and restart the app."
            )
        if self._client is None:
            self._client = OpenAI(
                base_url=self.settings.nvidia_base_url,
                api_key=self.settings.nvidia_api_key,
                timeout=60.0,
                max_retries=2,
            )
        return self._client

    def check_connection(self) -> tuple[bool, str, list[str]]:
        """Verify NVIDIA NIM connectivity and return available endpoint model IDs."""
        if not self.settings.has_nvidia_key:
            return False, "Missing NVIDIA_API_KEY", []

        try:
            client = self._get_client()
            response = client.models.list()
            model_ids = sorted({m.id for m in getattr(response, "data", []) if getattr(m, "id", None)})
            if model_ids:
                return True, f"Connected ({len(model_ids)} catalog models)", model_ids
            return True, "Connected to NVIDIA NIM", []
        except AuthenticationError:
            return False, "Invalid NVIDIA API key", []
        except RateLimitError:
            return True, "Connected (rate limited)", []
        except (APITimeoutError, APIConnectionError):
            return False, "Endpoint unreachable", []
        except Exception as exc:
            return False, safe_error_message(exc), []

    def get_available_models(self, live_model_ids: list[str] | None = None) -> list[ModelSpec]:
        """Return supported models filtered against live endpoint catalog when available."""
        live_set = set(live_model_ids or [])
        specs: list[ModelSpec] = []

        if live_set:
            # Keep curated models verified on the endpoint first
            for model_id, spec in CURATED_MODELS.items():
                if model_id in live_set:
                    specs.append(spec)

            # Ensure configured default model is included if supported
            default_id = self.settings.nvidia_model
            if default_id in live_set and all(s.model_id != default_id for s in specs):
                specs.insert(0, self.settings.get_model_spec(default_id))

            # Add additional chat models exposed by the endpoint while filtering out utility/safety/embed models
            chat_prefixes = (
                "nvidia/",
                "meta/",
                "mistralai/",
                "qwen/",
                "deepseek-ai/",
                "google/",
                "minimaxai/",
                "moonshotai/",
                "z-ai/",
                "stepfun-ai/",
                "poolside/",
            )
            skip_terms = (
                "embed",
                "rerank",
                "guard",
                "safety",
                "pii",
                "detector",
                "nvclip",
                "translate",
                "calibration",
                "cosmos",
                "parse",
                "ocr",
                "vision-instruct",
                "neva",
                "vila",
                "-vl-",
            )
            for model_id in sorted(live_set):
                if any(s.model_id == model_id for s in specs):
                    continue
                lower = model_id.lower()
                if lower.startswith(chat_prefixes) and not any(t in lower for t in skip_terms):
                    specs.append(self.settings.get_model_spec(model_id))
                    if len(specs) >= 20:
                        break

        if not specs:
            # Offline or models.list unavailable: fall back to curated NVIDIA catalog + configured default
            specs = list(CURATED_MODELS.values())
            default_id = self.settings.nvidia_model
            if default_id and all(s.model_id != default_id for s in specs):
                specs.insert(0, self.settings.get_model_spec(default_id))

        return specs

    def build_messages(
        self,
        history: list[dict[str, Any]],
        user_query: str,
        response_style: str = "Concise",
        model_id: str | None = None,
        web_context: str = "",
        pdf_context: str = "",
        max_history_messages: int = 12,
    ) -> list[dict[str, str]]:
        """Assemble system instructions, optional RAG/web context, conversation history, and prompt."""
        active_model = model_id or self.settings.nvidia_model
        spec = self.settings.get_model_spec(active_model)

        style_instruction = (
            "Provide short, accurate, clear, and easy-to-understand answers by default. "
            "Use bullet points only when they improve clarity."
            if response_style == "Concise"
            else "Provide a thorough, well-structured, detailed explanation with clear reasoning and practical examples."
        )

        system_parts: list[str] = []
        if spec.supports_reasoning_toggle and response_style == "Concise":
            system_parts.append("detailed thinking off")

        system_parts.append(
            "You are a helpful, accurate AI assistant powered by NVIDIA NIM. "
            f"{style_instruction} "
            "Maintain context across follow-up questions. "
            "Never fabricate facts, citations, page numbers, or URLs. "
            "If you are unsure or the provided context does not contain the answer, say so clearly."
        )

        if pdf_context:
            system_parts.append(
                "Uploaded PDF Context:\n"
                "Answer questions grounded in the excerpts below when relevant, and cite page numbers "
                "(e.g., `[Page 3]`) matching the excerpts.\n\n"
                f"{pdf_context}"
            )

        if web_context:
            system_parts.append(
                "Live Web Search Results:\n"
                "Use these verified search results for current or factual information. "
                "Cite sources inline using markdown links or reference numbers like `[1]` matching ONLY "
                "the URLs provided below. Do not invent URLs or sources.\n\n"
                f"{web_context}"
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]

        recent_history = history[-max_history_messages:] if max_history_messages > 0 else []
        for msg in recent_history:
            role = msg.get("role", "")
            content = (msg.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_query.strip()})
        return messages

    def stream_response(
        self,
        messages: list[dict[str, str]],
        model_id: str,
        temperature: float,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> Iterator[str]:
        """Stream assistant response tokens from NVIDIA NIM API."""
        client = self._get_client()
        spec = self.settings.get_model_spec(model_id)

        clamped_temp = max(spec.min_temperature, min(spec.max_temperature, float(temperature)))
        resolved_max_tokens = min(spec.max_tokens, int(max_tokens or spec.max_tokens))

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": round(clamped_temp, 2),
            "max_tokens": resolved_max_tokens,
            "stream": True,
        }
        if spec.supports_top_p:
            payload["top_p"] = float(top_p if top_p is not None else spec.default_top_p)

        try:
            stream = client.chat.completions.create(**payload)
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta else None
                if content:
                    yield content
        except AuthenticationError as exc:
            raise ChatServiceError(safe_error_message(exc)) from exc
        except RateLimitError as exc:
            raise ChatServiceError(safe_error_message(exc)) from exc
        except APITimeoutError as exc:
            raise ChatServiceError(safe_error_message(exc)) from exc
        except APIConnectionError as exc:
            raise ChatServiceError(safe_error_message(exc)) from exc
        except APIStatusError as exc:
            raise ChatServiceError(safe_error_message(exc)) from exc
        except Exception as exc:
            raise ChatServiceError(safe_error_message(exc)) from exc
