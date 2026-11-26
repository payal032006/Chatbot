"""Application configuration and NVIDIA NIM model catalog definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and supported parameter bounds for an NVIDIA NIM chat model."""

    model_id: str
    display_name: str
    description: str
    min_temperature: float = 0.0
    max_temperature: float = 1.0
    default_temperature: float = 0.5
    max_tokens: int = 4096
    supports_top_p: bool = True
    default_top_p: float = 0.9
    supports_reasoning_toggle: bool = False


# Curated NVIDIA API Catalog models with verified parameter constraints.
CURATED_MODELS: dict[str, ModelSpec] = {
    "nvidia/nemotron-3.5-bolt-e4b": ModelSpec(
        model_id="nvidia/nemotron-3.5-bolt-e4b",
        display_name="NVIDIA Nemotron 3.5 Bolt E4B",
        description="Ultra-fast, efficient Nemotron 3.5 model ideal for responsive chat and RAG.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.4,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.95,
        supports_reasoning_toggle=True,
    ),
    "nvidia/nemotron-3.5-lightning-30b-a3b": ModelSpec(
        model_id="nvidia/nemotron-3.5-lightning-30b-a3b",
        display_name="NVIDIA Nemotron 3.5 Lightning 30B",
        description="High-speed MoE Nemotron model balancing quality and low latency.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.4,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.95,
        supports_reasoning_toggle=True,
    ),
    "nvidia/nemotron-3-ultra-550b-a55b": ModelSpec(
        model_id="nvidia/nemotron-3-ultra-550b-a55b",
        display_name="NVIDIA Nemotron 3 Ultra 550B",
        description="Flagship frontier-scale Nemotron model for deep analysis and complex reasoning.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.5,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.95,
        supports_reasoning_toggle=True,
    ),
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": ModelSpec(
        model_id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        display_name="NVIDIA Nemotron 3 Nano 30B Reasoning",
        description="Compact reasoning-capable Nemotron model.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.6,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.95,
        supports_reasoning_toggle=True,
    ),
    "mistralai/mistral-large-4-1t-a52b": ModelSpec(
        model_id="mistralai/mistral-large-4-1t-a52b",
        display_name="Mistral Large 4",
        description="Large multilingual and structured reasoning model.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.4,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.9,
        supports_reasoning_toggle=False,
    ),
    "google/gemma-3-12b-it": ModelSpec(
        model_id="google/gemma-3-12b-it",
        display_name="Google Gemma 3 12B IT",
        description="Lightweight, fluent instruction-tuned model from Google.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.5,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.9,
        supports_reasoning_toggle=False,
    ),
    "google/gemma-3-4b-it": ModelSpec(
        model_id="google/gemma-3-4b-it",
        display_name="Google Gemma 3 4B IT",
        description="Compact, fast instruction-tuned model.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.5,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.9,
        supports_reasoning_toggle=False,
    ),
    "nvidia/llama-3.3-nemotron-super-49b-v1.5": ModelSpec(
        model_id="nvidia/llama-3.3-nemotron-super-49b-v1.5",
        display_name="NVIDIA Nemotron Super 49B v1.5",
        description="High-accuracy Nemotron model for general chat, RAG, and reasoning.",
        min_temperature=0.0,
        max_temperature=1.0,
        default_temperature=0.4,
        max_tokens=4096,
        supports_top_p=True,
        default_top_p=0.95,
        supports_reasoning_toggle=True,
    ),
}

DEFAULT_EMBEDDING_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-embed-1b",
    "nvidia/nemotron-3.5-embed-8b",
    "nvidia/llama-nemotron-embed-1b-v2",
)


class Settings:
    """Centralized runtime configuration loaded from environment variables."""

    def __init__(self) -> None:
        self.base_dir: Path = BASE_DIR
        self.nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "").strip()
        self.nvidia_base_url: str = os.getenv(
            "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
        ).strip().rstrip("/")
        self.nvidia_model: str = os.getenv(
            "NVIDIA_MODEL", "nvidia/nemotron-3.5-bolt-e4b"
        ).strip()
        self.nvidia_embedding_model: str = os.getenv(
            "NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b"
        ).strip()
        self.tavily_api_key: str = os.getenv("TAVILY_API_KEY", "").strip()

        raw_max_mb = os.getenv("MAX_PDF_SIZE_MB", "20").strip()
        try:
            self.max_pdf_size_mb: int = max(1, min(50, int(raw_max_mb)))
        except ValueError:
            self.max_pdf_size_mb = 20

        db_rel = os.getenv("SQLITE_DB_PATH", "database/chatbot.db").strip()
        db_path = Path(db_rel)
        self.sqlite_db_path: Path = db_path if db_path.is_absolute() else BASE_DIR / db_path
        self.upload_dir: Path = BASE_DIR / "uploaded_files"
        self.faiss_dir: Path = BASE_DIR / "faiss_index"

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def has_nvidia_key(self) -> bool:
        return bool(self.nvidia_api_key) and not self.nvidia_api_key.startswith("nvapi-your-")

    @property
    def has_tavily_key(self) -> bool:
        return bool(self.tavily_api_key) and not self.tavily_api_key.startswith("tvly-your-")

    def get_model_spec(self, model_id: str) -> ModelSpec:
        """Return parameter spec for a known model or safe defaults for a custom catalog model."""
        if model_id in CURATED_MODELS:
            return CURATED_MODELS[model_id]
        is_nemotron = "nemotron" in model_id.lower()
        return ModelSpec(
            model_id=model_id,
            display_name=model_id,
            description="NVIDIA NIM catalog model.",
            min_temperature=0.0,
            max_temperature=1.0,
            default_temperature=0.5,
            max_tokens=4096,
            supports_top_p=True,
            default_top_p=0.95 if is_nemotron else 0.9,
            supports_reasoning_toggle=is_nemotron,
        )

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "nvidia_configured": self.has_nvidia_key,
            "tavily_configured": self.has_tavily_key,
            "base_url": self.nvidia_base_url,
            "default_model": self.nvidia_model,
            "embedding_model": self.nvidia_embedding_model,
            "max_pdf_size_mb": self.max_pdf_size_mb,
        }


def get_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    load_dotenv(BASE_DIR / ".env", override=False)
    return Settings()
