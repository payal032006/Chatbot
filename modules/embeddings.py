"""NVIDIA NIM embedding generation and per-conversation FAISS vector store."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from openai import APIStatusError, AuthenticationError, OpenAI

from config import DEFAULT_EMBEDDING_MODELS, Settings
from modules.pdf_processor import PDFChunk
from utils.helpers import safe_error_message


class EmbeddingServiceError(Exception):
    """User-safe exception raised when embedding generation or FAISS indexing fails."""


class PDFVectorStore:
    """Builds, persists, and queries a FAISS cosine-similarity index using NVIDIA embeddings."""

    def __init__(self, settings: Settings, conversation_id: str) -> None:
        self.settings = settings
        self.conversation_id = conversation_id
        self.store_dir: Path = settings.faiss_dir / conversation_id
        self.index_path: Path = self.store_dir / "index.faiss"
        self.meta_path: Path = self.store_dir / "chunks.json"
        self._client: OpenAI | None = None
        self._index: faiss.Index | None = None
        self._chunks: list[dict[str, Any]] = []
        self._load_if_exists()

    def _get_client(self) -> OpenAI:
        if not self.settings.has_nvidia_key:
            raise EmbeddingServiceError(
                "NVIDIA_API_KEY is required to generate PDF embeddings. Configure it in `.env`."
            )
        if self._client is None:
            self._client = OpenAI(
                base_url=self.settings.nvidia_base_url,
                api_key=self.settings.nvidia_api_key,
                timeout=60.0,
                max_retries=2,
            )
        return self._client

    def _load_if_exists(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self._index = faiss.read_index(str(self.index_path))
                self._chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self._index = None
                self._chunks = []

    def _save(self) -> None:
        if self._index is None:
            return
        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps(self._chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _candidate_embedding_models(self) -> list[str]:
        candidates = [self.settings.nvidia_embedding_model]
        for fallback in DEFAULT_EMBEDDING_MODELS:
            if fallback not in candidates:
                candidates.append(fallback)
        return [m for m in candidates if m]

    def _embed_texts(self, texts: list[str], input_type: str) -> np.ndarray:
        """Call NVIDIA NIM embeddings endpoint in batches and return L2-normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        client = self._get_client()
        models_to_try = self._candidate_embedding_models()
        last_error: Exception | None = None

        for model_id in models_to_try:
            try:
                vectors: list[list[float]] = []
                batch_size = 32
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    response = client.embeddings.create(
                        input=batch,
                        model=model_id,
                        encoding_format="float",
                        extra_body={"input_type": input_type, "truncate": "END"},
                    )
                    sorted_data = sorted(response.data, key=lambda d: d.index)
                    vectors.extend(item.embedding for item in sorted_data)

                arr = np.array(vectors, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] != len(texts):
                    raise EmbeddingServiceError("Unexpected embedding response dimensions.")
                faiss.normalize_L2(arr)
                return arr
            except AuthenticationError as exc:
                raise EmbeddingServiceError(safe_error_message(exc)) from exc
            except APIStatusError as exc:
                last_error = exc
                # Retry with next embedding model only if model was not found / deprecated / unsupported
                if exc.status_code in (400, 404, 410, 422):
                    continue
                raise EmbeddingServiceError(safe_error_message(exc)) from exc
            except Exception as exc:
                last_error = exc
                raise EmbeddingServiceError(safe_error_message(exc)) from exc

        raise EmbeddingServiceError(
            safe_error_message(last_error) if last_error else "Unable to generate PDF embeddings."
        )

    def add_chunks(self, chunks: list[PDFChunk]) -> int:
        """Embed PDF chunks and add them to the conversation's FAISS index."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        vectors = self._embed_texts(texts, input_type="passage")
        dim = vectors.shape[1]

        if self._index is None or self._index.d != dim:
            self._index = faiss.IndexFlatIP(dim)
            self._chunks = []

        self._index.add(vectors)
        for chunk in chunks:
            self._chunks.append(
                {
                    "text": chunk.text,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "source_name": chunk.source_name,
                }
            )
        self._save()
        return len(chunks)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.15) -> list[dict[str, Any]]:
        """Retrieve the top-k most relevant PDF chunks for a user question."""
        if self._index is None or self._index.ntotal == 0 or not self._chunks:
            return []

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        query_vec = self._embed_texts([cleaned_query], input_type="query")
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)

        matches: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            if float(score) < min_score and matches:
                continue
            chunk_data = dict(self._chunks[idx])
            chunk_data["score"] = float(score)
            matches.append(chunk_data)

        return matches

    @staticmethod
    def format_pdf_context(matches: list[dict[str, Any]]) -> str:
        """Format retrieved PDF chunks with filename and page references for LLM prompting."""
        if not matches:
            return ""
        blocks: list[str] = []
        for item in matches:
            blocks.append(
                f"Document: {item['source_name']} (Page {item['page_number']})\n"
                f"Content: {item['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    def clear(self) -> None:
        """Delete the FAISS index and metadata from memory and disk."""
        self._index = None
        self._chunks = []
        if self.store_dir.exists():
            shutil.rmtree(self.store_dir, ignore_errors=True)
