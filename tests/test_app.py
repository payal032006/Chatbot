"""Automated unit and Streamlit smoke tests for the NVIDIA NIM AI Chatbot."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from config import Settings
from database.db import DatabaseManager
from modules.chat import ChatServiceError, NvidiaChatService
from modules.embeddings import PDFVectorStore
from modules.history import HistoryManager
from modules.pdf_processor import (
    PDFChunk,
    PDFProcessingError,
    process_pdf_file,
    split_text_into_chunks,
    validate_pdf_upload,
)
from modules.web_search import WebSearchError, WebSearchService
from utils.helpers import (
    generate_chat_title,
    is_empty_message,
    safe_error_message,
    sanitize_filename,
    split_thinking_and_answer,
)


def build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Construct a valid minimal PDF 1.4 byte payload with the given text per page."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_nums = []
    next_id = 4
    page_entries = []
    for text in pages_text:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_nums.append(f"{page_id} 0 R")

        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        page_entries.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("latin-1")
        )
        page_entries.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        )

    kids = " ".join(page_obj_nums)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages_text)} >>\nendobj\n".encode("latin-1"))
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )
    objects.extend(page_entries)

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(body)


class ChatbotTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="nvidia_chatbot_test_"))
        self.settings = Settings()
        self.settings.nvidia_api_key = "nvapi-test-placeholder-12345"
        self.settings.tavily_api_key = "tvly-test-placeholder-12345"
        self.settings.sqlite_db_path = self.tmp_dir / "test.db"
        self.settings.upload_dir = self.tmp_dir / "uploads"
        self.settings.faiss_dir = self.tmp_dir / "faiss"
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.settings.faiss_dir.mkdir(parents=True, exist_ok=True)
        self.db = DatabaseManager(self.settings.sqlite_db_path)
        self.history = HistoryManager(self.db, self.settings)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_helpers_and_key_redaction(self) -> None:
        self.assertTrue(is_empty_message("   \n\t "))
        self.assertFalse(is_empty_message("Hello"))
        self.assertEqual(sanitize_filename("../../evil file?.pdf"), "evil_file_.pdf")
        self.assertEqual(generate_chat_title("  How does NVIDIA NIM work?  "), "How does NVIDIA NIM work?")

        thinking, answer = split_thinking_and_answer("<think>Step 1</think>\nFinal concise answer.")
        self.assertEqual(thinking, "Step 1")
        self.assertEqual(answer, "Final concise answer.")

        msg = safe_error_message(RuntimeError("Error with nvapi-SECRETKEY999 and tvly-SECRET123"))
        self.assertNotIn("SECRETKEY999", msg)
        self.assertNotIn("SECRET123", msg)

    def test_sqlite_history_lifecycle(self) -> None:
        conv = self.history.create_chat(model="nvidia/llama-3.3-nemotron-super-49b-v1.5")
        conv_id = conv["id"]

        self.history.save_message(conv_id, "user", "Explain FAISS vector indexing clearly")
        self.history.save_message(
            conv_id,
            "assistant",
            "FAISS indexes dense vectors for fast similarity search.",
            metadata={"used_web_search": False, "used_pdf": True},
        )

        chats = self.history.list_chats()
        self.assertEqual(len(chats), 1)
        self.assertIn("Explain FAISS", chats[0]["title"])

        msgs = self.history.get_messages(conv_id)
        self.assertEqual(len(msgs), 2)
        self.assertTrue(msgs[1]["metadata"]["used_pdf"])

        self.history.clear_chat_context(conv_id)
        self.assertEqual(len(self.history.get_messages(conv_id)), 0)

        self.history.delete_chat(conv_id)
        self.assertEqual(len(self.history.list_chats()), 0)

    def test_pdf_processing_text_and_scanned(self) -> None:
        pdf_bytes = build_minimal_pdf([
            "Page one covers NVIDIA NIM inference microservices and streaming chat completions.",
            "Page two discusses FAISS similarity search and PyPDF document chunking.",
        ])
        result = process_pdf_file(
            filename="guide.pdf",
            file_bytes=pdf_bytes,
            upload_dir=self.settings.upload_dir,
            conversation_id="conv1",
            max_size_mb=5,
        )
        self.assertFalse(result.is_scanned)
        self.assertEqual(result.num_pages, 2)
        self.assertEqual(len(result.chunks), 2)
        self.assertEqual(result.chunks[0].page_number, 1)
        self.assertEqual(result.chunks[1].page_number, 2)

        # Scanned/blank PDF detection
        blank_pdf = build_minimal_pdf(["", ""])
        scanned_res = process_pdf_file(
            filename="scanned.pdf",
            file_bytes=blank_pdf,
            upload_dir=self.settings.upload_dir,
            conversation_id="conv1",
            max_size_mb=5,
        )
        self.assertTrue(scanned_res.is_scanned)
        self.assertIn("scanned", scanned_res.warning_message.lower())

        # Validation failures
        with self.assertRaises(PDFProcessingError):
            validate_pdf_upload("notes.txt", b"hello", max_size_mb=5)
        with self.assertRaises(PDFProcessingError):
            validate_pdf_upload("big.pdf", b"%PDF" + b"0" * (2 * 1024 * 1024), max_size_mb=1)

        # Chunking overlap check
        long_text = "Sentence one about AI. " * 80
        chunks = split_text_into_chunks(long_text, page_number=3, source_name="long.pdf", chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.page_number == 3 for c in chunks))

    def test_faiss_vector_store_indexing_and_retrieval(self) -> None:
        store = PDFVectorStore(self.settings, "conv_faiss")

        def fake_embed(texts: list[str], input_type: str) -> np.ndarray:
            vecs = []
            for t in texts:
                if "faiss" in t.lower() or "vector" in t.lower():
                    vecs.append([0.9, 0.1, 0.0, 0.0])
                else:
                    vecs.append([0.0, 0.1, 0.9, 0.0])
            arr = np.array(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / norms

        chunks = [
            PDFChunk(text="FAISS provides fast vector similarity search.", page_number=1, chunk_index=0, source_name="doc.pdf"),
            PDFChunk(text="Streamlit renders interactive Python web apps.", page_number=2, chunk_index=1, source_name="doc.pdf"),
        ]
        with patch.object(store, "_embed_texts", side_effect=fake_embed):
            added = store.add_chunks(chunks)
            self.assertEqual(added, 2)

            # Reload from disk to verify persistence
            reloaded = PDFVectorStore(self.settings, "conv_faiss")
            self.assertEqual(reloaded.chunk_count, 2)
            with patch.object(reloaded, "_embed_texts", side_effect=fake_embed):
                matches = reloaded.search("How does FAISS vector search work?", top_k=2)
                self.assertGreaterEqual(len(matches), 1)
                self.assertEqual(matches[0]["page_number"], 1)

    def test_web_search_service(self) -> None:
        self.assertTrue(WebSearchService.should_auto_search("What is the latest NVIDIA news today?"))
        self.assertFalse(WebSearchService.should_auto_search("Explain binary search in Python"))

        service = WebSearchService(self.settings)
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "NVIDIA NIM Docs",
                    "url": "https://docs.nvidia.com/nim/",
                    "content": "NVIDIA NIM provides containerized microservices.",
                    "score": 0.95,
                }
            ]
        }
        service._client = mock_client
        results = service.search("NVIDIA NIM")
        self.assertEqual(len(results), 1)
        ctx = WebSearchService.format_search_context(results)
        self.assertIn("https://docs.nvidia.com/nim/", ctx)

        # Missing key error
        no_key_settings = Settings()
        no_key_settings.tavily_api_key = ""
        with self.assertRaises(WebSearchError):
            WebSearchService(no_key_settings).search("news")

    def test_chat_service_prompt_and_model_filtering(self) -> None:
        chat = NvidiaChatService(self.settings)
        filtered = chat.get_available_models(["nvidia/llama-3.3-nemotron-super-49b-v1.5", "nvidia/llama-nemotron-embed-1b-v2"])
        filtered_ids = [m.model_id for m in filtered]
        self.assertIn("nvidia/llama-3.3-nemotron-super-49b-v1.5", filtered_ids)
        self.assertNotIn("nvidia/llama-nemotron-embed-1b-v2", filtered_ids)

        msgs = chat.build_messages(
            history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            user_query="Summarize page 1",
            response_style="Concise",
            model_id="nvidia/llama-3.3-nemotron-super-49b-v1.5",
            pdf_context="Document: doc.pdf (Page 1)\nContent: Sample excerpt.",
            web_context="[1] Title: Test\nURL: https://example.com\nExcerpt: Info",
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("detailed thinking off", msgs[0]["content"])
        self.assertIn("Page 1", msgs[0]["content"])
        self.assertIn("https://example.com", msgs[0]["content"])
        self.assertEqual(msgs[-1]["content"], "Summarize page 1")

        # Missing key raises ChatServiceError
        no_key = Settings()
        no_key.nvidia_api_key = ""
        with self.assertRaises(ChatServiceError):
            list(NvidiaChatService(no_key).stream_response(msgs, "nvidia/llama-3.3-nemotron-super-49b-v1.5", 0.4))

    def test_streamlit_apptest_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Streamlit AppTest raised exception: {at.exception}")
        # Verify welcome screen and sidebar controls rendered cleanly
        self.assertGreaterEqual(len(at.sidebar.selectbox), 1)
        self.assertGreaterEqual(len(at.sidebar.slider), 1)
        self.assertGreaterEqual(len(at.chat_input), 1)

        # Verify theme radio defaults to Light
        theme_radios = [r for r in at.sidebar.radio if r.label == "Theme"]
        self.assertEqual(len(theme_radios), 1)
        self.assertEqual(theme_radios[0].value, "Light")


if __name__ == "__main__":
    unittest.main(verbosity=2)
