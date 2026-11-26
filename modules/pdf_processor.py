"""PDF validation, text extraction via PyPDF, scanned-PDF detection, and chunking."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from utils.helpers import sanitize_filename


class PDFProcessingError(Exception):
    """User-safe exception raised when an uploaded PDF cannot be validated or read."""


@dataclass
class PDFChunk:
    """A text chunk extracted from a specific PDF page."""

    text: str
    page_number: int
    chunk_index: int
    source_name: str


@dataclass
class PDFExtractionResult:
    """Outcome of extracting and chunking a PDF document."""

    filename: str
    saved_path: Path
    num_pages: int
    chunks: list[PDFChunk]
    is_scanned: bool = False
    warning_message: str = ""


def validate_pdf_upload(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int = 20,
) -> str:
    """Validate uploaded PDF filename, extension, and size; return sanitized filename."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Unsupported file type. Please upload a valid `.pdf` document.")
    if not file_bytes:
        raise PDFProcessingError("The uploaded PDF file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise PDFProcessingError(
            f"PDF size ({size_mb:.1f} MB) exceeds the {max_size_mb} MB limit."
        )
    if not file_bytes.lstrip()[:8].startswith(b"%PDF"):
        raise PDFProcessingError("The file does not appear to be a valid PDF document.")

    return sanitize_filename(filename)


def split_text_into_chunks(
    text: str,
    page_number: int,
    source_name: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
    start_index: int = 0,
) -> list[PDFChunk]:
    """Split page text into overlapping chunks along natural boundaries."""
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip()).strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [
            PDFChunk(
                text=cleaned,
                page_number=page_number,
                chunk_index=start_index,
                source_name=source_name,
            )
        ]

    chunks: list[PDFChunk] = []
    start = 0
    idx = start_index
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer splitting on paragraph, sentence, or whitespace boundary
            for sep in ("\n", ". ", "? ", "! ", " "):
                split_pos = cleaned.rfind(sep, start + int(chunk_size * 0.55), end)
                if split_pos != -1:
                    end = split_pos + len(sep)
                    break

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(
                PDFChunk(
                    text=segment,
                    page_number=page_number,
                    chunk_index=idx,
                    source_name=source_name,
                )
            )
            idx += 1

        if end >= text_len:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def process_pdf_file(
    filename: str,
    file_bytes: bytes,
    upload_dir: Path,
    conversation_id: str,
    max_size_mb: int = 20,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> PDFExtractionResult:
    """Validate, save, extract text, detect scanned PDFs, and chunk a PDF file."""
    safe_name = validate_pdf_upload(filename, file_bytes, max_size_mb=max_size_mb)

    conv_upload_dir = upload_dir / conversation_id
    conv_upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = conv_upload_dir / safe_name
    saved_path.write_bytes(file_bytes)

    try:
        reader = PdfReader(BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if not decrypt_result:
                    raise PDFProcessingError(
                        "This PDF is password-protected and cannot be read without unlocking it first."
                    )
            except PDFProcessingError:
                raise
            except Exception as exc:
                raise PDFProcessingError(
                    "This PDF is encrypted and could not be decrypted."
                ) from exc

        num_pages = len(reader.pages)
        if num_pages == 0:
            raise PDFProcessingError("The uploaded PDF contains zero pages.")

        all_chunks: list[PDFChunk] = []
        total_alnum_chars = 0
        chunk_counter = 0

        for page_idx, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception:
                page_text = ""

            alnum_count = sum(1 for ch in page_text if ch.isalnum())
            total_alnum_chars += alnum_count

            page_chunks = split_text_into_chunks(
                text=page_text,
                page_number=page_idx,
                source_name=safe_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                start_index=chunk_counter,
            )
            all_chunks.extend(page_chunks)
            chunk_counter += len(page_chunks)

    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(f"Failed to read `{safe_name}`: it may be corrupted.") from exc

    # Scanned/image-only PDF detection: no meaningful extractable text
    is_scanned = total_alnum_chars < 30 or len(all_chunks) == 0
    if is_scanned:
        return PDFExtractionResult(
            filename=safe_name,
            saved_path=saved_path,
            num_pages=num_pages,
            chunks=[],
            is_scanned=True,
            warning_message=(
                f"`{safe_name}` ({num_pages} page{'s' if num_pages != 1 else ''}) appears to be a "
                "scanned or image-only PDF with no extractable text. Scanned PDFs are currently "
                "unsupported because OCR is not enabled."
            ),
        )

    return PDFExtractionResult(
        filename=safe_name,
        saved_path=saved_path,
        num_pages=num_pages,
        chunks=all_chunks,
        is_scanned=False,
    )
