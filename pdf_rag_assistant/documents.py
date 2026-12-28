"""PDF text extraction and page-aware chunk creation."""

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    page_number: int


def extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Return non-empty page text with one-based PDF page numbers."""
    reader = PdfReader(BytesIO(pdf_bytes))
    if reader.is_encrypted:
        raise ValueError("This PDF is password-protected and cannot be read.")

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, " ".join(text.split())))

    if not pages:
        raise ValueError(
            "No selectable text was found. This app currently requires a "
            "text-based PDF rather than a scanned image PDF."
        )
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    max_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[DocumentChunk]:
    """Split page text into overlapping chunks without losing page metadata."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be between zero and max_chars.")

    chunks = []
    for page_number, page_text in pages:
        text = " ".join(page_text.split())
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start + max_chars // 2:
                    end = boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(DocumentChunk(chunk_text, page_number))
            if end == len(text):
                break

            next_start = max(start + 1, end - overlap_chars)
            next_boundary = text.find(" ", next_start, end)
            start = next_boundary + 1 if next_boundary != -1 else next_start

    return chunks
