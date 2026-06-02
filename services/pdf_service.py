"""
pdf_service.py
PDF text extraction with:
- Normal pypdf extraction (fast, for digital PDFs)
- OCR fallback via pytesseract + pdf2image (for scanned/image PDFs)
- Per-page text + page number tracking for metadata
- Sentence-boundary chunking
"""

import re
import io
from pypdf import PdfReader
from pypdf.errors import PdfReadError

# OCR imports — optional, graceful fallback if not installed
try:
    import pytesseract
    from pdf2image import convert_from_bytes
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


# ── Chunking ──────────────────────────────────────────────────────────────────

def _split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text at sentence boundaries for better RAG quality."""
    if not text:
        return []

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current = [], ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 > chunk_size and current:
            chunks.append(current.strip())
            current = current[-chunk_overlap:] + " " + sentence
        else:
            current = (current + " " + sentence).strip()

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ── Per-page extraction ───────────────────────────────────────────────────────

def _extract_page_text_ocr(page_image) -> str:
    """Run Tesseract OCR on a PIL image of a PDF page."""
    if not OCR_AVAILABLE:
        return ""
    try:
        return pytesseract.image_to_string(page_image, lang="eng")
    except Exception as e:
        print(f"[pdf_service] OCR error: {e}")
        return ""


def extract_pages(pdf_file) -> list[tuple[int, str]]:
    """
    Extract text from every page of a PDF.
    Returns list of (page_number, text) tuples (1-indexed).
    Uses OCR fallback for pages where normal extraction yields no text.
    """
    if hasattr(pdf_file, "seek"):
        pdf_file.seek(0)

    raw_bytes = pdf_file.read() if hasattr(pdf_file, "read") else open(pdf_file, "rb").read()

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except PdfReadError as e:
        raise ValueError(f"Invalid or corrupted PDF: {e}") from e

    pages_text: list[tuple[int, str]] = []

    # Pre-convert to images once if OCR is available (saves repeated calls)
    page_images = None
    if OCR_AVAILABLE:
        try:
            page_images = convert_from_bytes(raw_bytes, dpi=200)
        except Exception as e:
            print(f"[pdf_service] pdf2image conversion failed: {e}")

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        # OCR fallback — if page has no extractable text
        if not text.strip() and OCR_AVAILABLE and page_images:
            img_index = page_num - 1
            if img_index < len(page_images):
                text = _extract_page_text_ocr(page_images[img_index])

        if text.strip():
            pages_text.append((page_num, text.strip()))

    return pages_text


# ── Public API ────────────────────────────────────────────────────────────────

def extract_chunks_with_metadata(
    pdf_file,
    source_file: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[list[str], list[int]]:
    """
    Extract and chunk a PDF.
    Returns:
        chunks       — list of text strings
        page_numbers — list of page numbers, aligned with chunks
    """
    pages = extract_pages(pdf_file)

    if not pages:
        return [], []

    chunks: list[str] = []
    page_numbers: list[int] = []

    for page_num, page_text in pages:
        page_chunks = _split_text(page_text, chunk_size, chunk_overlap)
        chunks.extend(page_chunks)
        page_numbers.extend([page_num] * len(page_chunks))

    return chunks, page_numbers


# Legacy shim — keeps old callers working
def extract_and_chunk_pdf(pdf_file) -> list[str]:
    chunks, _ = extract_chunks_with_metadata(pdf_file, source_file="unknown")
    return chunks
