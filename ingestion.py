"""
PDF ingestion: text extraction, OCR, and chunking.

Turns a PDF (plus a chosen page range) into tagged, chunked text ready to
be embedded and indexed — the "Query -> ... -> LLM" pipeline's first
stage. Nothing here calls Gemini; that starts in retrieval.py (embedding)
and generation.py (answering).
"""

import re

import pytesseract
import pypdfium2 as pdfium
from pypdf import PdfReader

from rag_utils import CHUNK_SIZE, CHUNK_OVERLAP


def extract_text_from_pdf(
    file, start_page: int = 1, end_page: int | None = None
) -> tuple[list[dict], list[int]]:
    """
    Pull raw text out of a PDF, per page, for pages start_page..end_page
    (1-indexed, inclusive). Indexing a whole textbook is slow and can exceed
    the free-tier quota, so we let the user pick a range.

    Returns (pages, empty_pages):
    - pages: one {"page": N, "text": "..."} dict per page that has
      extractable text, in page order. Page numbers are the real PDF page
      numbers, never invented — this is what citations are built from.
    - empty_pages: page numbers in the requested range with no extractable
      text at all — usually scanned images. This function only extracts;
      it's the caller's job to decide whether to OCR these (see
      ocr_empty_pages below) or just report them, so these pages are
      skipped here rather than silently merged into a neighbouring page's
      text either way.
    """
    file.seek(0)
    reader = PdfReader(file)
    pages, empty_pages = [], []
    for offset, page in enumerate(reader.pages[start_page - 1:end_page]):
        page_num = start_page + offset
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": page_num, "text": text})
        else:
            empty_pages.append(page_num)
    return pages, empty_pages


def ocr_available() -> bool:
    """
    Whether Tesseract OCR is actually usable on this machine. tesseract is
    a SYSTEM binary (not a pip package) that has to be installed
    separately — see the README — so this is checked once up front rather
    than discovered by letting every page's OCR attempt fail individually.
    """
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_page(file, page_num: int, dpi: int = 200) -> str:
    """
    Run OCR on one page of a PDF that normal text extraction found empty
    (most likely a scanned image). Rasterizes just that one page at a
    resolution reasonable for OCR accuracy, then runs Tesseract on it.

    Returns "" if OCR fails for any reason — a corrupted page, an
    unusual image format, tesseract missing despite ocr_available()'s
    earlier check — so one bad page degrades gracefully (falls back to
    "still no text") instead of breaking the rest of the document's
    indexing.
    """
    try:
        file.seek(0)
        pdf = pdfium.PdfDocument(file.read())
        image = pdf[page_num - 1].render(scale=dpi / 72).to_pil()
        return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


def ocr_empty_pages(file, empty_pages: list[int]) -> tuple[list[dict], list[int]]:
    """
    Attempt OCR on pages that normal text extraction found empty — the
    Phase 12 step that follows extract_text_from_pdf. Only ever runs on
    pages ALREADY KNOWN to have no extractable text, so a normal,
    non-scanned PDF triggers zero OCR work at all, however many pages it
    has: "do not run expensive OCR unnecessarily" falls straight out of
    this function only ever being called with a real empty_pages list.

    Returns (recovered, still_empty): recovered pages use the same
    {"page": N, "text": "..."} shape extract_text_from_pdf returns, so the
    caller can merge them straight back in; still_empty lists pages where
    OCR itself found nothing either (a genuinely blank page, a corrupted
    one, or tesseract not being installed on this machine).
    """
    recovered, still_empty = [], []
    for page_num in empty_pages:
        text = ocr_page(file, page_num)
        if text:
            recovered.append({"page": page_num, "text": text})
        else:
            still_empty.append(page_num)
    return recovered, still_empty


_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.",
    "vs.", "etc.", "e.g.", "i.e.", "fig.", "eq.", "no.", "approx.",
}


_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')


def split_sentences(text: str) -> list[str]:
    """
    Lightweight sentence splitter: breaks on '.', '!' or '?' followed by
    whitespace and what looks like the start of a new sentence, while
    trying not to break after common abbreviations (Dr., e.g., etc.).
    This is a regex heuristic, not a real NLP model — unusual punctuation
    can still fool it occasionally, but for chunk boundaries approximately
    right is enough; perfect sentence detection isn't required here.
    """
    pieces = _SENTENCE_SPLIT_RE.split(text)
    sentences: list[str] = []
    for piece in pieces:
        if sentences and sentences[-1].rsplit(" ", 1)[-1].lower() in _ABBREVIATIONS:
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return [" ".join(s.split()) for s in sentences if s.strip()]


def split_paragraphs(text: str) -> list[str]:
    """
    Split on blank lines — the only paragraph signal plain extracted PDF
    text reliably carries, since the font/bold/size metadata that would
    mark a real heading isn't preserved by pypdf's extract_text().
    """
    paragraphs = re.split(r"\n\s*\n+", text)
    return [p.strip() for p in paragraphs if p.strip()]


def _looks_like_heading(paragraph: str) -> bool:
    """
    Heuristic only, for the reason above: a short, single-line paragraph
    with no sentence-ending punctuation (e.g. "Chapter 2: UDP") is treated
    as a likely heading, so it merges into the paragraph that follows
    instead of becoming its own tiny, contextless chunk.
    """
    return (
        "\n" not in paragraph
        and len(paragraph) <= 80
        and not paragraph.rstrip().endswith((".", "!", "?"))
    )


def _merge_headings(paragraphs: list[str]) -> list[str]:
    merged: list[str] = []
    for p in paragraphs:
        if merged and _looks_like_heading(merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def _carry_overlap(current: list[str], overlap: int) -> tuple[list[str], int]:
    """How much of a just-closed chunk's tail carries into the next one, as whole sentences."""
    carry: list[str] = []
    carry_len = 0
    for sentence in reversed(current):
        added = len(sentence) + (1 if carry else 0)
        if carry_len + added > overlap:
            break
        carry.insert(0, sentence)
        carry_len += added
    return carry, carry_len


def _hard_wrap_sentence(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Fallback for a single sentence longer than chunk_size on its own (a
    run-on sentence, or text with no real sentence punctuation at all).
    Cuts on a word boundary at roughly chunk_size — the same approach the
    original character-count chunker always used — so one abnormally long
    "sentence" still produces properly-sized chunks instead of one
    oversized blob.
    """
    chunks = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks of roughly chunk_size characters,
    preferring to break at sentence boundaries over cutting mid-sentence,
    and keeping a short heading-like line attached to the paragraph that
    follows it rather than letting it float alone as its own chunk.

    Strategy: paragraph breaks are used first to merge a likely heading
    into the paragraph after it, then every paragraph is split into
    sentences, giving one flat list of sentences for the whole text.
    Sentences are packed into a chunk one at a time; when the next
    sentence would overflow chunk_size, the chunk is closed and a short
    tail of trailing sentences (up to `overlap` characters) carries into
    the new one, so an idea split across a boundary keeps context on both
    sides. A single sentence that is itself longer than chunk_size (rare)
    falls back to the old hard word-boundary cut, so one abnormally long
    sentence can't produce an oversized, unsplit chunk.

    Every path through the loop below advances to the next sentence, so
    this always terminates in O(number of sentences) outer iterations —
    worth noting because a naive "close chunk, carry overlap" loop can
    spin forever when overlap is configured close to or larger than
    chunk_size; this one is built to avoid that regardless of input.
    """
    paragraphs = _merge_headings(split_paragraphs(text))
    sentences = [s for p in paragraphs for s in (split_sentences(p) or [p])]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def emit():
        if current:
            chunks.append(" ".join(current).strip())

    i = 0
    while i < len(sentences):
        sentence = sentences[i]

        if not current and len(sentence) > chunk_size:
            chunks.extend(_hard_wrap_sentence(sentence, chunk_size, overlap))
            i += 1
            continue

        added_len = len(sentence) + (1 if current else 0)
        if current and current_len + added_len > chunk_size:
            emit()
            current, current_len = _carry_overlap(current, overlap)
            if current_len + added_len > chunk_size:
                current, current_len = [], 0
            if len(sentence) > chunk_size:
                chunks.extend(_hard_wrap_sentence(sentence, chunk_size, overlap))
            else:
                current.append(sentence)
                current_len += len(sentence) + (1 if len(current) > 1 else 0)
            i += 1
            continue

        current.append(sentence)
        current_len += added_len
        i += 1

    emit()
    return [c for c in chunks if c]


def tag_chunks(
    chunks: list[str], doc_id: str, doc_name: str,
    page: int | None = None, start_index: int = 0,
) -> list[dict]:
    """
    Attach document identity to each chunk of one document: which document,
    which page it came from, a running chunk_index, and a globally unique
    chunk_id built from doc_id + chunk_index.

    This is what lets a multi-document knowledge base tell chunks apart
    (scope retrieval to selected documents, drop one document's chunks
    without touching any other document's) and what citations read
    doc_name/page from. Deliberately separate from chunk_text() itself,
    which only knows about splitting text, not documents or pages.

    start_index lets a caller tagging one document's chunks page by page
    (chunk_document, below) keep a single running chunk_index across the
    whole document instead of restarting at 0 for every page.
    """
    return [
        {
            "text": c,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "page": page,
            "chunk_index": start_index + i,
            "chunk_id": f"{doc_id}:{start_index + i}",
        }
        for i, c in enumerate(chunks)
    ]


def chunk_document(
    pages: list[dict], doc_id: str, doc_name: str,
    chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Chunk a whole document page by page — so no chunk ever spans a page
    break — and tag every resulting chunk with its real page number via
    tag_chunks(). This is the page-aware replacement for calling
    chunk_text() once over a document's whole concatenated text: the
    chunking algorithm itself (chunk_text) is untouched, this just calls
    it once per page and keeps a running chunk_index across all of them.
    """
    tagged: list[dict] = []
    for page in pages:
        page_chunks = chunk_text(page["text"], chunk_size, overlap)
        tagged.extend(
            tag_chunks(page_chunks, doc_id, doc_name, page=page["page"], start_index=len(tagged))
        )
    return tagged

