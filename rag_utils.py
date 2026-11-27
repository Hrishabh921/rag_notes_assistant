"""
Shared core: configuration constants, the Gemini client, and persistence.

The rest of the pipeline is split by stage — ingestion.py (extraction,
OCR, chunking), retrieval.py (embedding, search, reranking), generation.py
(answers, summaries, comparisons, study tools) — each importing from here
what it needs. Kept deliberately unabstracted throughout (no LangChain) so
every step is visible — this is the part you should be able to explain
line-by-line in an interview.
"""

import hashlib
import json
import logging
import os
import time
from datetime import datetime

import numpy as np
import faiss
from pypdf import PdfReader
from google import genai
from google.genai import errors

EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-flash-lite-latest"  # fast and generous on the free tier; Flash is the first backup
# Tried in this order whenever the model before it is overloaded or unavailable (see
# generate_with_fallback): the other current alias first, then pinned versions as a last resort.
GEN_FALLBACK_MODELS = ["gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-3.5-flash"]
MODEL_COOLDOWN_SECONDS = 120    # after a model fails, the others are tried first for this long
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 100   # overlap so we don't cut a relevant sentence in half
TOP_K = 3             # how many chunks to retrieve per question

EMBED_BATCH_SIZE = 100          # the embedding API accepts at most 100 texts per call
MAX_CHUNKS = 400                # safety cap so one document can't burn the whole free-tier quota
MAX_FILE_SIZE_MB = 50           # reject an oversized upload before even attempting to parse it
MAX_HISTORY_TURNS = 3           # controlled context window: how many prior Q&A pairs stay "in memory"
HYBRID_CANDIDATE_POOL = 20      # how many chunks semantic and keyword search each consider before fusion

# Anchored to this file's own location (not the current working directory), so persistence always
# lands in the project root regardless of where app.py or evaluate_rag.py was launched from.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR = os.path.join(_PROJECT_ROOT, "indexes")
DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
_INDEX_FILE = os.path.join(INDEX_DIR, "faiss.index")
_CHUNKS_FILE = os.path.join(DATA_DIR, "chunks.json")
_DOCUMENTS_FILE = os.path.join(DATA_DIR, "documents.json")
RERANK_POOL_SIZE = 10           # how many fused candidates the optional LLM reranker is shown
RATE_LIMIT_WAIT_SECONDS = 60    # how long to wait when the free tier says "slow down" (HTTP 429)
MAX_RETRIES = 4


def get_client() -> genai.Client:
    """
    Create a Gemini client from the GEMINI_API_KEY environment variable.

    No client-level retries: an overloaded model can take ~30-40s just to answer 503, so
    retrying the same model doubles the wait. Generation moves straight on to another model
    instead (generate_with_fallback); embeddings, which have no alternative model, wait and
    retry in retrieval._embed_with_retry.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not set. Copy .env.example to .env and add your key."
        )
    return genai.Client(api_key=api_key)


# Errors that mean "this model can't serve you right now" rather than "this request is
# wrong": overloaded (503), internal error (500), timed out (504), out of quota (429 -
# free-tier quotas are per model), or the model is gone (404). Another model can still answer.
_FALLBACK_CODES = {404, 429, 500, 503, 504}
_cooling_until: dict[str, float] = {}   # model -> time.monotonic() until which it is tried last
_log = logging.getLogger(__name__)


def generate_with_fallback(client: genai.Client, contents, config=None):
    """
    client.models.generate_content, made resilient to a busy model: on one of the errors
    above it moves on to the next model in [GEN_MODEL] + GEN_FALLBACK_MODELS instead of
    failing the request. Free-tier models have separate capacity and quotas, so when one
    is overloaded another usually still answers.

    A model that just failed goes on a short cooldown (MODEL_COOLDOWN_SECONDS) and is
    tried after the others until it ends, so during an outage every request doesn't first
    wait on the same dead model. Errors another model wouldn't fix (a malformed request, a
    bad API key) are raised immediately. If every model fails, the most telling error is
    raised: an overload or quota error rather than a "model not found".

    Each switch is logged as a warning, so the terminal running the app shows which model
    answered.
    """
    models = [GEN_MODEL] + [m for m in GEN_FALLBACK_MODELS if m != GEN_MODEL]
    now = time.monotonic()
    ready = [m for m in models if _cooling_until.get(m, 0.0) <= now]
    order = ready + [m for m in models if m not in ready]  # cooling-down models last, not skipped

    last_error = None
    for model in order:
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code not in _FALLBACK_CODES:
                raise
            _cooling_until[model] = time.monotonic() + MODEL_COOLDOWN_SECONDS
            _log.warning("Gemini model %s failed with %s; trying the next model.", model, e.code)
            if last_error is None or e.code != 404:
                last_error = e
            continue
        _cooling_until.pop(model, None)
        if model != GEN_MODEL:
            _log.warning("Answered by fallback model %s.", model)
        return response
    raise last_error


def get_page_count(file) -> int:
    """How many pages does this PDF have?"""
    file.seek(0)
    return len(PdfReader(file).pages)


def hash_file(file) -> str:
    """
    Stable content hash for an uploaded PDF, used to detect duplicate
    uploads — including the same file re-uploaded under a different name.
    """
    file.seek(0)
    digest = hashlib.sha256(file.read()).hexdigest()
    file.seek(0)
    return digest


def save_index_to_disk(index: faiss.IndexFlatL2, chunks: list[dict], documents: dict):
    """
    Persist the FAISS index, chunk metadata, and document metadata to
    disk, so the app can restart without forcing a full re-index of
    documents that haven't changed. Called after every successful index
    or remove, so the on-disk state never lags far behind memory.

    The raw embedding vectors aren't saved separately: IndexFlatL2 stores
    them internally as a plain array, so they're recovered straight back
    out of the loaded index itself (via reconstruct_n) rather than kept
    as a second, separately-persisted copy that could drift out of sync.
    """
    os.makedirs(INDEX_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    faiss.write_index(index, _INDEX_FILE)
    with open(_CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    serializable_docs = {
        doc_id: {**doc, "indexed_at": doc["indexed_at"].isoformat()}
        for doc_id, doc in documents.items()
    }
    with open(_DOCUMENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable_docs, f)


def delete_persisted_index():
    """Remove any persisted index/metadata — used when the last document is removed, for a clean slate."""
    for path in (_INDEX_FILE, _CHUNKS_FILE, _DOCUMENTS_FILE):
        if os.path.exists(path):
            os.remove(path)


def load_index_from_disk():
    """
    Load a previously persisted FAISS index and its metadata, if any
    exists. Returns (index, chunks, documents, vectors), or
    (None, [], {}, None) if nothing has been persisted yet — a fresh
    project, or the very first run.

    Any failure while loading (a corrupted file, a FAISS version
    mismatch, a half-written file from a crash mid-save) falls back to
    the same empty result rather than raising, so a damaged persistence
    file degrades to "start fresh" instead of crashing the app on launch.
    """
    if not (os.path.exists(_INDEX_FILE) and os.path.exists(_CHUNKS_FILE) and os.path.exists(_DOCUMENTS_FILE)):
        return None, [], {}, None
    try:
        index = faiss.read_index(_INDEX_FILE)
        with open(_CHUNKS_FILE, encoding="utf-8") as f:
            chunks = json.load(f)
        with open(_DOCUMENTS_FILE, encoding="utf-8") as f:
            raw_docs = json.load(f)
        documents = {
            doc_id: {**doc, "indexed_at": datetime.fromisoformat(doc["indexed_at"])}
            for doc_id, doc in raw_docs.items()
        }
        vectors = (
            index.reconstruct_n(0, index.ntotal) if index.ntotal > 0
            else np.empty((0, index.d), dtype="float32")
        )
        return index, chunks, documents, vectors
    except Exception:
        return None, [], {}, None

