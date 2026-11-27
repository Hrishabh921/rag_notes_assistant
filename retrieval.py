"""
Embedding and retrieval: turning chunks into vectors, and finding the
right ones for a question.

Covers the "Query processing -> Semantic + keyword retrieval -> Candidate
chunks -> Reranking -> Top-K" stages of the pipeline. Takes chunks
produced by ingestion.py; hands its Top-K results to generation.py.
"""

import math
import re
import time
from functools import lru_cache

import numpy as np
import faiss
from google import genai
from google.genai import errors
from google.genai.types import EmbedContentConfig

from rag_utils import (
    EMBED_MODEL, EMBED_BATCH_SIZE, TOP_K, MAX_HISTORY_TURNS,
    HYBRID_CANDIDATE_POOL, RATE_LIMIT_WAIT_SECONDS, MAX_RETRIES,
    generate_with_fallback,
)


def _embed_with_retry(client: genai.Client, texts: list[str], task_type: str, on_wait=None):
    """
    Call the embedding API, riding out the two kinds of temporary failure instead of
    crashing:
    - 429, the free tier's per-minute limit: wait a minute and try again.
    - 500/503/504, Gemini overloaded: wait a few seconds (2, 4, 8, 16) and try again.

    Unlike generation (see rag_utils.generate_with_fallback), embeddings can't switch to
    another model when this one is busy: vectors from a different embedding model wouldn't
    be comparable with the ones already in the index.
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=EmbedContentConfig(task_type=task_type),
            )
        except errors.APIError as e:
            if e.code == 429:
                wait = RATE_LIMIT_WAIT_SECONDS
            elif e.code in (500, 503, 504):
                wait = 2 ** (attempt + 1)
            else:
                raise
            if attempt == MAX_RETRIES:
                raise
            if on_wait:
                on_wait(wait)
            time.sleep(wait)


def embed_chunks(client: genai.Client, chunks: list[str], progress_callback=None) -> np.ndarray:
    """
    Embed document chunks for storage, in batches of EMBED_BATCH_SIZE.

    The API rejects a request with more than 100 texts (that was the
    "at most 100 requests can be in one batch" error), so we loop.

    task_type=RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY (used in embed_query below)
    is asymmetric retrieval — the model embeds a question and its answer
    slightly differently so that matching them works better.

    progress_callback(done, total, message) lets the UI show a progress bar.
    """
    total = len(chunks)
    all_vectors = []

    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start:start + EMBED_BATCH_SIZE]

        def on_wait(seconds, done=len(all_vectors)):
            if progress_callback:
                progress_callback(done, total, f"Gemini is busy or rate-limited — waiting {seconds}s, then retrying...")

        response = _embed_with_retry(client, batch, "RETRIEVAL_DOCUMENT", on_wait=on_wait)

        # Safety check: vectors must line up 1:1 with chunks, otherwise
        # retrieval would silently return the wrong text.
        if len(response.embeddings) != len(batch):
            raise ValueError(
                f"Embedding API returned {len(response.embeddings)} vectors for {len(batch)} chunks."
            )

        all_vectors.extend(e.values for e in response.embeddings)
        if progress_callback:
            progress_callback(len(all_vectors), total, None)

    return np.array(all_vectors, dtype="float32")


def embed_query(client: genai.Client, query: str) -> np.ndarray:
    """Embed a single user question, tagged as a query (not a document)."""
    response = _embed_with_retry(client, [query], "RETRIEVAL_QUERY")
    return np.array([response.embeddings[0].values], dtype="float32")


def build_index(vectors: np.ndarray) -> faiss.IndexFlatL2:
    """
    Build an in-memory FAISS index over the chunk vectors.

    IndexFlatL2 checks every vector (exact search) — fine at this scale.
    Production systems with millions of vectors use approximate indexes
    (IVF, HNSW) that trade a little accuracy for a lot of speed.
    """
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    return index


def filter_chunks_by_doc(
    chunks: list[dict], vectors: np.ndarray, doc_ids: set[str]
) -> tuple[list[dict], np.ndarray]:
    """
    Keep only the chunks (and their matching vectors, same row order) whose
    doc_id is in doc_ids.

    Used two ways: to scope retrieval to the documents selected in the
    sidebar, and to drop a document's chunks when it's removed (pass every
    remaining doc_id as the keep-set).
    """
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] in doc_ids]
    filtered_chunks = [chunks[i] for i in keep]
    filtered_vectors = vectors[keep] if keep else np.empty((0, vectors.shape[1]), dtype="float32")
    return filtered_chunks, filtered_vectors


def retrieve_top_chunks(
    index: faiss.IndexFlatL2, query_vector: np.ndarray, chunks: list[dict], k: int = TOP_K
) -> list[dict]:
    """Find the k chunks whose embeddings are closest to the query embedding."""
    _distances, indices = index.search(query_vector, k)
    return [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]


@lru_cache(maxsize=4096)
def _tokenize(text: str) -> list[str]:
    """
    Lowercase word tokens for keyword scoring — simple and fast, no NLP
    dependency needed. Cached: a chunk's text never changes once it's
    indexed, but bm25_scores re-tokenizes every chunk on every single
    question — measured at ~12ms for a full 400-chunk knowledge base, pure
    repeated work across a multi-turn conversation. maxsize comfortably
    covers MAX_CHUNKS from more than one document at once.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(query: str, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """
    BM25 keyword-relevance score of the query against every chunk,
    implemented directly from the standard formula rather than pulling in
    a search library — this project's whole chunk count is small (capped
    by MAX_CHUNKS), so there's no need for an indexed keyword engine, just
    the formula itself. This is what catches exact terms — acronyms,
    codes, names — that an embedding can blur together with similar ones,
    complementing semantic (vector) search rather than replacing it.

    k1 and b are BM25's standard tuning constants (term-frequency
    saturation and document-length normalisation); 1.5 and 0.75 are the
    commonly used defaults.
    """
    query_terms = _tokenize(query)
    if not query_terms or not chunks:
        return np.zeros(len(chunks))

    doc_tokens = [_tokenize(c["text"]) for c in chunks]
    doc_lens = np.array([len(toks) for toks in doc_tokens], dtype="float64")
    avgdl = doc_lens.mean() if len(doc_lens) else 0.0
    n_docs = len(chunks)

    scores = np.zeros(n_docs)
    for term in set(query_terms):
        doc_freq = sum(1 for toks in doc_tokens if term in toks)
        if doc_freq == 0:
            continue
        idf = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
        for i, toks in enumerate(doc_tokens):
            tf = toks.count(term)
            if tf == 0:
                continue
            denom = tf + k1 * (1 - b + b * doc_lens[i] / avgdl) if avgdl else tf + k1
            scores[i] += idf * (tf * (k1 + 1)) / denom
    return scores


def keyword_retrieve(query: str, chunks: list[dict], k: int = TOP_K) -> list[dict]:
    """
    Pure keyword (BM25) retrieval — the standalone complement to
    hybrid_retrieve, with no semantic/embedding component at all. Useful
    on its own: needs no API call or FAISS index, so it's what the
    evaluation script (Phase 8) can always run, with or without a
    GEMINI_API_KEY available.
    """
    scores = bm25_scores(query, chunks)
    order = np.argsort(-scores)[:k]
    results = []
    for idx in order:
        if scores[idx] <= 0:
            break
        chunk = dict(chunks[idx])
        chunk["score"] = float(scores[idx])
        chunk["matched_by"] = "keyword"
        results.append(chunk)
    return results


def hybrid_retrieve(
    index: faiss.IndexFlatL2, query_vector: np.ndarray, chunks: list[dict], query_text: str,
    k: int = TOP_K, candidate_pool: int = HYBRID_CANDIDATE_POOL, rrf_k: int = 60,
) -> list[dict]:
    """
    Combine semantic (FAISS) and keyword (BM25) retrieval via Reciprocal
    Rank Fusion (RRF): rank candidates separately by each method, then
    fuse by RANK POSITION rather than raw score, since embedding distances
    and BM25 scores live on completely different scales and aren't
    directly comparable. A chunk ranked highly by either method gets a
    real boost; one ranked highly by BOTH rises to the top. Each returned
    chunk carries its fused "score" and which method(s) surfaced it, in
    "matched_by", for the Sources display.

    candidate_pool is how many chunks EACH method considers before fusion
    — wider than the final k, so a chunk that's merely 2nd-best
    semantically but 1st by keyword still gets a real chance to surface.
    """
    n = min(candidate_pool, len(chunks))
    if n == 0:
        return []

    _distances, semantic_indices = index.search(query_vector, n)
    semantic_rank = {
        int(idx): rank for rank, idx in enumerate(semantic_indices[0]) if 0 <= idx < len(chunks)
    }

    kw_scores = bm25_scores(query_text, chunks)
    keyword_order = [int(i) for i in np.argsort(-kw_scores)[:n]]
    keyword_rank = {idx: rank for rank, idx in enumerate(keyword_order) if kw_scores[idx] > 0}

    rrf: dict[int, float] = {}
    for idx, rank in semantic_rank.items():
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for idx, rank in keyword_rank.items():
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(rrf.items(), key=lambda kv: -kv[1])[:k]
    results = []
    for idx, score in ranked:
        chunk = dict(chunks[idx])
        chunk["score"] = score
        in_semantic, in_keyword = idx in semantic_rank, idx in keyword_rank
        chunk["matched_by"] = (
            "semantic + keyword" if in_semantic and in_keyword
            else "semantic" if in_semantic else "keyword"
        )
        results.append(chunk)
    return results


def recent_history(messages: list[dict], max_turns: int = MAX_HISTORY_TURNS) -> list[tuple[str, str]]:
    """
    The last max_turns COMPLETE (question, answer) pairs from the chat,
    most recent last — the controlled context window conversational memory
    runs on, so history sent to the LLM can't grow without bound as a
    conversation gets longer.

    Turns where the answer was an error are skipped (not useful context),
    and a trailing not-yet-answered question (the one currently being
    asked) is naturally left out, since it has no paired answer yet.
    """
    pairs = []
    i = 0
    while i < len(messages) - 1:
        a, b = messages[i], messages[i + 1]
        if a["role"] == "user" and b["role"] == "assistant" and not b.get("error"):
            pairs.append((a["content"], b["content"]))
            i += 2
        else:
            i += 1
    return pairs[-max_turns:]


def condense_question(client: genai.Client, question: str, history: list[tuple[str, str]]) -> str:
    """
    Rewrite a follow-up question into a standalone one using recent chat
    history, so retrieval embeds something searchable instead of an
    ambiguous pronoun: "What are its advantages?" -> "What are the
    advantages of TCP?". The standalone question then drives BOTH
    retrieval and the final answer, so generate_answer below needs no
    changes at all — it just receives a clearer question than before.

    Skipped entirely when there's no history yet (the first question in a
    conversation is already standalone) — no extra API call, no latency.
    """
    if not history:
        return question

    transcript = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history)
    prompt = f"""Given this conversation and a follow-up question, rewrite the follow-up as a \
standalone question that makes sense without the conversation. Only resolve \
pronouns and implicit references (like "it", "that", "those", "they"); otherwise \
keep it as close to the original wording as possible. If the follow-up is already \
standalone and unrelated to the conversation, return it unchanged. Output ONLY the \
rewritten question — no explanation, no quotes.

Conversation:
{transcript}

Follow-up question: {question}

Standalone question:"""
    response = generate_with_fallback(client, prompt)
    # .text is None when a reply comes back empty (e.g. filtered): keep the original question.
    return (response.text or "").strip() or question


def rerank_with_llm(client: genai.Client, question: str, candidates: list[dict], k: int = TOP_K) -> list[dict]:
    """
    Optional reranking stage: ask the LLM to pick and order the k most
    relevant passages from a wider candidate pool, using its language
    understanding rather than vector distance or keyword overlap alone —
    useful when a candidate is a close embedding match without actually
    answering the question, or vice versa. This costs an extra API call
    per question, so it's opt-in (a sidebar setting), never run by
    default.

    If the model's reply can't be parsed as the expected list of numbers,
    this falls back to the first k candidates in their original (fused)
    order rather than raising — reranking is meant to improve results, not
    become a new way for a question to fail outright.
    """
    if not candidates:
        return []

    listing = "\n".join(f"[{i}] {c['text'][:300]}" for i, c in enumerate(candidates))
    prompt = f"""You are ranking passages by relevance to a question. Given the question and \
numbered passages below, return ONLY a comma-separated list of the {k} most relevant \
passage numbers, most relevant first — nothing else, no explanation.

Question: {question}

Passages:
{listing}

Most relevant passage numbers (comma-separated):"""
    response = generate_with_fallback(client, prompt)

    order: list[int] = []
    for piece in re.findall(r"\d+", response.text or ""):
        idx = int(piece)
        if idx < len(candidates) and idx not in order:
            order.append(idx)

    if not order:
        return candidates[:k]

    reranked = [candidates[i] for i in order[:k]]
    if len(reranked) < k:  # model returned fewer valid indices than asked - pad, don't shortchange
        seen = set(order[:k])
        for i, c in enumerate(candidates):
            if i not in seen:
                reranked.append(c)
                if len(reranked) >= k:
                    break
    return reranked

