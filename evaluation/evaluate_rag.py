"""
evaluate_rag.py — retrieval and (where an API key is available) answer-
quality evaluation for the RAG pipeline.

Usage:
    python evaluation/evaluate_rag.py
    python evaluation/evaluate_rag.py --pdf my_notes.pdf --dataset my_eval.json --k 5

With no arguments, this runs against the bundled sample (sample_document.pdf
+ sample_eval_set.json) so the script works out of the box. To evaluate your
own material, point --pdf at a real document and write a matching --dataset:
a JSON list of
    {"question": "...", "expected_answer": "...",
     "doc_name": "<the PDF's filename, must match exactly>",
     "expected_pages": [1, 2]}
entries. expected_pages can hold more than one page for a question whose
answer genuinely spans several pages (needed for Recall@K to mean anything
different from Hit Rate@K — see README's Evaluation section) and can be an
empty list [] for a question that is deliberately NOT answerable from the
document, to also exercise hallucination control (Phase 7).

Keyword (BM25) retrieval needs no API key at all and always runs. Semantic
retrieval, hybrid retrieval, and answer-quality scoring need to embed text
and/or generate answers, so they only run when GEMINI_API_KEY is set (via
.env, same as the app) — if it isn't, this prints exactly that and exits
after the keyword results, rather than guessing at numbers it can't produce.
No metric in this script's output is ever invented: every number printed is
computed from an actual retrieval or generation call made during this run.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# evaluation/ is one level below the project root, where rag_utils.py (and the
# ingestion/retrieval/generation modules it's split into) live.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from rag_utils import get_client
from ingestion import extract_text_from_pdf, chunk_document
from retrieval import keyword_retrieve, retrieve_top_chunks, hybrid_retrieve, embed_chunks, embed_query, build_index
from generation import generate_answer, NO_EVIDENCE_MESSAGE

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = SCRIPT_DIR / "sample_document.pdf"
DEFAULT_DATASET = SCRIPT_DIR / "sample_eval_set.json"


def load_dataset(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_query_vector_cache: dict = {}


def cached_embed_query(client, question: str):
    """
    Embed each distinct question only once per run of this script.
    Semantic and hybrid evaluation modes both need the same question's
    embedding — without this, every question gets embedded twice (once
    per mode) for no reason, doubling embedding API calls during
    evaluation specifically.
    """
    if question not in _query_vector_cache:
        _query_vector_cache[question] = embed_query(client, question)
    return _query_vector_cache[question]


def compute_metrics(per_question: list[dict], k: int) -> dict:
    """Hit Rate@K, Recall@K, Precision@K from each question's retrieval result."""
    if not per_question:
        return {"hit_rate": 0.0, "recall": 0.0, "precision": 0.0}
    hit_rate = sum(1 for r in per_question if r["hit"]) / len(per_question)
    recall = sum(
        (r["relevant_retrieved"] / r["total_relevant"]) if r["total_relevant"] else 0.0
        for r in per_question
    ) / len(per_question)
    precision = sum(r["relevant_retrieved"] / k for r in per_question) / len(per_question)
    return {"hit_rate": hit_rate, "recall": recall, "precision": precision}


def run_retrieval_eval(chunks: list[dict], dataset: list[dict], k: int, retrieve_fn, mode_label: str) -> dict:
    """
    Evaluate one retrieval method against the dataset. retrieve_fn(question,
    chunks, k) -> list[dict] does the actual retrieving — keyword, semantic,
    or hybrid — so this orchestration and the metrics it computes are
    identical regardless of which method is being measured.

    Questions with no expected relevant pages (deliberately out-of-scope
    questions) are excluded from Hit Rate/Recall/Precision, since those
    metrics presuppose there IS something relevant to find. Such questions
    matter more for hallucination control (Phase 7) than retrieval quality,
    and are reported on separately, in evaluate_answer_quality below.
    """
    in_scope = [q for q in dataset if q["expected_pages"]]
    skipped = len(dataset) - len(in_scope)

    per_question = []
    for entry in in_scope:
        retrieved = retrieve_fn(entry["question"], chunks, k)
        total_relevant = sum(
            1 for c in chunks
            if c["doc_name"] == entry["doc_name"] and c["page"] in entry["expected_pages"]
        )
        relevant_retrieved = sum(
            1 for c in retrieved
            if c["doc_name"] == entry["doc_name"] and c["page"] in entry["expected_pages"]
        )
        per_question.append({
            "question": entry["question"],
            "total_relevant": total_relevant,
            "relevant_retrieved": relevant_retrieved,
            "hit": relevant_retrieved > 0,
        })

    metrics = compute_metrics(per_question, k)
    metrics.update(mode=mode_label, n_questions=len(in_scope), n_skipped_out_of_scope=skipped)
    return metrics


def print_report(metrics: dict, k: int):
    print(f"\n{'=' * 60}")
    print(f"Retrieval Evaluation \u2014 {metrics['mode']}")
    print("=" * 60)
    print(f"Questions:     {metrics['n_questions']}")
    if metrics["n_skipped_out_of_scope"]:
        print(f"  (+{metrics['n_skipped_out_of_scope']} out-of-scope question(s) excluded "
              "— see the hallucination-control check below)")
    print(f"Top-K:         {k}")
    print(f"Hit Rate@{k}:   {metrics['hit_rate'] * 100:.1f}%")
    print(f"Recall@{k}:     {metrics['recall'] * 100:.1f}%")
    print(f"Precision@{k}:  {metrics['precision'] * 100:.1f}%")


def answer_quality_heuristic(generated_answer: str, expected_answer: str) -> float:
    """
    A lightweight, dependency-free proxy for answer quality: the fraction
    of the expected answer's significant words (4+ letters, to skip filler
    like "is"/"the"/"and") that also appear in the generated answer.

    This is NOT a substitute for human review or an LLM-judge — a correct,
    well-paraphrased answer can legitimately score lower here than a
    shallower one that happens to reuse more of the same words. Treat it as
    a cheap sanity check, not a verdict.
    """
    expected_words = {w for w in re.findall(r"[a-z]{4,}", expected_answer.lower())}
    if not expected_words:
        return 0.0
    generated_words = set(re.findall(r"[a-z]{4,}", generated_answer.lower()))
    return len(expected_words & generated_words) / len(expected_words)


def evaluate_answer_quality(client, index, chunks: list[dict], dataset: list[dict], k: int) -> dict:
    """
    Needs live generate_content calls, so only meaningful with a real
    GEMINI_API_KEY. Checks two different things per question:
    - in-scope questions: the keyword-overlap heuristic above against
      expected_answer (a rough proxy, not a rigorous score)
    - out-of-scope questions (expected_pages == []): whether the system
      correctly refused with NO_EVIDENCE_MESSAGE rather than guessing —
      Phase 7's hallucination control, exercised end-to-end here
    """
    overlap_scores, refusals = [], []
    for entry in dataset:
        query_vector = cached_embed_query(client, entry["question"])
        retrieved = hybrid_retrieve(index, query_vector, chunks, entry["question"], k=k)
        answer = generate_answer(client, entry["question"], [c["text"] for c in retrieved])
        if entry["expected_pages"]:
            overlap_scores.append(answer_quality_heuristic(answer, entry["expected_answer"]))
        else:
            refusals.append(answer.strip() == NO_EVIDENCE_MESSAGE)
    return {
        "n_answered": len(overlap_scores),
        "mean_keyword_overlap": sum(overlap_scores) / len(overlap_scores) if overlap_scores else 0.0,
        "n_out_of_scope": len(refusals),
        "correctly_refused": sum(refusals),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline's retrieval quality.")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF), help="PDF to index and evaluate against")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSON file of evaluation questions")
    parser.add_argument("--k", type=int, default=5, help="Top-K used for every metric")
    args = parser.parse_args()

    load_dotenv()  # app.py does this on import; this script runs standalone, so it needs its own call

    print(f"Indexing {args.pdf} ...")
    with open(args.pdf, "rb") as f:
        pages, empty_pages = extract_text_from_pdf(f, 1, None)
    doc_name = Path(args.pdf).name
    chunks = chunk_document(pages, doc_id=doc_name, doc_name=doc_name)
    dataset = load_dataset(args.dataset)
    print(f"{len(chunks)} chunks from {len(pages)} pages. {len(dataset)} evaluation questions loaded.")
    if empty_pages:
        print(f"Note: {len(empty_pages)} page(s) had no extractable text and were skipped: {empty_pages}")

    # --- Keyword (BM25): pure local computation, always runs, never fabricated ---
    keyword_metrics = run_retrieval_eval(
        chunks, dataset, args.k,
        retrieve_fn=lambda q, c, k: keyword_retrieve(q, c, k),
        mode_label="keyword (BM25)",
    )
    print_report(keyword_metrics, args.k)

    # --- Semantic + hybrid retrieval, and answer quality: need a live Gemini call ---
    try:
        client = get_client()
    except ValueError as e:
        print(f"\nSemantic retrieval, hybrid retrieval, and answer-quality evaluation SKIPPED: {e}")
        print("(The keyword/BM25 results above are real and complete regardless — they need no API key.)")
        return

    try:
        print("\nGEMINI_API_KEY found \u2014 embedding chunks for semantic/hybrid evaluation ...")
        vectors = embed_chunks(client, [c["text"] for c in chunks])
        index = build_index(vectors)
    except Exception as e:
        print(f"\nSemantic/hybrid retrieval and answer-quality evaluation SKIPPED: embedding failed ({e}).")
        return

    semantic_metrics = run_retrieval_eval(
        chunks, dataset, args.k,
        retrieve_fn=lambda q, c, k: retrieve_top_chunks(index, cached_embed_query(client, q), c, k),
        mode_label="semantic (FAISS)",
    )
    print_report(semantic_metrics, args.k)

    hybrid_metrics = run_retrieval_eval(
        chunks, dataset, args.k,
        retrieve_fn=lambda q, c, k: hybrid_retrieve(index, cached_embed_query(client, q), c, q, k),
        mode_label="hybrid (semantic + keyword)",
    )
    print_report(hybrid_metrics, args.k)

    print(f"\n{'=' * 60}")
    print("Answer Quality (heuristic) + Hallucination Control")
    print("=" * 60)
    aq = evaluate_answer_quality(client, index, chunks, dataset, args.k)
    print(f"In-scope questions answered:          {aq['n_answered']}")
    print(f"Mean keyword overlap with expected:   {aq['mean_keyword_overlap'] * 100:.1f}%  (heuristic, not authoritative)")
    print(f"Out-of-scope questions:               {aq['n_out_of_scope']}")
    print(f"Correctly said 'couldn't find this':  {aq['correctly_refused']}/{aq['n_out_of_scope']}")


if __name__ == "__main__":
    main()
