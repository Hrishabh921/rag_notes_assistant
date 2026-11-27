"""
Generation: turning retrieved chunks into the final content a person
reads — grounded answers, summaries, comparisons, and study tools.

This is the pipeline's last stage: everything here takes already-chunked,
already-retrieved text as input and calls Gemini to produce something to
show the user. Nothing here does retrieval itself (see retrieval.py).
"""

import json
import re

from google import genai
from google.genai import types
from pydantic import BaseModel

from rag_utils import generate_with_fallback


def _safe_response_text(response) -> str:
    """
    Gemini's response.text can come back empty or None — most commonly
    when the response was blocked by safety filtering rather than a real
    API error, so it isn't an exception to catch, just an empty result.
    Returns a clear, actionable message instead of letting None or ""
    reach the UI as a blank-looking, broken answer.
    """
    return response.text or (
        "Gemini returned an empty response (the content may have been filtered). "
        "Try rephrasing, or a different page range."
    )


NO_EVIDENCE_MESSAGE = "I couldn't find enough information about this in the uploaded documents."


GROUNDING_RULES = f"""You are a study assistant that answers ONLY from the passages provided \
below. Follow these rules strictly:

1. Use ONLY the information in the passages below. Do not use any outside knowledge, even if \
you are confident it is correct.
2. Do not infer, assume, or fill in details that are not explicitly stated in the passages.
3. Do not fabricate facts, numbers, names, or quotes that are not present in the passages.
4. If the passages do not contain enough information to answer the question — fully or \
partially — respond with exactly this sentence and nothing else: "{NO_EVIDENCE_MESSAGE}\""""


SUMMARY_PROMPT_TEMPLATE = """You are a study assistant. Write a structured summary of the \
following document content, using ONLY the information it contains — do not add outside \
knowledge or invent details the text doesn't state. Organise the summary under exactly these \
five headings, in this order, as markdown:

## Overview
A short (2-4 sentence) description of what this content covers overall.

## Key Concepts
A bulleted list of the main concepts discussed.

## Important Definitions
A bulleted list of terms the content explicitly defines, each as "**Term** — definition". \
Omit this section entirely if the content defines no terms.

## Important Points
A bulleted list of other notable facts, figures, or claims worth remembering.

## Conclusion
A short (1-3 sentence) wrap-up of the overall takeaway.

Document content:
{content}

Summary:"""


COMPARISON_PROMPT_TEMPLATE = """You are comparing two documents. Using ONLY the information in \
the two documents below, write a structured comparison. Do not use outside knowledge or invent \
content neither document actually states.

Organise the comparison under exactly these five headings, in this order, as markdown:

## Common Topics
Topics or concepts that both documents discuss.

## Unique to {doc_a_name}
Topics or concepts that appear in {doc_a_name} but not in {doc_b_name}.

## Unique to {doc_b_name}
Topics or concepts that appear in {doc_b_name} but not in {doc_a_name}.

## Important Differences
Where the two documents genuinely disagree, define the same term differently, or present \
conflicting information on the same topic. Be specific about what each document actually says. \
If you find no real differences, say so explicitly rather than inventing any.

## Summary of Differences
A short (3-5 sentence) wrap-up of how the two documents relate to each other overall.

=== {doc_a_name} ===
{content_a}

=== {doc_b_name} ===
{content_b}

Comparison:"""


def compare_documents(
    client: genai.Client, chunks_a: list[dict], doc_a_name: str, chunks_b: list[dict], doc_b_name: str,
) -> str:
    """
    Structured comparison of two documents — common topics, topics unique
    to each, important differences, a summary — grounded ONLY in their
    actual indexed text.

    Like summarize_document and the Phase 10 study tools, this needs the
    FULL text of both documents, not a retrieval-scoped subset: the point
    is comparing everything in each, not answering one specific question.
    """
    if not chunks_a or not chunks_b:
        return "Nothing to compare — one or both documents have no indexed content."
    content_a = "\n\n---\n\n".join(c["text"] for c in chunks_a)
    content_b = "\n\n---\n\n".join(c["text"] for c in chunks_b)
    prompt = COMPARISON_PROMPT_TEMPLATE.format(
        doc_a_name=doc_a_name, doc_b_name=doc_b_name, content_a=content_a, content_b=content_b,
    )
    response = generate_with_fallback(client, prompt)
    return _safe_response_text(response)


def summarize_document(client: genai.Client, chunks: list[dict]) -> str:
    """
    Generate a structured summary (Overview / Key Concepts / Important
    Definitions / Important Points / Conclusion) of the given chunks.

    Unlike generate_answer, this is NOT retrieval-scoped — it needs the
    FULL text of every chunk in the requested scope (a whole document, a
    page range, several documents combined), not just the top-K pieces
    most relevant to some query, since the point is to cover everything
    in scope rather than answer one specific thing.

    Grounded the same way generate_answer is (no outside knowledge, no
    invented details), via a prompt written for what a summary actually
    needs rather than reusing GROUNDING_RULES' question-answering shape —
    there's no single "question" here, and no natural "say you don't
    know" moment the way there is for Q&A.
    """
    if not chunks:
        return "Nothing to summarize — no indexed content in the selected scope."
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = SUMMARY_PROMPT_TEMPLATE.format(content=content)
    response = generate_with_fallback(client, prompt)
    return _safe_response_text(response)


DIFFICULTY_GUIDANCE = {
    "Easy": "straightforward recall of a single fact explicitly stated in the content",
    "Medium": "requires connecting two or more related facts from the content",
    "Hard": "requires deeper understanding, comparison, or applying a concept from the content",
}


def _parse_json_array(text: str) -> list[dict]:
    """
    Extract a JSON array from a model response that's supposed to be pure
    JSON but might arrive wrapped in a markdown code fence or with stray
    text around it, as models sometimes do despite instructions not to.
    Returns [] rather than raising if nothing parseable is found, so one
    formatting slip degrades to "nothing generated" instead of crashing
    the study-tools UI.
    """
    text = (text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\[.*\])\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1 and end > start:
            text = text[start:end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, ValueError):
        return []


def _parse_json_object(text: str) -> dict:
    """Same idea as _parse_json_array, for a reply that should be one JSON object ({...})."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        parsed = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# Response schemas for Gemini's structured output (JSON mode). They describe the shape each
# study tool expects, so the model is constrained to it rather than only asked for it.
class _MCQSchema(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    explanation: str


class _ShortAnswerSchema(BaseModel):
    question: str
    answer: str


class _FlashcardSchema(BaseModel):
    front: str
    back: str


class _TopicSchema(BaseModel):
    topic: str
    description: str


class _PracticeSetSchema(BaseModel):
    mcqs: list[_MCQSchema]
    short_answers: list[_ShortAnswerSchema]


def _generate_json(client: genai.Client, prompt: str, schema) -> str:
    """
    Generate with JSON mode on: response_mime_type="application/json" plus a response
    schema, so the reply is valid JSON of the right shape instead of free text that
    merely should be JSON. Without it, a chatty preamble such as "Here are [5] questions:"
    was enough to make parsing fail and the study tools show nothing.

    The reply is still parsed and validated by the callers: a schema guarantees the
    shape, not sensible content (an out-of-range correct_index, an empty question).
    """
    response = generate_with_fallback(
        client, prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema),
    )
    return response.text or ""


def _is_valid_mcq(item) -> bool:
    """Quiz-ready: a question, exactly 4 distinct non-empty options, an in-range correct_index."""
    if not isinstance(item, dict):
        return False
    question, options = item.get("question"), item.get("options")
    correct, explanation = item.get("correct_index"), item.get("explanation")
    return (
        isinstance(question, str) and bool(question.strip())
        and isinstance(options, list) and len(options) == 4
        and all(isinstance(o, str) and bool(o.strip()) for o in options)
        and len({o.strip().lower() for o in options}) == 4  # duplicate options make a question ambiguous
        and isinstance(correct, int) and not isinstance(correct, bool) and 0 <= correct < 4
        and isinstance(explanation, str)
    )


def _is_valid_pair(item, first: str, second: str) -> bool:
    """An item with two non-empty text fields: question/answer, front/back, topic/description."""
    return (
        isinstance(item, dict)
        and isinstance(item.get(first), str) and bool(item[first].strip())
        and isinstance(item.get(second), str) and bool(item[second].strip())
    )


def _valid_items(items, is_valid, count: int) -> list[dict]:
    """Drop malformed items (one would break the study UI) and cap the list at count."""
    if not isinstance(items, list):
        return []
    return [item for item in items if is_valid(item)][:count]


def _is_valid_short_answer(item) -> bool:
    return _is_valid_pair(item, "question", "answer")


MCQ_PROMPT_TEMPLATE = """Generate exactly {count} multiple-choice questions at {difficulty} \
difficulty ({difficulty_guidance}), using ONLY the information in the content below. Do not use \
outside knowledge or invent facts the content doesn't state.

Each question must have exactly 4 options, exactly one of which is correct.

Respond with ONLY a JSON array — no markdown code fence, no explanation outside the JSON — where \
each element has exactly this shape:
{{"question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}}

correct_index is the 0-based index into "options" of the correct answer. "explanation" should \
briefly say why that answer is correct, grounded in the content.

Content:
{content}

JSON array:"""


def generate_mcqs(client: genai.Client, chunks: list[dict], count: int = 5, difficulty: str = "Medium") -> list[dict]:
    """
    Multiple-choice questions grounded ONLY in the given chunks. Returns a
    list of {"question", "options" (exactly 4), "correct_index",
    "explanation"} dicts, validated: a malformed item from the model
    (wrong option count, an out-of-range correct_index, a missing field)
    is dropped rather than reaching the quiz UI and breaking it.
    """
    if not chunks:
        return []
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = MCQ_PROMPT_TEMPLATE.format(
        count=count, difficulty=difficulty,
        difficulty_guidance=DIFFICULTY_GUIDANCE.get(difficulty, ""), content=content,
    )
    items = _parse_json_array(_generate_json(client, prompt, list[_MCQSchema]))
    return _valid_items(items, _is_valid_mcq, count)


SHORT_ANSWER_PROMPT_TEMPLATE = """Generate exactly {count} short-answer study questions at \
{difficulty} difficulty ({difficulty_guidance}), using ONLY the information in the content below.

Respond with ONLY a JSON array — no markdown code fence, no explanation outside the JSON — where \
each element has exactly this shape:
{{"question": "...", "answer": "..."}}

"answer" should be a concise (1-3 sentence) correct answer, grounded in the content.

Content:
{content}

JSON array:"""


def generate_short_answer_questions(
    client: genai.Client, chunks: list[dict], count: int = 5, difficulty: str = "Medium"
) -> list[dict]:
    """Short-answer questions grounded ONLY in the given chunks. Returns [{"question", "answer"}]."""
    if not chunks:
        return []
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = SHORT_ANSWER_PROMPT_TEMPLATE.format(
        count=count, difficulty=difficulty,
        difficulty_guidance=DIFFICULTY_GUIDANCE.get(difficulty, ""), content=content,
    )
    items = _parse_json_array(_generate_json(client, prompt, list[_ShortAnswerSchema]))
    return _valid_items(items, _is_valid_short_answer, count)


PRACTICE_SET_PROMPT_TEMPLATE = """Create an exam-style practice set at {difficulty} difficulty \
({difficulty_guidance}), using ONLY the information in the content below. Do not use outside \
knowledge or invent facts the content doesn't state.

The practice set has two parts:
- "mcqs": exactly {mcq_count} multiple-choice questions. Each has exactly 4 distinct options, \
exactly one of which is correct. "correct_index" is the 0-based index of the correct option in \
"options", and "explanation" briefly says why that answer is correct, grounded in the content.
- "short_answers": exactly {short_count} short-answer questions, each with a concise \
(1-3 sentence) "answer" grounded in the content.

The two parts must test different points: never ask the same thing twice across them. Spread \
the questions across the whole content rather than clustering on one passage.

Content:
{content}"""


def generate_practice_set(
    client: genai.Client, chunks: list[dict], mcq_count: int = 5, short_count: int = 5,
    difficulty: str = "Medium",
) -> dict:
    """
    MCQs AND short-answer questions from the same content, in ONE call — a ready practice
    paper. Returns {"mcqs": [...], "short_answers": [...]}, each validated exactly like
    generate_mcqs / generate_short_answer_questions output.

    One combined request rather than calling those two separately: it costs a single API
    call on a rate-limited free tier, and because the model writes both parts together it
    can keep them from overlapping, where two independent calls would tend to pick the same
    most-salient facts for both.
    """
    if not chunks:
        return {"mcqs": [], "short_answers": []}
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = PRACTICE_SET_PROMPT_TEMPLATE.format(
        mcq_count=mcq_count, short_count=short_count, difficulty=difficulty,
        difficulty_guidance=DIFFICULTY_GUIDANCE.get(difficulty, ""), content=content,
    )
    data = _parse_json_object(_generate_json(client, prompt, _PracticeSetSchema))
    return {
        "mcqs": _valid_items(data.get("mcqs"), _is_valid_mcq, mcq_count),
        "short_answers": _valid_items(data.get("short_answers"), _is_valid_short_answer, short_count),
    }


FLASHCARD_PROMPT_TEMPLATE = """Generate exactly {count} flashcards at {difficulty} difficulty \
({difficulty_guidance}), using ONLY the information in the content below.

Respond with ONLY a JSON array — no markdown code fence, no explanation outside the JSON — where \
each element has exactly this shape:
{{"front": "...", "back": "..."}}

"front" should be a short prompt, term, or question; "back" should be the concise answer or \
definition, grounded in the content.

Content:
{content}

JSON array:"""


def generate_flashcards(
    client: genai.Client, chunks: list[dict], count: int = 10, difficulty: str = "Medium"
) -> list[dict]:
    """Flashcards grounded ONLY in the given chunks. Returns [{"front", "back"}]."""
    if not chunks:
        return []
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = FLASHCARD_PROMPT_TEMPLATE.format(
        count=count, difficulty=difficulty,
        difficulty_guidance=DIFFICULTY_GUIDANCE.get(difficulty, ""), content=content,
    )
    items = _parse_json_array(_generate_json(client, prompt, list[_FlashcardSchema]))
    return _valid_items(items, lambda item: _is_valid_pair(item, "front", "back"), count)


TOPICS_PROMPT_TEMPLATE = """Identify the {count} most important topics covered in the content \
below, using ONLY the information it contains.

Respond with ONLY a JSON array — no markdown code fence, no explanation outside the JSON — where \
each element has exactly this shape:
{{"topic": "...", "description": "..."}}

"description" should be one sentence on why this topic matters, grounded in the content.

Content:
{content}

JSON array:"""


def generate_important_topics(client: genai.Client, chunks: list[dict], count: int = 5) -> list[dict]:
    """
    The most important topics in the given chunks, grounded ONLY in them.
    Returns [{"topic", "description"}]. No difficulty parameter — a list
    of topics isn't naturally difficulty-scaled the way a question is.
    """
    if not chunks:
        return []
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = TOPICS_PROMPT_TEMPLATE.format(count=count, content=content)
    items = _parse_json_array(_generate_json(client, prompt, list[_TopicSchema]))
    return _valid_items(items, lambda item: _is_valid_pair(item, "topic", "description"), count)


REVISION_NOTES_PROMPT_TEMPLATE = """Write concise revision notes for the content below, using \
ONLY the information it contains — do not add outside knowledge or invent details it doesn't \
state. Format as markdown with short headings and bullet points, organised for quick review \
before an exam: dense and scannable, no filler sentences.

Content:
{content}

Revision notes:"""


def generate_revision_notes(client: genai.Client, chunks: list[dict]) -> str:
    """
    Free-form markdown revision notes grounded ONLY in the given chunks.
    No count or difficulty — like summarize_document, this is one cohesive
    document, not a list of discrete generated items.
    """
    if not chunks:
        return "Nothing to generate notes from — no indexed content in the selected scope."
    content = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = REVISION_NOTES_PROMPT_TEMPLATE.format(content=content)
    response = generate_with_fallback(client, prompt)
    return _safe_response_text(response)


def generate_answer(client: genai.Client, question: str, retrieved_chunks: list[str]) -> str:
    """
    Ask Gemini to answer using ONLY the retrieved context.

    This is Phase 7's hallucination control: a strict, numbered system
    prompt (no outside knowledge, no inference beyond what's stated, and
    one consistent refusal sentence — NO_EVIDENCE_MESSAGE — instead of an
    open-ended "I don't know" phrased differently every time, which both
    the UI and a future evaluation script can recognise reliably) plus one
    guarantee a prompt alone can't offer: if retrieval found nothing at
    all, we never even call the model — there is categorically nothing to
    answer from, so there's no question of whether it "chose" to be
    honest about that.

    Citing sources (the spec's other Phase 7 requirement) isn't handled
    here in the prompt text — it's handled a layer up, in the UI: every
    answer is shown next to the real passages it was generated from
    (Phase 3), so citation accuracy never depends on the model correctly
    describing its own sources in prose.
    """
    if not retrieved_chunks:
        return NO_EVIDENCE_MESSAGE

    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""{GROUNDING_RULES}

Passages:
{context}

Question: {question}

Answer:"""
    response = generate_with_fallback(client, prompt)
    return _safe_response_text(response)
