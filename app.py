import html
import os
from datetime import datetime

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google.genai import errors
from contextlib import contextmanager

from rag_utils import (
    get_client,
    get_page_count,
    hash_file,
    save_index_to_disk,
    load_index_from_disk,
    delete_persisted_index,
    TOP_K,
    MAX_CHUNKS,
    MAX_FILE_SIZE_MB,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RERANK_POOL_SIZE,
    EMBED_MODEL,
    GEN_MODEL,
)
from ingestion import (
    extract_text_from_pdf,
    ocr_available,
    ocr_empty_pages,
    chunk_document,
)
from retrieval import (
    embed_chunks,
    embed_query,
    build_index,
    filter_chunks_by_doc,
    hybrid_retrieve,
    rerank_with_llm,
    recent_history,
    condense_question,
)
from generation import (
    NO_EVIDENCE_MESSAGE,
    generate_answer,
    summarize_document,
    compare_documents,
    generate_mcqs,
    generate_short_answer_questions,
    generate_practice_set,
    generate_flashcards,
    generate_important_topics,
    generate_revision_notes,
)
from study_export import OPTION_LETTERS, download_name, document_to_markdown, study_result_to_markdown

load_dotenv()

st.set_page_config(
    page_title="RAG Notes Assistant",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="auto",
)

# ---------------------------------------------------------------------------
# Look and feel. Colours live in .streamlit/config.toml; this adds the parts a
# theme can't do: reading typography (Literata) and highlighter-marked sources.
# ---------------------------------------------------------------------------
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:wght@400;500;600&display=swap');

:root {
  --ink: #1C2321;
  --muted: #5B6661;
  --rule: #D5DAD3;
  --sage: #EFF1EC;
  --green: #1F5F4A;
  --mark: rgba(255, 228, 92, .5);
  --serif: 'Literata', Georgia, 'Times New Roman', serif;
}

[data-testid="stMainBlockContainer"], .block-container {
  max-width: 760px; padding-top: 2.4rem; padding-bottom: 6rem;
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
[data-testid="stSidebar"] { border-right: 1px solid var(--rule); }

.app-title {
  font-size: .85rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 .9rem;
}
.title {
  font-family: var(--serif); font-weight: 600; font-size: 2.05rem; line-height: 1.15;
  letter-spacing: -0.015em; color: var(--ink); margin: .2rem 0 .5rem;
}
.lede { font-size: 1.02rem; line-height: 1.6; color: var(--muted); max-width: 60ch; margin: 0 0 1.5rem; text-wrap: pretty; }

.side-label { font-size: .85rem; font-weight: 600; margin: .1rem 0 .45rem; }
.side-note { font-size: .85rem; line-height: 1.45; color: var(--muted); margin: .45rem 0 .7rem; }

.doc { border-bottom: 1px solid var(--rule); padding: 0 0 1rem; margin: 0 0 1.4rem; }
.doc .name { font-weight: 600; font-size: 1.02rem; overflow-wrap: anywhere; }
.doc .meta { color: var(--muted); font-size: .9rem; margin-top: .15rem; }

.hint { color: var(--muted); font-size: .95rem; margin: 0 0 1rem; }

/* answers read like a textbook; controls stay sans-serif */
[data-testid="stChatMessageAvatarUser"] { background-color: var(--muted) !important; }
[data-testid="stChatMessageAvatarAssistant"] { background-color: var(--green) !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--sage); }
[class*="st-key-answer"] p, [class*="st-key-answer"] li {
  font-family: var(--serif); font-size: 1.04rem; line-height: 1.75;
}

/* the signature element: sources marked like a highlighter on paper */
.src { margin: 0 0 1.1rem; }
.src-label { font-size: .82rem; font-weight: 600; color: var(--muted); margin-bottom: .2rem; }
.src-label .score { font-weight: 400; opacity: .75; }
.src p { font-family: var(--serif); font-size: .95rem; line-height: 1.85; margin: 0; }
.src mark {
  background: var(--mark); color: inherit; padding: .1em .04em; border-radius: 2px;
  -webkit-box-decoration-break: clone; box-decoration-break: clone;
}

.example { border-top: 1px solid var(--rule); padding-top: 1.3rem; }
.example .tag { font-size: .82rem; font-weight: 600; color: var(--muted); margin-bottom: .8rem; }
.example .q { font-weight: 600; margin: 0 0 .5rem; }
.example .a { font-family: var(--serif); font-size: 1.04rem; line-height: 1.75; margin: 0 0 1.1rem; }

/* empty state: three getting-started steps */
.steps { display: grid; gap: .85rem; margin: 0 0 2rem; }
.step { display: flex; gap: .8rem; align-items: flex-start; }
.step .n {
  flex: none; width: 1.65rem; height: 1.65rem; border-radius: 50%; margin-top: .05rem;
  background: var(--green); color: #fff; font-size: .82rem; font-weight: 600;
  display: flex; align-items: center; justify-content: center;
}
.step b { display: block; font-size: .98rem; color: var(--ink); }
.step .d { color: var(--muted); font-size: .92rem; line-height: 1.5; }

/* small step labels inside a tab ("1 · Choose the pages") */
.section-label {
  font-size: .78rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
  color: var(--muted); margin: 1.1rem 0 .35rem;
}

/* generated results: a header with a download button, then question cards */
.result-head { font-family: var(--serif); font-weight: 600; font-size: 1.4rem; color: var(--ink); margin: 0; }
.result-meta { color: var(--muted); font-size: .9rem; margin: .1rem 0 0; }
.part-head {
  display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
  border-bottom: 1px solid var(--rule); padding-bottom: .35rem; margin: 1.5rem 0 .2rem;
}
.part-head .t { font-weight: 600; font-size: 1rem; color: var(--ink); }
.part-head .c { color: var(--muted); font-size: .88rem; white-space: nowrap; }
.part-head .score { color: var(--green); font-weight: 600; font-size: .92rem; white-space: nowrap; }
.q { font-family: var(--serif); font-size: 1.05rem; line-height: 1.6; color: var(--ink); margin: 0 0 .25rem; }
.q .qn { color: var(--green); font-weight: 600; margin-right: .4rem; }
[class*="st-key-card_"] { background: #fff; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

EXAMPLE = (
    '<div class="example">'
    '<div class="tag">Example</div>'
    '<p class="q">What is a cache miss?</p>'
    '<p class="a">A cache miss happens when the processor asks for data that is not in the cache, '
    "so it has to be fetched from slower main memory.</p>"
    '<div class="src"><div class="src-label">\U0001F4C4 Computer Architecture.pdf \u2014 Page 42</div>'
    "<p><mark>When the requested word is not found in the cache, a miss occurs and the whole block "
    "containing it is read from main memory into the cache.</mark></p></div>"
    "</div>"
)

GETTING_STARTED = (
    '<div class="steps">'
    '<div class="step"><span class="n">1</span><div><b>Upload a PDF</b>'
    '<span class="d">Lecture notes, slides or a textbook — from the sidebar.</span></div></div>'
    '<div class="step"><span class="n">2</span><div><b>Pick the pages you are studying</b>'
    '<span class="d">Index just the chapter you need. It stays saved for next time.</span></div></div>'
    '<div class="step"><span class="n">3</span><div><b>Ask, summarize or practise</b>'
    '<span class="d">Chat here, or open Study Tools for MCQs and short questions with answers.'
    "</span></div></div>"
    "</div>"
)

SUGGESTED_QUESTIONS = [
    "What are the main topics covered?",
    "Explain the key ideas in simple words",
    "List the important definitions",
]

# Study Tools: internal key -> label shown on the picker. "practice" makes MCQs and short
# questions together in one go; the rest make one kind of material each.
STUDY_TOOLS = {
    "practice": "MCQs + Short Q&A",
    "mcq": "MCQs",
    "short": "Short Q&A",
    "flashcards": "Flashcards",
    "topics": "Important topics",
    "notes": "Revision notes",
}
QUESTION_TOOLS = ("practice", "mcq", "short", "flashcards")  # have a difficulty and an answer reveal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_cached_client():
    """
    Streamlit-cached wrapper around get_client(): the client is a
    stateless HTTP wrapper around the API key, safe to build once per
    server process and reuse everywhere, rather than constructing a new
    one at every one of this app's 5 separate call sites, every time.
    A missing-key ValueError isn't cached — it propagates normally, and
    the next call retries in case the user fixes .env without restarting.
    """
    return get_client()


def esc(text: str) -> str:
    """Collapse PDF line-wrap noise and escape the text for safe HTML."""
    return html.escape(" ".join(text.split()))


def _sanitize(message: str) -> str:
    """
    Strip the API key out of a message if it somehow appears in it, before
    it's ever shown to the user. Defense in depth: nothing about Gemini's
    SDK is known to echo the key back in an error, but this costs nothing
    and "never expose API secrets" shouldn't rest on that assumption.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    return message.replace(api_key, "[REDACTED]") if api_key and api_key in message else message


def api_error_message(e: errors.APIError) -> str:
    if e.code == 429:
        return (
            "Gemini's free-tier limit was reached (too many requests or tokens). Wait a minute and "
            "try again, or index fewer pages. If it keeps failing, today's quota may be used up; "
            "it resets at midnight Pacific time."
        )
    if e.code in (500, 503, 504):
        # For generation this is only reached once every backup model has failed too.
        return (
            "Gemini's servers are overloaded right now — the app already tried its backup "
            "models. This is on Google's side and usually clears within a few minutes; please "
            "try again shortly."
        )
    return _sanitize(f"Gemini API error {e.code}: {e.message}")


@contextmanager
def handle_api_errors():
    """
    Shared error handling for every place this app calls the Gemini API
    directly from the UI (Summarize, Study Tools, Compare — index_document
    and answer_question have their own variants, since they need to update
    a status widget or return a chat-message dict rather than call
    st.error directly). Used as `with handle_api_errors(): ...` around an
    API-calling block.

    Guarantees the user never sees a raw stack trace or the API key,
    whatever goes wrong: a missing key (ValueError), a Gemini API error
    (a friendly, sanitized message), or genuinely anything else — a
    network failure, a malformed response, an SDK-internal error this
    project hasn't specifically anticipated. That last, broad except is
    the actual point of Phase 15: known failure modes already had
    handlers; this is the guarantee that an UNKNOWN one still fails safely
    instead of crashing the app.
    """
    try:
        yield
    except ValueError as e:
        st.error(_sanitize(str(e)))
    except errors.APIError as e:
        st.error(api_error_message(e))
    except Exception as e:
        st.error(f"Something went wrong talking to Gemini: {_sanitize(str(e))}. Please try again.")


def passages_html(chunks: list[dict]) -> str:
    def score_badge(c):
        if "score" not in c:
            return ""
        return f' <span class="score">· relevance {c["score"]:.3f} ({c["matched_by"]})</span>'

    return "".join(
        f'<div class="src"><div class="src-label">📄 {esc(c["doc_name"])} — Page {c["page"]}'
        f'{score_badge(c)}</div><p><mark>{esc(c["text"])}</mark></p></div>'
        for c in chunks
    )


def render_message(i: int, m: dict):
    with st.chat_message(m["role"]):
        if m.get("error"):
            st.error(m["content"])
        elif m["role"] == "user":
            st.markdown(m["content"])
        else:
            if m.get("standalone_question"):
                st.caption(f"Understood as: \u201c{m['standalone_question']}\u201d")
            with st.container(key=f"answer_{i}"):
                st.markdown(m["content"])
            if m["content"].strip() == NO_EVIDENCE_MESSAGE:
                # The passages searched didn't answer it; listing them as "sources" would
                # suggest the reply came from them.
                st.caption("Try rephrasing, or index the pages that cover this topic.")
            elif m.get("sources"):
                with st.expander(f"Sources ({len(m['sources'])} passages)"):
                    st.markdown(passages_html(m["sources"]), unsafe_allow_html=True)


def render_scope_picker(key_prefix: str) -> tuple[list[dict], str]:
    """
    Shared document/page-range scope picker, used by both the Summarize
    and Study Tools tabs: pick one document (optionally narrowed to a page
    range) or, when more than one document is selected in the sidebar,
    all of them combined. Returns (chunks in that scope, a human-readable
    label) — or ([], "") if the current range is invalid (e.g. inverted),
    so the caller can disable its own action button accordingly.

    key_prefix keeps one tab's widget keys distinct from the other tab
    using this same picker — Streamlit widget keys must be unique app-wide.
    """
    doc_items = list(st.session_state.documents.items())
    option_labels = [doc["name"] for _, doc in doc_items]
    combined_label = f"All {len(st.session_state.selected_doc_ids)} selected documents (combined)"
    options = ([combined_label] if len(st.session_state.selected_doc_ids) > 1 else []) + option_labels

    choice = st.selectbox("Document", options, key=f"{key_prefix}_doc_choice")

    if choice == combined_label:
        scope_chunks = [c for c in st.session_state.chunks if c["doc_id"] in st.session_state.selected_doc_ids]
        return scope_chunks, combined_label

    doc_id, doc = next((d, doc) for d, doc in doc_items if doc["name"] == choice)
    col1, col2 = st.columns(2)
    start = col1.number_input(
        "From page", doc["start"], doc["end"], doc["start"], key=f"{key_prefix}_start_{doc_id}"
    )
    end = col2.number_input(
        "To page", doc["start"], doc["end"], doc["end"], key=f"{key_prefix}_end_{doc_id}"
    )
    if start > end:
        st.error("'From page' must be less than or equal to 'To page'.")
        return [], ""

    scope_chunks = [c for c in st.session_state.chunks if c["doc_id"] == doc_id and start <= c["page"] <= end]
    label = choice if (start, end) == (doc["start"], doc["end"]) else f"{choice}, pages {start}\u2013{end}"
    return scope_chunks, label


def render_result_header(title: str, meta: str, download_text: str, file_name: str, key: str):
    """A generated result's title and scope on the left, a Download (.md) button on the right."""
    head, download = st.columns([3, 1], vertical_alignment="bottom")
    head.markdown(
        f'<p class="result-head">{esc(title)}</p><p class="result-meta">{esc(meta)}</p>',
        unsafe_allow_html=True,
    )
    download.download_button(
        "Download", download_text, file_name=file_name, mime="text/markdown",
        icon=":material/download:", on_click="ignore", key=key,
    )


def generate_study_material(client, tool: str, chunks: list[dict], difficulty, count, mcq_count, short_count):
    """Run the Study Tools generator that was picked (`tool` is a STUDY_TOOLS key)."""
    if tool == "practice":
        return generate_practice_set(client, chunks, mcq_count, short_count, difficulty)
    if tool == "mcq":
        return generate_mcqs(client, chunks, count, difficulty)
    if tool == "short":
        return generate_short_answer_questions(client, chunks, count, difficulty)
    if tool == "flashcards":
        return generate_flashcards(client, chunks, count, difficulty)
    if tool == "topics":
        return generate_important_topics(client, chunks, count)
    return generate_revision_notes(client, chunks)


def question_html(number: int, text: str) -> str:
    return f'<p class="q"><span class="qn">Q{number}.</span>{esc(text)}</p>'


def render_mcqs(mcqs: list[dict], gen_id: int, show_answers: bool, title: str = "Multiple choice"):
    """
    One card per question, answered by picking an option, with feedback as soon as one is
    picked. The score goes in the section header through a placeholder, because it is only
    known after every question's radio has been read.
    """
    header = st.empty()
    answered = correct = 0
    for i, q in enumerate(mcqs, 1):
        with st.container(border=True, key=f"card_mcq_{gen_id}_{i}"):
            st.markdown(question_html(i, q["question"]), unsafe_allow_html=True)
            # Options are picked by index, so the check below can't be fooled by two
            # options that happen to read the same.
            picked = st.radio(
                "Your answer", range(len(q["options"])), index=None, key=f"mcq_{gen_id}_{i}",
                format_func=lambda j, q=q: f"{OPTION_LETTERS[j]}.  {q['options'][j]}",
                label_visibility="collapsed",
            )
            right = q["correct_index"]
            right_text = f"{OPTION_LETTERS[right]}. {q['options'][right].rstrip('.')}"
            if picked is not None:
                answered += 1
                if picked == right:
                    correct += 1
                    st.success(f"Correct! {q['explanation']}")
                else:
                    st.error(f"Not quite \u2014 the answer is **{right_text}**. {q['explanation']}")
            elif show_answers:
                st.info(f"Answer: **{right_text}**. {q['explanation']}")

    if answered:
        left = len(mcqs) - answered
        status = f"{correct} of {answered} correct" + (f" \u00b7 {left} left" if left else "")
        status_html = f'<span class="score">{status}</span>'
    else:
        status_html = f'<span class="c">{len(mcqs)} questions</span>'
    header.markdown(
        f'<div class="part-head"><span class="t">{title}</span>{status_html}</div>', unsafe_allow_html=True
    )


def render_short_answers(items: list[dict], gen_id: int, show_answers: bool, title: str = "Short questions"):
    st.markdown(
        f'<div class="part-head"><span class="t">{title}</span>'
        f'<span class="c">{len(items)} questions</span></div>',
        unsafe_allow_html=True,
    )
    for i, q in enumerate(items, 1):
        with st.container(border=True, key=f"card_short_{gen_id}_{i}"):
            st.markdown(question_html(i, q["question"]), unsafe_allow_html=True)
            if show_answers:
                st.markdown(f"**Answer:** {q['answer']}")
            else:
                with st.expander("Show answer"):
                    st.markdown(q["answer"])


def render_flashcards(cards: list[dict], gen_id: int, show_answers: bool):
    for i, card in enumerate(cards, 1):
        if show_answers:
            with st.container(border=True, key=f"card_flash_{gen_id}_{i}"):
                st.markdown(question_html(i, card["front"]), unsafe_allow_html=True)
                st.markdown(card["back"])
        else:
            with st.expander(f"Card {i}: {card['front']}"):
                st.markdown(card["back"])


def render_study_result(result: dict):
    """The last Study Tools result: header + Download, an answer-reveal switch, the material."""
    tool, data, gen_id = result["tool"], result["data"], result["gen_id"]
    meta = result["label"] + (f" \u00b7 {result['difficulty']}" if result.get("difficulty") else "")
    render_result_header(
        STUDY_TOOLS[tool], meta, study_result_to_markdown(result, STUDY_TOOLS[tool]),
        download_name(result["label"], tool), key=f"download_{gen_id}",
    )

    show_answers = False
    if tool in QUESTION_TOOLS:
        show_answers = st.toggle("Show all answers", key=f"show_all_{gen_id}")

    if tool == "practice":
        if data["mcqs"]:
            render_mcqs(data["mcqs"], gen_id, show_answers, "Part A \u00b7 Multiple choice")
        else:
            st.caption("The multiple-choice part came back empty this time \u2014 try generating again.")
        if data["short_answers"]:
            render_short_answers(data["short_answers"], gen_id, show_answers, "Part B \u00b7 Short questions")
        else:
            st.caption("The short-question part came back empty this time \u2014 try generating again.")
    elif tool == "mcq":
        render_mcqs(data, gen_id, show_answers)
    elif tool == "short":
        render_short_answers(data, gen_id, show_answers)
    elif tool == "flashcards":
        render_flashcards(data, gen_id, show_answers)
    elif tool == "topics":
        for t in data:
            st.markdown(f"**{t['topic']}** \u2014 {t['description']}")
    else:  # revision notes
        st.markdown(data)


def answer_question(question: str, top_k: int, use_reranking: bool = False) -> dict:
    """
    Run the RAG pipeline for one question and return a chat message dict.

    Follow-ups are first condensed into a standalone question using recent
    chat history (a controlled window — MAX_HISTORY_TURNS prior Q&A pairs,
    not the whole conversation), so "What are its advantages?" is resolved
    to something like "What are the advantages of TCP?" before it's ever
    embedded. That standalone question drives retrieval and the final
    answer, which is why generate_answer itself needed no changes at all.

    Retrieval is hybrid: semantic (FAISS) and keyword (BM25) rankings are
    fused via Reciprocal Rank Fusion, so an exact term an embedding might
    blur together with similar ones (an acronym, a name) is still found.
    If use_reranking is on, a wider candidate pool is pulled and an extra
    LLM call narrows and reorders it down to top_k — optional, since it
    costs an extra API call every question.

    Retrieval is scoped to the documents selected in the sidebar: if every
    indexed document is selected (the default), we search the global index
    as-is; otherwise we filter to just the selected documents' chunks and
    build a small temporary index over that subset, so an unselected
    document's content can never surface in an answer.
    """
    try:
        client = get_cached_client()
        history = recent_history(st.session_state.messages)
        standalone_question = condense_question(client, question, history)
        query_vector = embed_query(client, standalone_question)

        selected = st.session_state.selected_doc_ids
        if selected >= set(st.session_state.documents.keys()):
            index, chunks = st.session_state.index, st.session_state.chunks
        else:
            chunks, vectors = filter_chunks_by_doc(
                st.session_state.chunks, st.session_state.vectors, selected
            )
            index = build_index(vectors)

        pool_size = max(top_k, RERANK_POOL_SIZE) if use_reranking else top_k
        candidates = hybrid_retrieve(index, query_vector, chunks, standalone_question, k=pool_size)
        top_chunks = (
            rerank_with_llm(client, standalone_question, candidates, top_k)
            if use_reranking else candidates[:top_k]
        )
        answer = generate_answer(client, standalone_question, [c["text"] for c in top_chunks])
        reply = {"role": "assistant", "content": answer, "sources": top_chunks}
        if standalone_question.strip() != question.strip():
            reply["standalone_question"] = standalone_question
        return reply
    except ValueError as e:
        return {"role": "assistant", "content": _sanitize(str(e)), "error": True}
    except errors.APIError as e:
        return {"role": "assistant", "content": api_error_message(e), "error": True}
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"Something went wrong answering that: {_sanitize(str(e))}. Please try again.",
            "error": True,
        }


def index_document(
    uploaded_file, doc_id: str, total_pages: int, start_page: int, end_page: int,
    chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
):
    """
    Read the chosen pages of one PDF, embed them, and ADD it to the shared
    knowledge base — earlier documents are kept, not replaced.
    """
    with st.status(f"Indexing {uploaded_file.name}...", expanded=True) as status:
        try:
            client = get_cached_client()
            st.write(f"Reading pages {start_page}–{end_page}...")
            pages, empty_pages = extract_text_from_pdf(uploaded_file, start_page, end_page)

            ocr_ready = ocr_available()
            ocr_used_pages = []
            if empty_pages:
                if ocr_ready:
                    st.write(f"Running OCR on {len(empty_pages)} page(s) with no extractable text...")
                    recovered, empty_pages = ocr_empty_pages(uploaded_file, empty_pages)
                    if recovered:
                        pages = sorted(pages + recovered, key=lambda p: p["page"])
                        ocr_used_pages = [p["page"] for p in recovered]
                else:
                    st.caption(
                        "Tesseract isn't installed, so scanned pages can't be OCR'd here (see the "
                        "README) \u2014 they'll be skipped instead."
                    )

            if not pages:
                status.update(label="No text found on these pages", state="error")
                if ocr_ready:
                    st.error("These pages have no readable content, even after OCR. Try another range.")
                else:
                    st.error(
                        "These pages have no selectable text (they may be scanned images). OCR isn't "
                        "available on this machine \u2014 install Tesseract to enable it (see README) "
                        "\u2014 or try another range."
                    )
                return

            if empty_pages:
                pages_word = "page" if len(empty_pages) == 1 else "pages"
                after_ocr = " after OCR" if ocr_ready else ""
                st.warning(
                    f"{len(empty_pages)} {pages_word} still had no text{after_ocr} and will be "
                    f"skipped: page{'s' if len(empty_pages) > 1 else ''} {', '.join(map(str, empty_pages))}."
                )
            if ocr_used_pages:
                pages_word = "page" if len(ocr_used_pages) == 1 else "pages"
                st.write(f"Recovered text from {len(ocr_used_pages)} {pages_word} via OCR.")

            st.write("Chunking...")
            tagged = chunk_document(pages, doc_id, uploaded_file.name, chunk_size=chunk_size, overlap=overlap)
            if len(tagged) > MAX_CHUNKS:
                status.update(label="Too many pages selected", state="error")
                st.error(
                    f"Pages {start_page}–{end_page} make {len(tagged)} passages. The limit is {MAX_CHUNKS} "
                    "to stay within the free Gemini quota. Choose fewer pages."
                )
                return

            st.write(f"Embedding {len(tagged)} passages...")
            bar = st.progress(0.0)

            def show_progress(done, total, message):
                bar.progress(done / total, text=message or f"{done} of {total} passages embedded")

            vectors = embed_chunks(client, [c["text"] for c in tagged], progress_callback=show_progress)

            st.write("Adding to the search index...")
            if st.session_state.index is None:
                st.session_state.index = build_index(vectors)
                st.session_state.vectors = vectors
            else:
                st.session_state.index.add(vectors)
                st.session_state.vectors = np.concatenate([st.session_state.vectors, vectors])
            st.session_state.chunks.extend(tagged)

            st.session_state.documents[doc_id] = {
                "name": uploaded_file.name,
                "page_count": total_pages,
                "start": start_page,
                "end": end_page,
                "chunk_count": len(tagged),
                "empty_page_count": len(empty_pages),
                "ocr_page_count": len(ocr_used_pages),
                "indexed_at": datetime.now(),
            }
            st.session_state.selected_doc_ids.add(doc_id)
            try:
                save_index_to_disk(st.session_state.index, st.session_state.chunks, st.session_state.documents)
            except Exception as e:
                st.warning(f"Indexed successfully, but couldn't save to disk for next time: {e}")
            status.update(
                label=f"Indexed {len(tagged)} passages from {uploaded_file.name}",
                state="complete", expanded=False,
            )
            st.rerun()
        except ValueError as e:
            status.update(label="Indexing failed", state="error")
            st.error(_sanitize(str(e)))
        except errors.APIError as e:
            status.update(label="Indexing failed", state="error")
            st.error(api_error_message(e))
        except Exception as e:
            status.update(label="Indexing failed", state="error")
            st.error(f"Something went wrong while indexing: {_sanitize(str(e))}. Please try again.")


def remove_document(doc_id: str):
    """Drop one document's chunks/vectors from the knowledge base and rebuild the index."""
    keep_ids = set(st.session_state.documents.keys()) - {doc_id}
    if keep_ids:
        filtered_chunks, filtered_vectors = filter_chunks_by_doc(
            st.session_state.chunks, st.session_state.vectors, keep_ids
        )
        st.session_state.chunks = filtered_chunks
        st.session_state.vectors = filtered_vectors
        st.session_state.index = build_index(filtered_vectors)
    else:
        st.session_state.chunks = []
        st.session_state.vectors = None
        st.session_state.index = None
    del st.session_state.documents[doc_id]
    st.session_state.selected_doc_ids.discard(doc_id)
    st.session_state.messages = []

    try:
        if st.session_state.documents:
            save_index_to_disk(st.session_state.index, st.session_state.chunks, st.session_state.documents)
        else:
            delete_persisted_index()
    except Exception as e:
        st.warning(f"Removed, but couldn't update what's saved to disk: {e}")


if "index" not in st.session_state:
    # First run of this session: try to restore a previously persisted knowledge base
    # rather than starting empty, so a restart doesn't force re-indexing unchanged documents.
    restored_index, restored_chunks, restored_documents, restored_vectors = load_index_from_disk()
    st.session_state.index = restored_index
    st.session_state.chunks = restored_chunks
    st.session_state.vectors = restored_vectors
    st.session_state.documents = restored_documents
    st.session_state.selected_doc_ids = set(restored_documents.keys())  # restored docs start selected
    st.session_state.restored_count = len(restored_documents)  # fixed at load: later additions aren't "restored"

for key, default in {
    "messages": [],
    "last_summary": None,
    "last_study_result": None,
    "study_gen_counter": 0,
    "last_comparison": None,
}.items():
    st.session_state.setdefault(key, default)

# ---------------------------------------------------------------------------
# Sidebar: everything about the document
# ---------------------------------------------------------------------------
with st.sidebar:
    # Read before they're defined below (Settings renders later in the script) -
    # Streamlit keeps a keyed widget's last value in session_state across
    # reruns, so this reflects whatever the user last set, defaulting to the
    # constants on the very first run before the sliders exist at all.
    chunk_size_setting = st.session_state.get("chunk_size_setting", CHUNK_SIZE)
    chunk_overlap_setting = st.session_state.get("chunk_overlap_setting", CHUNK_OVERLAP)

    st.markdown('<div class="side-label">Add documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "PDF files", type="pdf", accept_multiple_files=True, label_visibility="collapsed"
    )

    if uploaded_files:
        for f in uploaded_files:
            file_hash = hash_file(f)
            if file_hash in st.session_state.documents:
                st.caption(f"✓ {f.name} — already indexed, skipped.")
                continue

            if f.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                st.error(f"{f.name} is over the {MAX_FILE_SIZE_MB} MB limit ({f.size // (1024*1024)} MB). Skipped.")
                continue

            try:
                total_pages = get_page_count(f)
            except Exception:
                st.error(f"Couldn't read {f.name}. It may be corrupted or password-protected.")
                continue

            if total_pages == 0:
                st.error(f"{f.name} has no pages — it may be empty or corrupted. Skipped.")
                continue

            with st.expander(f"📄 {f.name} — {total_pages} pages, not indexed yet", expanded=True):
                st.markdown(
                    '<div class="side-note">Choose the range to index '
                    "(PDF page numbers, not the numbers printed on the pages).</div>",
                    unsafe_allow_html=True,
                )
                col1, col2 = st.columns(2)
                start_page = col1.number_input("From page", 1, total_pages, 1, key=f"start_{file_hash}")
                end_page = col2.number_input(
                    "To page", 1, total_pages, min(total_pages, 30), key=f"end_{file_hash}"
                )
                if start_page > end_page:
                    st.error("'From page' must be less than or equal to 'To page'.")
                elif st.button(
                    "Index this document", type="primary", width="stretch", key=f"index_{file_hash}"
                ):
                    index_document(
                        f, file_hash, total_pages, start_page, end_page,
                        chunk_size=chunk_size_setting, overlap=chunk_overlap_setting,
                    )

    st.divider()
    st.markdown('<div class="side-label">Document manager</div>', unsafe_allow_html=True)
    if st.session_state.get("restored_count") and st.session_state.documents:
        st.caption(f"\U0001F4C2 Restored {st.session_state.restored_count} document(s) from your last session.")

    if not st.session_state.documents:
        st.markdown('<p class="side-note">No documents indexed yet.</p>', unsafe_allow_html=True)
    else:
        for doc_id, doc in st.session_state.documents.items():
            dcol1, dcol2 = st.columns([5, 1])
            extras = []
            if doc.get("ocr_page_count"):
                extras.append(f'{doc["ocr_page_count"]} page(s) via OCR')
            if doc.get("empty_page_count"):
                extras.append(f'{doc["empty_page_count"]} page(s) skipped (no text)')
            extra_str = (" &middot; " + " &middot; ".join(extras)) if extras else ""
            dcol1.markdown(
                f'<div class="doc"><div class="name">{html.escape(doc["name"])}</div>'
                f'<div class="meta">{doc["page_count"]} pages (indexed {doc["start"]}\u2013{doc["end"]}) '
                f'&middot; {doc["chunk_count"]} passages &middot; added '
                f'{doc["indexed_at"].strftime("%H:%M")}{extra_str}</div></div>',
                unsafe_allow_html=True,
            )
            if dcol2.button("✕", key=f"remove_{doc_id}", help=f"Remove {doc['name']}"):
                remove_document(doc_id)
                st.rerun()

        doc_options = {d_id: d["name"] for d_id, d in st.session_state.documents.items()}
        default_selection = (
            [d for d in st.session_state.selected_doc_ids if d in doc_options] or list(doc_options.keys())
        )
        chosen = st.multiselect(
            "Use these documents for answers",
            options=list(doc_options.keys()),
            default=default_selection,
            format_func=lambda d: doc_options[d],
        )
        st.session_state.selected_doc_ids = set(chosen)

        total_chunks = sum(d["chunk_count"] for d in st.session_state.documents.values())
        st.caption(f"{len(st.session_state.documents)} document(s), {total_chunks} passages total.")

    st.divider()
    with st.expander("Settings"):
        top_k = st.slider(
            "Passages per answer", 1, 8, TOP_K,
            help="How many of the closest passages (Top-K) are sent to Gemini as context.",
        )
        st.slider(
            "Chunk size (characters)", 200, 1500, CHUNK_SIZE, step=50, key="chunk_size_setting",
            help="How large a passage is when a document is indexed. Applies to documents you "
            "index from now on — not ones already indexed.",
        )
        st.slider(
            "Chunk overlap (characters)", 0, 300, CHUNK_OVERLAP, step=10, key="chunk_overlap_setting",
            help="How much neighbouring passages repeat, so an idea split across a boundary keeps "
            "context on both sides.",
        )
        use_reranking = st.checkbox(
            "Use LLM reranking", value=False,
            help="After hybrid retrieval, ask Gemini to re-pick and reorder the most relevant "
            "passages from a wider pool. Usually improves results, but costs one extra API call "
            "per question — off by default to stay within the free-tier quota.",
        )
    if st.button("Clear chat", width="stretch", key="clear_btn"):
        st.session_state.messages = []
    with st.expander("How it works"):
        st.markdown(
            f"Your pages are split into short passages and turned into embeddings (`{EMBED_MODEL}`). "
            "When you ask a question, passages are found two ways — semantic similarity (a FAISS "
            "index) and keyword overlap (BM25) — and fused into one ranking, so an exact term an "
            "embedding might blur together with similar ones still gets found. "
            f"`{GEN_MODEL}` (or a backup model when it's busy) then answers using only those "
            "passages, under a strict instruction not to "
            "use outside knowledge or guess — if nothing relevant was retrieved, you get a clear "
            "\u201ccouldn't find this\u201d message instead of a confident-sounding guess. Follow-up "
            "questions are first rewritten using your last few exchanges, so words like \u201cit\u201d "
            "or \u201cthat\u201d resolve to whatever you were just discussing."
        )
    if st.get_option("theme.primaryColor") != "#1F5F4A":
        st.caption("Theme not loaded: add .streamlit/config.toml (see README).")

# ---------------------------------------------------------------------------
# Main column
# ---------------------------------------------------------------------------
st.markdown('<div class="app-title">\U0001F4D6 RAG Notes Assistant</div>', unsafe_allow_html=True)

has_docs = bool(st.session_state.documents)
tab_chat, tab_summarize, tab_study, tab_compare = st.tabs(["Chat", "Summarize", "Study Tools", "Compare"])

with tab_chat:
    st.markdown(
        '<div class="title" role="heading" aria-level="1">Chat with your notes</div>'
        '<p class="lede">Ask questions about the PDFs you have added. Every answer shows the exact '
        "passages and page numbers it came from.</p>",
        unsafe_allow_html=True,
    )

    ready = st.session_state.index is not None and bool(st.session_state.selected_doc_ids)

    if ready:
        n_selected = len(st.session_state.selected_doc_ids)
        n_total = len(st.session_state.documents)
        scope = "all documents" if n_selected == n_total else f"{n_selected} of {n_total} documents"
        hint = f"Asking across {scope}."
        if not st.session_state.messages:
            hint += " Ask something specific — answers come from the closest few passages, not the whole PDF."
        st.markdown(f'<p class="hint">{hint}</p>', unsafe_allow_html=True)
    elif has_docs:
        st.markdown(
            '<p class="hint">Select at least one document in the sidebar to start asking.</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(GETTING_STARTED + EXAMPLE, unsafe_allow_html=True)

    # The conversation lives in a container created BEFORE the chat input, so a new question
    # and its answer land above the input box. Inside a tab, st.chat_input renders inline
    # where it's called instead of pinned to the bottom, so anything written after it would
    # otherwise appear below the box.
    thread = st.container()
    with thread:
        for i, message in enumerate(st.session_state.messages):
            render_message(i, message)

    suggestion = None
    if ready and not st.session_state.messages:
        suggestion = st.pills("Try asking", SUGGESTED_QUESTIONS, key="chat_suggestion")

    prompt = st.chat_input(
        "Ask about your documents" if ready
        else ("Select a document in the sidebar" if has_docs else "Index a document to start asking"),
        disabled=not ready,
    )
    question = prompt or suggestion

    if question and ready:
        n = len(st.session_state.messages)
        user_message = {"role": "user", "content": question}
        st.session_state.messages.append(user_message)
        with thread:
            render_message(n, user_message)
            with st.chat_message("assistant"), st.spinner("Searching your pages..."):
                reply = answer_question(question, top_k, use_reranking)
        st.session_state.messages.append(reply)
        st.rerun()  # redraw from history: shows the reply in place and drops the suggestions

with tab_summarize:
    st.markdown(
        '<div class="title" role="heading" aria-level="1">Summarize</div>'
        '<p class="lede">A structured summary — overview, key concepts, definitions, important '
        "points and a conclusion — of a whole document, a page range, or several documents "
        "together.</p>",
        unsafe_allow_html=True,
    )

    if not has_docs:
        st.markdown(
            '<p class="hint">Index a document in the sidebar first.</p>', unsafe_allow_html=True
        )
    else:
        scope_chunks, scope_label = render_scope_picker("sum")

        if st.button("Generate summary", type="primary", disabled=not scope_label):
            if not scope_chunks:
                st.warning("No indexed content in this range.")
            else:
                with st.spinner(f"Summarizing {scope_label}..."), handle_api_errors():
                    client = get_cached_client()
                    st.session_state.last_summary = {
                        "label": scope_label, "text": summarize_document(client, scope_chunks)
                    }

        summary = st.session_state.get("last_summary")
        if summary:
            st.divider()
            render_result_header(
                "Summary", summary["label"],
                document_to_markdown("Summary", summary["label"], summary["text"]),
                download_name(summary["label"], "summary"), key="download_summary",
            )
            st.markdown(summary["text"])

with tab_study:
    st.markdown(
        '<div class="title" role="heading" aria-level="1">Study Tools</div>'
        '<p class="lede">Practise from your own pages: MCQs and short questions with answers, '
        "flashcards, key topics or revision notes \u2014 made only from what your PDF says.</p>",
        unsafe_allow_html=True,
    )

    if not has_docs:
        st.markdown(
            '<p class="hint">Index a document in the sidebar first.</p>', unsafe_allow_html=True
        )
    else:
        st.markdown('<div class="section-label">1 \u00b7 Choose the pages</div>', unsafe_allow_html=True)
        study_scope_chunks, study_scope_label = render_scope_picker("study")

        st.markdown('<div class="section-label">2 \u00b7 Choose what to make</div>', unsafe_allow_html=True)
        tool = st.pills(
            "What to make", list(STUDY_TOOLS), format_func=STUDY_TOOLS.get, default="practice",
            required=True, key="study_tool", label_visibility="collapsed",
        ) or "practice"

        difficulty = count = mcq_count = short_count = None
        if tool in QUESTION_TOOLS:
            difficulty = st.segmented_control(
                "Difficulty", ["Easy", "Medium", "Hard"], default="Medium", required=True,
                key="study_difficulty",
            ) or "Medium"
        if tool == "practice":
            col1, col2 = st.columns(2)
            mcq_count = col1.slider("Number of MCQs", 1, 15, 5, key="study_mcq_count")
            short_count = col2.slider("Number of short questions", 1, 15, 5, key="study_short_count")
        elif tool in ("mcq", "short"):
            count = st.slider("Number of questions", 1, 15, 5, key=f"study_count_{tool}")
        elif tool == "flashcards":
            count = st.slider("Number of cards", 1, 20, 10, key="study_count_flashcards")
        elif tool == "topics":
            count = st.slider("Number of topics", 3, 10, 5, key="study_count_topics")

        if st.button(f"Generate {STUDY_TOOLS[tool]}", type="primary", disabled=not study_scope_label):
            if not study_scope_chunks:
                st.warning("No indexed content in this range.")
            else:
                with st.spinner(f"Writing {STUDY_TOOLS[tool]} for {study_scope_label}..."), handle_api_errors():
                    data = generate_study_material(
                        get_cached_client(), tool, study_scope_chunks, difficulty, count, mcq_count, short_count
                    )
                    nothing = not (data["mcqs"] or data["short_answers"]) if tool == "practice" else not data
                    if nothing:
                        st.warning("Nothing usable came back from the model \u2014 try generating again.")
                    else:
                        gen_id = st.session_state.study_gen_counter + 1
                        st.session_state.study_gen_counter = gen_id
                        st.session_state.last_study_result = {
                            "tool": tool, "label": study_scope_label, "difficulty": difficulty,
                            "data": data, "gen_id": gen_id,
                        }

        result = st.session_state.get("last_study_result")
        if result and result.get("tool") in STUDY_TOOLS:  # skips a result kept from an older version
            st.divider()
            render_study_result(result)

with tab_compare:
    st.markdown(
        '<div class="title" role="heading" aria-level="1">Compare</div>'
        '<p class="lede">Common topics, what\u2019s unique to each, and where two documents '
        "differ \u2014 based only on what they actually say.</p>",
        unsafe_allow_html=True,
    )

    if len(st.session_state.documents) < 2:
        st.markdown(
            '<p class="hint">Index at least 2 documents to compare them.</p>', unsafe_allow_html=True
        )
    else:
        doc_items = list(st.session_state.documents.items())
        names = [doc["name"] for _, doc in doc_items]
        col1, col2 = st.columns(2)
        doc_a_name = col1.selectbox("Document A", names, index=0, key="cmp_a")
        doc_b_name = col2.selectbox("Document B", names, index=1, key="cmp_b")

        same_doc = doc_a_name == doc_b_name
        if same_doc:
            st.error("Pick two different documents to compare.")

        if st.button("Compare", type="primary", disabled=same_doc):
            doc_a_id = next(d for d, doc in doc_items if doc["name"] == doc_a_name)
            doc_b_id = next(d for d, doc in doc_items if doc["name"] == doc_b_name)
            chunks_a = [c for c in st.session_state.chunks if c["doc_id"] == doc_a_id]
            chunks_b = [c for c in st.session_state.chunks if c["doc_id"] == doc_b_id]
            with st.spinner(f"Comparing {doc_a_name} and {doc_b_name}..."), handle_api_errors():
                client = get_cached_client()
                st.session_state.last_comparison = {
                    "label": f"{doc_a_name} vs {doc_b_name}",
                    "text": compare_documents(client, chunks_a, doc_a_name, chunks_b, doc_b_name),
                }

        comparison = st.session_state.get("last_comparison")
        if comparison:
            st.divider()
            render_result_header(
                "Comparison", comparison["label"],
                document_to_markdown("Comparison", comparison["label"], comparison["text"]),
                download_name(comparison["label"], "comparison"), key="download_comparison",
            )
            st.markdown(comparison["text"])