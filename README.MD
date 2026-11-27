# RAG Notes Assistant

An AI document and study assistant: upload PDFs, ask grounded questions
with real page citations, generate summaries and study materials, compare
documents, and measure retrieval quality with an actual evaluation script
— not just a chat-with-your-PDF demo.

Built incrementally, phase by phase, on top of a deliberately simple
starting point (PDF → chunk → embed → FAISS → Gemini → answer). Every
phase added one real capability and kept the whole thing runnable.

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [RAG pipeline](#rag-pipeline)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Environment variables](#environment-variables)
- [How to run](#how-to-run)
- [How RAG works](#how-rag-works)
- [Retrieval approach](#retrieval-approach)
- [Evaluation](#evaluation)
- [Example usage](#example-usage)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Things to be ready to explain in an interview](#things-to-be-ready-to-explain-in-an-interview)
- [License](#license)

## Features

**Documents**
- Upload and index multiple PDFs into one shared knowledge base
- Content-hash duplicate detection — re-uploading the same file (even
  renamed) is recognised and skipped, no wasted embedding calls
- Per-document metadata: page count, passage count, indexed page range,
  OCR usage, when it was added
- Remove a document from the knowledge base; select any subset of your
  indexed documents to scope chat, summaries, or study tools to
- Persisted to disk (FAISS index + metadata) — restart the app and your
  documents are still there, nothing needs re-indexing

**Chat**
- Grounded Q&A with page-aware citations (`filename — Page N`) shown
  under every answer, next to the exact passage it came from
- Conversational memory: follow-up questions ("What are its advantages?")
  are rewritten into standalone questions using recent chat history
  before retrieval, so pronouns resolve correctly — with a controlled
  context window (last 3 exchanges), not the whole conversation
- Hybrid retrieval: semantic (FAISS) and keyword (BM25) search, fused by
  Reciprocal Rank Fusion, so exact terms an embedding might blur together
  (acronyms, names) are still found
- Optional LLM reranking of a wider candidate pool — off by default
  (it's an extra API call)
- Hallucination control: a strict grounding prompt (no outside knowledge,
  no invented facts) plus a hard guarantee that the model is never even
  called if retrieval found nothing relevant — you get a clear
  "couldn't find this" message instead of a guess
- Relevance scores and which retrieval method found each source, shown
  alongside citations

**Document tools**
- **Summarize** — a whole document, a page range within one, or several
  documents combined, structured as Overview / Key Concepts / Important
  Definitions / Important Points / Conclusion
- **Study Tools** — a one-click **practice set: MCQs + short questions
  with answers** from the same pages (both parts are written in one go,
  so they don't repeat each other), with a live score, a "Show all
  answers" switch, and a downloadable answer key. MCQs, short Q&A,
  flashcards, important topics, and revision notes are also available on
  their own, with difficulty and count controls where they apply — all
  grounded only in the selected pages
- **Compare** — common topics, topics unique to each document, important
  differences, and a summary, for any two indexed documents
- **Download** — practice sets, summaries, and comparisons export as
  Markdown (questions first, answer key at the end), ready to print

**Reliability & ops**
- OCR for scanned/image-based PDFs (Tesseract), only run on pages that
  actually need it, with usage clearly shown
- A real evaluation script (`evaluation/evaluate_rag.py`) computing Hit
  Rate@K, Recall@K, and Precision@K — see [Evaluation](#evaluation) for
  real numbers this script actually produced
- Error handling for a missing key, rate limits, network failures,
  corrupted PDFs, empty PDFs, oversized files, malformed API responses,
  and a corrupted persisted index — with a guarantee that no code path
  shows a raw stack trace or leaks the API key
- Model fallback when Gemini is busy: if the generation model answers
  503/500/504 (overloaded), 429 (out of quota) or 404 (retired), the
  request moves straight on to the next model in `GEN_FALLBACK_MODELS`,
  and the failed model is tried last for the next 2 minutes, so an
  outage doesn't slow every request down. Embeddings, which can't switch
  models, wait and retry instead (2–16s for overload, 60s for a quota)
- Study tools ask Gemini for JSON with a response schema (JSON mode), and
  every generated item is still validated — e.g. exactly 4 distinct
  options and an in-range answer — before it reaches the quiz UI
- Performance: batched + cached embeddings, cached tokenization, a
  cached Gemini client, controlled conversation context

## Screenshots

_Add screenshots here once you've run the app locally — a Chat tab
exchange with citations expanded, the Document Manager, an MCQ with
feedback showing, and the Compare tab are good ones to capture. (Written
here, not filled in: this project was built and tested through a
sandboxed CLI environment without a way to actually render the Streamlit
UI and take a screenshot — see [Limitations](#limitations).)_

## Architecture

```
PDF upload
   │
   ▼
┌─────────────┐      ┌──────────────┐      ┌───────────────┐
│ ingestion.py│ ───► │ retrieval.py │ ───► │ generation.py │
│ extract, OCR,│      │ embed, index,│      │ answer,       │
│ chunk        │      │ search, rerank│     │ summarize,    │
│              │      │              │      │ compare, study│
└─────────────┘      └──────────────┘      └───────────────┘
        ▲                     ▲                     ▲
        └─────────────────────┴─────────────────────┘
                     rag_utils.py (shared)
              constants · Gemini client · persistence
                              ▲
                              │
                           app.py
                  (Streamlit UI, session state,
                   orchestrates the three stages)
```

The pipeline is split into three stage-specific modules plus one shared
core, not because a toy project needs enterprise layering, but because
`rag_utils.py` genuinely grew past the point of being "logically
separated" — by the time OCR, hybrid retrieval, and five different
generation functions were all in one file, it was over 1,100 lines
covering clearly distinct concerns. `get_client` and persistence don't
belong to any one pipeline stage (every stage needs a client; persistence
touches all of their output), so they stay in `rag_utils.py` as shared
infrastructure rather than being duplicated into whichever module
happened to need them first.

`app.py` never talks to Gemini directly — it calls into `ingestion` /
`retrieval` / `generation` and manages Streamlit session state and the UI.

## RAG pipeline

```
PDF
 │
 ▼
Text extraction (per page, pypdf)
 │
 ├─ page has text ──────────────────┐
 │                                  ▼
 └─ page has no text ──► OCR ──► extracted text
                      (if Tesseract available,
                       only for empty pages)
                                    │
                                    ▼
                    Chunking (paragraph + sentence aware,
                    headings merged into following text)
                                    │
                                    ▼
                    Tagging (document, page, chunk ID)
                                    │
                                    ▼
                    Embedding (Gemini, batched, rate-limit retried)
                                    │
                                    ▼
                    FAISS index  ◄──────────── persisted to disk
                                    │
     ═══════════════ indexing ══════╪══════════ querying ═══════════════
                                    │
Question ──► Query condensation ──►│
          (rewrite follow-ups      │
           into standalone         │
           questions using         │
           recent chat history)    │
                                    ▼
                    Semantic (FAISS) + keyword (BM25) retrieval
                                    │
                                    ▼
                    Candidate chunks, fused by Reciprocal Rank Fusion
                                    │
                                    ▼
                    Optional LLM reranking (off by default)
                                    │
                                    ▼
                    Top-K relevant chunks
                                    │
                                    ▼
                    Gemini, under a strict grounding prompt
                                    │
                                    ▼
                    Grounded answer + citations (filename, real page number)
```

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| UI | Streamlit | Fast to build a real multi-tab app in pure Python, no separate frontend |
| LLM + embeddings | Google Gemini (`google-genai`) | `gemini-embedding-001` for embeddings, `gemini-flash-lite-latest` for generation with `gemini-flash-latest` and pinned 3.5 models as automatic backups — a free tier exists, good enough quality for this scale |
| Vector search | FAISS (`faiss-cpu`), `IndexFlatL2` | Exact search; this app's scale (hundreds of chunks) doesn't need approximate indexes, but FAISS is the same library production systems scale up with |
| Keyword search | Hand-implemented BM25 (`numpy` + stdlib) | The corpus is small (capped by `MAX_CHUNKS`), so a real search engine isn't needed — implementing the formula directly is simpler *and* more demonstrable than a dependency |
| PDF parsing | `pypdf` | Pure Python, no system dependency, good enough text extraction |
| OCR | `pytesseract` + `pypdfium2` | Tesseract via a thin Python wrapper, pages rasterized by `pypdfium2`; Tesseract itself is a separate system install (see [Installation](#installation)) |
| Persistence | FAISS's native serialization + JSON | No database needed at this scale; vectors are reconstructed from the loaded index rather than kept as a second, driftable copy |

## Project structure

```
rag_notes_assistant/
├── app.py                    # Streamlit UI, session state, orchestration
├── rag_utils.py               # shared constants, Gemini client, persistence
├── ingestion.py                # PDF extraction, OCR, chunking
├── retrieval.py                 # embedding, FAISS, hybrid search, reranking
├── generation.py                 # answers, summaries, comparisons, study tools
├── study_export.py               # Markdown export behind the Download buttons
├── evaluation/
│   ├── evaluate_rag.py           # retrieval + answer-quality evaluation script
│   ├── sample_document.pdf       # bundled sample (networking topics)
│   └── sample_eval_set.json      # bundled sample evaluation questions
├── .streamlit/
│   └── config.toml                # theme — must stay inside .streamlit/ to auto-load
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

`data/` and `indexes/` are created automatically the first time you index
a document (persisted FAISS index + metadata) — they're gitignored, not
checked in.

This isn't the exact structure originally sketched for this project
(which also proposed splitting evaluation data differently); it's the
shape the actual codebase grew into, adapted rather than forced.

## Installation

1. **Get a free Gemini API key** — go to https://aistudio.google.com/app/apikey,
   sign in with any Google account, and create a key. No credit card needed.
2. **Create a virtual environment** (recommended):
   ```
   python -m venv venv
   source venv/bin/activate      # on Windows: venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```
   pip install -r requirements.txt
   ```
4. **Install Tesseract** (for OCR on scanned PDFs — optional, but the app
   works better with it): `pytesseract` in requirements.txt is just a thin
   Python wrapper, not the OCR engine itself, so Tesseract has to be
   installed separately as a system program:
   - macOS: `brew install tesseract`
   - Ubuntu/Debian: `sudo apt install tesseract-ocr`
   - Windows: installer at https://github.com/UB-Mannheim/tesseract/wiki

   Without it, normal (non-scanned) PDFs are unaffected — only scanned
   pages are skipped instead of OCR'd, with a clear message either way.
5. **Add your API key** — see [Environment variables](#environment-variables).

## Environment variables

Copy `.env.example` to a new file named `.env` in the project root, and
set:

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Your Gemini API key from AI Studio. Never commit this file — `.env` is gitignored, and only `.env.example` (a placeholder) is tracked. |

The app and `evaluate_rag.py` both load `.env` themselves; you don't need
to export the variable manually in your shell.

## How to run

```
streamlit run app.py
```

Opens the app in your browser at `localhost:8501`. Upload a PDF in the
sidebar, choose a page range, index it, and use the Chat / Summarize /
Study Tools / Compare tabs.

To run the evaluation script:
```
python evaluation/evaluate_rag.py
```
See [Evaluation](#evaluation) for what it does with and without an API key.

## How RAG works

Retrieval-Augmented Generation answers questions by giving an LLM
relevant source text as context, rather than relying only on what it
memorized during training. This matters for two reasons: the LLM's
training data goes stale, and it can't know about documents it's never
seen — your own PDFs, in this case. RAG fixes both by *retrieving* the
most relevant pieces of your documents first, then asking the LLM to
*generate* an answer grounded in that retrieved text.

Two phases, run at different times:

**Indexing** (`ingestion.py` + `retrieval.py`, runs once per document):
the PDF's text is pulled out per page — OCR'd first if a page has no
extractable text — and split into overlapping chunks
(`ingestion.chunk_document`). Each chunk is turned into a numeric
embedding (`retrieval.embed_chunks`), and all the embeddings go into a
FAISS index (`retrieval.build_index`) — a searchable store of vectors,
persisted to disk.

**Query** (runs every time you ask a question): a follow-up question is
first rewritten into a standalone one using recent chat history
(`retrieval.condense_question`), then embedded too
(`retrieval.embed_query`). Hybrid search finds the closest chunks
(`retrieval.hybrid_retrieve`), and those chunks plus your question are
sent to Gemini (`generation.generate_answer`), which is told explicitly
to answer only from that context — never its own training data, never a
guess.

## Retrieval approach

Retrieval here is hybrid, not pure semantic search, because the two
methods fail differently:

- **Semantic search** (FAISS over Gemini embeddings) finds passages that
  mean something similar to the question, even with completely different
  words — good for conceptual questions, weaker on exact terms an
  embedding can blur together with similar ones (an acronym, a product
  name, a specific number).
- **Keyword search** (BM25, implemented from the standard formula — see
  `retrieval.bm25_scores`) finds exact term matches reliably, weighted by
  how rare and how frequent each term is — good for precise lookups, no
  sense of meaning or synonyms at all.

The two rankings are combined with **Reciprocal Rank Fusion**: each
chunk's score is based on its *rank position* in each method's results
(`1 / (60 + rank)`, summed across methods it appears in), not the raw
scores directly — FAISS distances and BM25 scores live on completely
different, incomparable scales, so fusing by rank avoids needing to
normalize them against each other. A chunk ranked highly by either method
gets a real boost; one ranked highly by both rises to the top.

An optional reranking stage (`retrieval.rerank_with_llm`) asks Gemini
itself to re-pick and reorder the most relevant passages from a wider
candidate pool — useful when a candidate is a close embedding match
without actually answering the question. It's opt-in (a Settings
checkbox), since it costs an extra API call per question.

## Evaluation

`evaluation/evaluate_rag.py` computes Hit Rate@K, Recall@K, and
Precision@K against a small question set with known expected
pages — some questions deliberately span more than one expected page, so
Recall@K and Hit Rate@K measure genuinely different things (did retrieval
find *something* relevant, vs. did it find *everything* relevant).

Run with no arguments and it evaluates the bundled sample
(`sample_document.pdf`, a 5-page networking reference, and
`sample_eval_set.json`, 8 questions against it — including one
deliberately unanswerable question, to also check hallucination control
end-to-end). Point `--pdf` and `--dataset` at your own material to
evaluate your own documents.

**Real output, from an actual run of this exact script** (keyword/BM25
retrieval needs no API key, so this runs anywhere):

```
Retrieval Evaluation — keyword (BM25)
============================================================
Questions:     7   (+1 out-of-scope question excluded)
Top-K:         2
Hit Rate@2:   100.0%
Recall@2:     85.7%
Precision@2:  50.0%
```

Semantic retrieval, hybrid retrieval, and answer-quality scoring all need
a live Gemini call, so they're not reproduced here — running the script
yourself with a real `GEMINI_API_KEY` set produces those sections too, for
real, against your own data.

## Example usage

```
You: What is TCP?

Assistant: TCP is a connection-oriented transport-layer protocol. Before
any data is exchanged, the two hosts perform a three-way handshake, and
TCP guarantees reliable, ordered delivery of a byte stream using
acknowledgements and retransmission of lost segments.

Sources (1 passage)
📄 sample_document.pdf — Page 1 · relevance 0.031 (semantic + keyword)
```

(Exact wording will vary — this shows the real citation format and
retrieval-method labelling, not a captured transcript.)

A follow-up like "What are its advantages?" gets a small caption —
*Understood as: "What are the advantages of TCP?"* — showing how the
pronoun was resolved before retrieval ran.

## Limitations

- **Heading detection is a heuristic.** Plain extracted PDF text has no
  font/bold/size metadata, so a "likely heading" is guessed from short,
  punctuation-free lines — reasonably reliable, not foolproof.
- **Sentence splitting is regex-based**, not a real NLP model; unusual
  punctuation can occasionally produce an odd split.
- **BM25 has no stemming** — "protocol" and "protocols" are different
  terms to it.
- **No automatic chapter/section detection** for Summarize or Study
  Tools; page-range narrowing is the honest substitute.
- **Reranking and condensation cost extra API calls** — reranking is
  off by default for this reason; condensation only runs on follow-ups,
  never the first question in a conversation.
- **A save failure doesn't block indexing** in the current session, but
  that document would need re-indexing after a restart if the save truly
  never succeeded.
- **No multi-user access control** — persisted data has no encryption or
  per-user separation, fine for local personal use.
- **This README's screenshots are placeholders** — written and tested
  through a sandboxed CLI environment with no way to render the Streamlit
  UI and capture one.
- **Citations aren't clickable** — they show filename and real page
  number, but don't jump to or render that page of the source PDF.
- **Context size for summarize/compare isn't batched** — a very large
  combined scope is sent to Gemini in one prompt; bounded in practice by
  `MAX_CHUNKS`, but not explicitly chunked into a map-reduce pass.

## Future improvements

- Clickable citations that open or render the actual source page
- Automatic section/chapter detection, using real layout analysis instead
  of the current heuristic
- A second, independent LLM-judge pass for answer-quality evaluation,
  alongside the current keyword-overlap heuristic
- Stemming/lemmatization for BM25
- Multi-user support with per-user data isolation
- A lightweight CI step that runs the test suite on every push

## Things to be ready to explain in an interview

- **Why chunk at all, instead of sending the whole document?** Embedding
  models and LLM context windows both have limits, and retrieval is more
  precise over small, focused pieces than one giant blob of text.
- **Why overlap the chunks?** Without overlap, a sentence that falls
  right on a chunk boundary gets cut in half and loses meaning in both
  pieces. Overlap is carried as whole trailing sentences, not a raw
  character count, so it can't itself cut a sentence in half.
- **Why does `embed_chunks` use `RETRIEVAL_DOCUMENT` and `embed_query`
  use `RETRIEVAL_QUERY`?** Asymmetric retrieval — questions and answers
  are phrased differently, so the model embeds them with different hints
  to make matching between the two more accurate.
- **Why FAISS instead of a plain Python loop comparing vectors?** At this
  scale (a few hundred chunks) it barely matters — but FAISS is what
  production systems use once you have millions of vectors, because
  brute force gets too slow. `IndexFlatL2` here is still exact search;
  FAISS also offers approximate indexes (IVF, HNSW) that trade a little
  accuracy for a lot of speed at scale.
- **Why hybrid retrieval, and why Reciprocal Rank Fusion specifically?**
  Semantic and keyword search fail on different kinds of queries (see
  [Retrieval approach](#retrieval-approach)). RRF combines them by rank
  rather than raw score because FAISS distances and BM25 scores aren't on
  comparable scales — fusing by score directly would need careful,
  fragile normalization; fusing by rank doesn't.
- **How does conversational memory work without re-sending the whole
  conversation to the LLM?** A follow-up question is rewritten into a
  standalone one using only the last few exchanges (a controlled context
  window, `MAX_HISTORY_TURNS`), *before* retrieval — so the rewritten
  question drives both search and the final answer, and `generate_answer`
  itself never needed to change.
- **What stops the model from making things up?** A strict, numbered
  grounding prompt (no outside knowledge, no inference beyond what's
  stated), *and* a hard guarantee a prompt alone can't offer: if
  retrieval found zero relevant chunks, the model is never even called.
- **How did you deal with API limits?** The embedding API accepts at
  most 100 texts per call, and the free tier has per-minute and per-day
  quotas. `embed_chunks` batches the work, `_embed_with_retry` waits and
  retries on HTTP 429 and on overload errors, indexing caps chunks per
  document (`MAX_CHUNKS`), and `generate_with_fallback` switches to a
  backup model when the main one is overloaded — on the free tier each
  model has its own capacity and quota.
- **What happens if the Gemini API fails in a way you didn't expect?** A
  shared error-handling path catches the specific cases first (missing
  key, a known API error) and falls back to a generic, sanitized message
  for *anything else* — found while auditing this: a vector-count
  mismatch safety check was originally raising `RuntimeError`, which
  wasn't being caught by anything, so it would have crashed the app.
- **Why split into ingestion/retrieval/generation modules, and why not
  exactly as originally sketched?** The shared core (client setup,
  persistence) doesn't belong to any one pipeline stage, so it stays
  separate rather than being duplicated into whichever module needed it
  first — see [Architecture](#architecture).
- **How do you know the refactor into those modules didn't break
  anything?** Every one of the original file's 73 function/constant
  definitions was verified, programmatically, to appear exactly once
  across the new files, byte-for-byte identical except one deliberately
  reviewed fix — not just "it compiles," an actual diff-style check.

## License

MIT — see below. Replace `[Your Name]` with your own name (or your
GitHub handle) before publishing.

```
MIT License

Copyright (c) 2026 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
