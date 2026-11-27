"""
Markdown export for generated study material, behind the Download buttons in app.py.

Plain functions from already-generated data to text, with no Streamlit dependency,
so they can be tested on their own. Questions come first and the answers go into an
answer key at the end, so a downloaded file works as a practice paper.
"""

import re

OPTION_LETTERS = "ABCD"


def download_name(label: str, kind: str) -> str:
    """A safe .md file name from a scope label: "Notes.pdf, pages 3–9" -> "Notes_pdf_pages_3_9_mcq.md"."""
    stem = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")[:60] or "notes"
    return f"{stem}_{kind}.md"


def _mcq_lines(mcqs: list[dict]) -> list[str]:
    lines = []
    for i, q in enumerate(mcqs, 1):
        lines += [f"**{i}. {q['question']}**", ""]
        lines += [f"- {OPTION_LETTERS[j]}. {option}" for j, option in enumerate(q["options"])]
        lines.append("")
    return lines


def _mcq_key_lines(mcqs: list[dict]) -> list[str]:
    return [
        f"{i}. **{OPTION_LETTERS[q['correct_index']]}** — {q['explanation']}"
        for i, q in enumerate(mcqs, 1)
    ]


def _numbered(items: list[dict], field: str) -> list[str]:
    return [f"{i}. {item[field]}" for i, item in enumerate(items, 1)]


def study_result_to_markdown(result: dict, title: str) -> str:
    """
    A Study Tools result (the dict app.py keeps in session state) as Markdown. `title` is
    the tool's display name, e.g. "MCQs + Short Q&A".
    """
    tool, data = result["tool"], result["data"]
    lines = [f"# {title}", "", f"Source: {result['label']}"]
    if result.get("difficulty"):
        lines.append(f"Difficulty: {result['difficulty']}")
    lines.append("")
    key: list[str] = []

    if tool == "practice":
        if data["mcqs"]:
            lines += ["## Part A · Multiple choice", ""] + _mcq_lines(data["mcqs"])
            key += ["### Part A · Multiple choice", ""] + _mcq_key_lines(data["mcqs"]) + [""]
        if data["short_answers"]:
            lines += ["## Part B · Short questions", ""] + _numbered(data["short_answers"], "question") + [""]
            key += ["### Part B · Short questions", ""] + _numbered(data["short_answers"], "answer") + [""]
    elif tool == "mcq":
        lines += _mcq_lines(data)
        key += _mcq_key_lines(data)
    elif tool == "short":
        lines += _numbered(data, "question") + [""]
        key += _numbered(data, "answer")
    elif tool == "flashcards":
        for i, card in enumerate(data, 1):
            lines += [f"**{i}. {card['front']}**", "", card["back"], ""]
    elif tool == "topics":
        lines += [f"- **{t['topic']}** — {t['description']}" for t in data]
    else:  # revision notes are already Markdown
        lines.append(data)

    if key:
        lines += ["", "---", "", "## Answer key", ""] + key
    return "\n".join(lines).rstrip() + "\n"


def document_to_markdown(title: str, label: str, text: str) -> str:
    """Summaries and comparisons are already Markdown: add a title and what they cover."""
    return f"# {title}\n\nSource: {label}\n\n{text.strip()}\n"
