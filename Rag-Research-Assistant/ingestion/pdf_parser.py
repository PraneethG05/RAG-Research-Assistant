"""
Parses a research-paper PDF into (text, page_number) blocks, then groups
those blocks into labeled sections (Abstract, Introduction, Methods, ...)
using heading heuristics. Papers are structured documents, so section-aware
parsing beats naive fixed-size chunking of raw text.
"""
from __future__ import annotations

import re

import fitz  # PyMuPDF

# Canonical section names we try to recognize. Matching is case-insensitive
# and tolerant of numbering ("2. Related Work", "II. METHODOLOGY").
SECTION_PATTERNS = [
    ("abstract", r"^abstract$"),
    ("introduction", r"^(introduction|background)$"),
    ("related_work", r"^(related work|literature review|prior work)$"),
    ("methods", r"^(method(s|ology)?|approach|model|architecture)$"),
    ("experiments", r"^(experiments?|experimental setup|evaluation)$"),
    ("results", r"^(results?|findings)$"),
    ("discussion", r"^(discussion|analysis)$"),
    ("conclusion", r"^(conclusion|conclusions|summary)$"),
    ("references", r"^(references|bibliography)$"),
    ("appendix", r"^appendix.*"),
]

_HEADING_NUM_PREFIX = re.compile(r"^(\d+\.?\d*\.?|[ivxlcdm]+\.)\s+", re.IGNORECASE)


def _normalize_heading(line: str) -> str:
    line = line.strip()
    line = _HEADING_NUM_PREFIX.sub("", line)
    return line.strip().lower()


def _classify_heading(line: str) -> str | None:
    """Return canonical section key if `line` looks like a section heading."""
    if len(line) > 60 or len(line) < 3:
        return None
    normalized = _normalize_heading(line)
    for key, pattern in SECTION_PATTERNS:
        if re.match(pattern, normalized):
            return key
    return None


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{'page': int, 'text': str}, ...] for every page in the PDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        pages.append({"page": i + 1, "text": page.get_text("text")})
    doc.close()
    return pages


def extract_sections(pdf_path: str) -> list[dict]:
    """
    Parse the PDF into a list of sections:
        [{'section': 'introduction', 'page_start': 2, 'text': '...'}, ...]

    Falls back to a single 'body' section covering the whole paper if no
    recognizable headings are found (common with heavily-templated PDFs).
    """
    pages = extract_pages(pdf_path)
    sections = []
    current_section = "preamble"  # title/authors before Abstract
    current_text_parts: list[str] = []
    current_page_start = 1

    for page in pages:
        lines = page["text"].split("\n")
        for line in lines:
            stripped = line.strip()
            heading = _classify_heading(stripped) if stripped else None
            if heading:
                # flush current section
                if current_text_parts:
                    sections.append({
                        "section": current_section,
                        "page_start": current_page_start,
                        "text": "\n".join(current_text_parts).strip(),
                    })
                current_section = heading
                current_text_parts = []
                current_page_start = page["page"]
            else:
                if stripped:
                    current_text_parts.append(stripped)

    if current_text_parts:
        sections.append({
            "section": current_section,
            "page_start": current_page_start,
            "text": "\n".join(current_text_parts).strip(),
        })

    # Drop references/appendix bodies - low value for QA, adds noise to index
    sections = [s for s in sections if s["section"] not in ("references", "appendix")]

    # Fallback: if we only ever found "preamble" (no headings matched at all),
    # treat the whole document as one 'body' section rather than losing content.
    if len(sections) <= 1:
        full_text = "\n".join(p["text"] for p in pages)
        return [{"section": "body", "page_start": 1, "text": full_text}]

    return [s for s in sections if s["text"]]


if __name__ == "__main__":
    import sys
    path = sys.argv[1]
    for sec in extract_sections(path):
        print(f"=== {sec['section']} (page {sec['page_start']}) ===")
        print(sec["text"][:200].replace("\n", " "), "...\n")
