import re
from collections import Counter
from pathlib import Path

import pymupdf

# A few IFAB pages use an embedded font whose glyphs for f/t/s/fi map to the
# Unicode private-use area, and the glyph for "s" also swallows the following
# space. Mapping them back recovers sentences such as "changes to the Laws of".
_GLYPH_FIXES = [
    ("", "f t"),
    ("", "s "),
    ("", "t"),
    ("", "f"),
    ("", "fi"),
]
_PRIVATE_USE = re.compile(r"[-]")
_PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$")

MIN_PAGE_CHARS = 30


def repair_glyphs(text: str) -> str:
    for bad, good in _GLYPH_FIXES:
        text = text.replace(bad, good)
    return _PRIVATE_USE.sub("", text)


def clean_text(raw_text: str, boilerplate: set[str] | None = None) -> str:
    """Normalise one page of extracted text."""
    text = repair_glyphs(raw_text).replace("\xa0", " ")

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if _PAGE_NUMBER.match(stripped):
            continue
        if boilerplate and stripped in boilerplate:
            continue
        lines.append(stripped)
    text = "\n".join(lines)

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_boilerplate(pages: list[str], min_share: float = 0.3) -> set[str]:
    """Lines that repeat on many pages of the same document (running headers, footers)."""
    if len(pages) < 4:
        return set()
    counts = Counter()
    for page in pages:
        counts.update({line.strip() for line in page.splitlines() if len(line.strip()) > 25})
    threshold = max(3, int(len(pages) * min_share))
    return {line for line, n in counts.items() if n >= threshold}


def parse_pdfs(pdf_paths: list[Path]) -> list[dict]:
    """Extract cleaned text page by page, keeping file name and page number."""
    pages_data = []
    for pdf_path in pdf_paths:
        with pymupdf.open(pdf_path) as doc:
            raw_pages = [repair_glyphs(page.get_text("text")) for page in doc]

        boilerplate = find_boilerplate(raw_pages)
        for page_number, raw in enumerate(raw_pages, start=1):
            cleaned = clean_text(raw, boilerplate)
            if len(cleaned) < MIN_PAGE_CHARS:   # blank or image-only page
                continue
            pages_data.append({"source": pdf_path.name, "page": page_number, "text": cleaned})
    return pages_data


if __name__ == "__main__":
    from src.step1_loader import load_pdf_paths

    pages = parse_pdfs(load_pdf_paths())
    print(f"Extracted {len(pages)} pages with text.")
    print(pages[0]["text"][:400])
