import re
from pathlib import Path
import pymupdf


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and strip stray control characters."""
    text = raw_text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdfs(pdf_paths: list[Path]) -> list[dict]:
    """Extract clean text page-by-page from each PDF."""
    pages_data = []

    for pdf_path in pdf_paths:
        doc = pymupdf.open(pdf_path)
        for page_index in range(len(doc)):
            raw_text = doc[page_index].get_text("text")
            cleaned = clean_text(raw_text)

            # Skip blank pages or image-only pages without selectable text
            if len(cleaned) < 30:
                continue

            pages_data.append({
                "source": pdf_path.name,
                "page": page_index + 1,
                "text": cleaned,
            })
        doc.close()

    return pages_data