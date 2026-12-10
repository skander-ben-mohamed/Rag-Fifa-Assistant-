"""Rebuild the 25-page excerpt of the IFAB 2026/27 law-changes document.

The full IFAB PDF is 31 pages, which pushes the corpus past the 40-page limit
of the project brief. This script drops the pages that carry no rule text:
the cover, two blank separators, the editorial-changes list, the
"amended signals" page (images only) and the glossary.

Usage:
    python scripts/trim_corpus.py path/to/original.pdf
"""
import sys
from pathlib import Path

import pymupdf

# 1-based page numbers in the original IFAB file
DROPPED_PAGES = {1, 22, 23, 24, 27, 28}
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "Changes to the Laws of the Game 2026_27.pdf"


def main(original: Path) -> None:
    src = pymupdf.open(original)
    keep = [i for i in range(len(src)) if i + 1 not in DROPPED_PAGES]
    src.select(keep)
    src.save(OUTPUT, garbage=4, deflate=True)
    print(f"Kept {len(keep)} of {len(keep) + len(DROPPED_PAGES)} pages -> {OUTPUT.name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
