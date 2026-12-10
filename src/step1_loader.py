from pathlib import Path

from src.config import DATA_DIR


def load_pdf_paths(data_dir: Path = DATA_DIR) -> list[Path]:
    """Return every PDF in the corpus directory, sorted by name."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {data_dir}")
    return pdf_files


if __name__ == "__main__":
    files = load_pdf_paths()
    print(f"Found {len(files)} PDFs:")
    for f in files:
        print(f"  - {f.name}")
