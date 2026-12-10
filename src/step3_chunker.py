from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_pages(
    pages_data: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split each page into overlapping chunks; every chunk keeps its source and page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages_data:
        for idx, text in enumerate(splitter.split_text(page["text"])):
            chunks.append({
                "id": f"{page['source']}_p{page['page']}_c{idx}",
                "text": text,
                "metadata": {
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": idx,
                },
            })
    return chunks


if __name__ == "__main__":
    from src.step1_loader import load_pdf_paths
    from src.step2_parser import parse_pdfs

    chunks = chunk_pages(parse_pdfs(load_pdf_paths()))
    print(f"Created {len(chunks)} chunks.")
    print("Sample:", chunks[0])
