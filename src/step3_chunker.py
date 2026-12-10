from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_pages(
    pages_data: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split extracted pages into overlapping chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page_item in pages_data:
        split_texts = splitter.split_text(page_item["text"])
        for idx, chunk_text in enumerate(split_texts):
            chunks.append({
                "id": f"{page_item['source']}_p{page_item['page']}_c{idx}",
                "text": chunk_text,
                "metadata": {
                    "source": page_item["source"],
                    "page": page_item["page"],
                    "chunk_index": idx,
                },
            })

    return chunks


if __name__ == "__main__":
    from src.step1_loader import load_pdf_paths
    from src.step2_parser import parse_pdfs

    chunks = chunk_pages(parse_pdfs(load_pdf_paths()))
    print(f"Created {len(chunks)} total chunks.")
    print("Sample chunk:", chunks[0])