from src.step1_loader import load_pdf_paths
from src.step2_parser import parse_pdfs
from src.step3_chunker import chunk_pages
from src.step4_embeddings import embed_texts
from src.step5_vector_store import index_chunks


def main():
    print("[1/5] Loading PDF paths...")
    pdf_paths = load_pdf_paths()
    print(f"      Loaded {len(pdf_paths)} documents.")

    print("[2/5] Parsing and cleaning text...")
    pages = parse_pdfs(pdf_paths)
    print(f"      Extracted {len(pages)} pages.")

    print("[3/5] Chunking text with metadata...")
    chunks = chunk_pages(pages)
    print(f"      Generated {len(chunks)} chunks.")

    print("[4/5] Computing embeddings...")
    embeddings = embed_texts([c["text"] for c in chunks])
    print(f"      Computed {len(embeddings)} vectors.")

    print("[5/5] Indexing into ChromaDB...")
    index_chunks(chunks, embeddings)
    print("Done! Vector database saved to chroma_db/.")


if __name__ == "__main__":
    main()