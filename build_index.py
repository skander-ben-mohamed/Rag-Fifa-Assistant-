"""Run steps 1-5: load, parse, chunk, embed and index the corpus."""
import time

from src.step1_loader import load_pdf_paths
from src.step2_parser import parse_pdfs
from src.step3_chunker import chunk_pages
from src.step4_embeddings import embed_texts
from src.step5_vector_store import index_chunks, write_manifest


def main() -> None:
    t0 = time.perf_counter()

    pdf_paths = load_pdf_paths()
    print(f"[1/5] Loaded {len(pdf_paths)} documents")

    pages = parse_pdfs(pdf_paths)
    print(f"[2/5] Parsed {len(pages)} pages with extractable text")

    chunks = chunk_pages(pages)
    print(f"[3/5] Split into {len(chunks)} chunks")

    embeddings = embed_texts([c["text"] for c in chunks])
    print(f"[4/5] Embedded {len(embeddings)} chunks ({len(embeddings[0])} dimensions)")

    index_chunks(chunks, embeddings)
    manifest = write_manifest(pdf_paths, pages, chunks)
    print("[5/5] Indexed into ChromaDB at chroma_db/")

    print(f"\nCorpus: {manifest['totals']['files']} files, {manifest['totals']['pages']} pages, "
          f"{manifest['totals']['chunks']} chunks  ({time.perf_counter() - t0:.1f}s)")
    for f in manifest["files"]:
        print(f"  {f['pages']:>3} pages  {f['chunks']:>3} chunks  {f['name']}")


if __name__ == "__main__":
    main()
