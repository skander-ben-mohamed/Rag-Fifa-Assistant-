import json
from collections import Counter
from datetime import datetime, timezone

import chromadb

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    MANIFEST_PATH,
)

_client: chromadb.ClientAPI | None = None


def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_chroma_collection(reset: bool = False):
    """Return the persistent collection, optionally dropping it first."""
    client = _get_client()
    if reset and COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(name=COLLECTION_NAME)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks: list[dict], embeddings: list[list[float]], batch_size: int = 256) -> None:
    """Store chunk texts, vectors and metadata in ChromaDB."""
    collection = get_chroma_collection(reset=True)
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[start:start + batch_size],
            metadatas=[c["metadata"] for c in batch],
        )


def load_all_chunks() -> list[dict]:
    """Every stored chunk with its metadata; used to build the BM25 index."""
    data = get_chroma_collection().get(include=["documents", "metadatas"])
    return [
        {"id": cid, "text": doc, **meta}
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
    ]


def write_manifest(pdf_paths, pages: list[dict], chunks: list[dict]) -> dict:
    """Save corpus statistics next to the index so the UI can show them cheaply."""
    import pymupdf

    pages_per_file = {}
    for path in pdf_paths:
        with pymupdf.open(path) as doc:
            pages_per_file[path.name] = len(doc)
    chunks_per_file = Counter(c["metadata"]["source"] for c in chunks)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "files": [
            {"name": name, "pages": n_pages, "chunks": chunks_per_file.get(name, 0)}
            for name, n_pages in pages_per_file.items()
        ],
        "totals": {
            "files": len(pages_per_file),
            "pages": sum(pages_per_file.values()),
            "text_pages": len(pages),
            "chunks": len(chunks),
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_manifest() -> dict | None:
    if not MANIFEST_PATH.exists():
        return None
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
