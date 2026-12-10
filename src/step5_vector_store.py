import chromadb
from src.config import CHROMA_DIR, COLLECTION_NAME


def get_chroma_collection(reset: bool = False):
    """Connect to persistent ChromaDB and return the target collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        existing = [c.name for c in client.list_collections()]
        if COLLECTION_NAME in existing:
            client.delete_collection(name=COLLECTION_NAME)

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # Cosine similarity for normalized embeddings
    )


def index_chunks(chunks: list[dict], embeddings: list[list[float]]) -> None:
    """Store chunk texts, vectors, and metadata inside ChromaDB."""
    collection = get_chroma_collection(reset=True)

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )