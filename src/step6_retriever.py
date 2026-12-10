from src.config import TOP_K
from src.step4_embeddings import embed_texts
from src.step5_vector_store import get_chroma_collection


def retrieve_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    """Vectorize the user question and fetch the Top-k most similar chunks."""
    query_embedding = embed_texts([query])[0]
    collection = get_chroma_collection(reset=False)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # Chroma cosine distance = 1 - cosine_similarity
        similarity = round(1.0 - dist, 4)
        retrieved.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "page": meta.get("page", "N/A"),
            "chunk_index": meta.get("chunk_index", 0),
            "similarity": similarity,
        })

    return retrieved


if __name__ == "__main__":
    test_query = "What happens if the goalkeeper holds the ball for more than 8 seconds?"
    hits = retrieve_chunks(test_query)
    for i, hit in enumerate(hits, start=1):
        print(f"\n--- Chunk {i} | {hit['source']} (p. {hit['page']}) | score={hit['similarity']} ---")
        print(hit["text"][:300])