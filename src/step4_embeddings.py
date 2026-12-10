from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """Load the bi-encoder once per process."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Encode texts into L2-normalised vectors (cosine similarity == dot product)."""
    vectors = get_embedding_model().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]


if __name__ == "__main__":
    vec = embed_query("What happens if the goalkeeper holds the ball too long?")
    print(f"Embedding dimension: {len(vec)}")
