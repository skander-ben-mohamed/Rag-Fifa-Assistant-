from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL_NAME

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load the SentenceTransformer model once in memory."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of text strings into normalized embedding vectors."""
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return vectors.tolist()


if __name__ == "__main__":
    sample_vec = embed_texts(["What happens if the goalkeeper holds the ball too long?"])[0]
    print(f"Embedding dimension: {len(sample_vec)}")
    print(f"First 5 values: {sample_vec[:5]}")