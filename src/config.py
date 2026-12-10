from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "fifa_regulations"

# Chunking parameters
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Local embedding model (runs offline on CPU, 384 dimensions)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Retrieval & LLM settings
TOP_K = 4
LLM_MODEL_NAME = "openai/gpt-oss-120b"  # Fast, current Groq model