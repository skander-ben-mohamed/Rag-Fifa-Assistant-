from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
CACHE_DIR = BASE_DIR / ".cache"
MANIFEST_PATH = CHROMA_DIR / "corpus_manifest.json"

COLLECTION_NAME = "fifa_regulations"

# Short display labels and public sources for each corpus file
DOCUMENTS = {
    "Changes to the Laws of the Game 2025_26.pdf": {
        "label": "IFAB Law changes 25/26",
        "url": "https://downloads.theifab.com/downloads/changes-to-the-laws-of-the-game-2025-26?l=en",
    },
    "Changes to the Laws of the Game 2026_27.pdf": {
        "label": "IFAB Law changes 26/27",
        "url": "https://downloads.theifab.com/downloads/changes-to-the-laws-of-the-game-202627?l=en",
    },
    "Circular Template - Circular 1887_Amendments to the Regulations on the Status and Transfer of Players_EN.pdf": {
        "label": "FIFA Circular 1887 (RSTP)",
        "url": "https://inside.fifa.com/legal/football-regulatory/news/overview-of-fifas-regulatory-framework-for-the-protection-of-female-players-and-coaches",
    },
    "Region_III_and_8v8_Tournament_Rules.pdf": {
        "label": "USASA Region III 8v8 rules",
        "url": "https://usadultsoccer.com/wp-content/uploads/2024/04/Region_III_and_8v8_Tournament_Rules.pdf",
    },
}


def doc_label(filename: str) -> str:
    return DOCUMENTS.get(filename, {}).get("label", Path(filename).stem)


# Chunking
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Models: both run locally on CPU
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.1

# Retrieval
TOP_K = 4
CANDIDATE_POOL = 20      # candidates pulled from each retriever before fusion
RRF_K = 60               # standard constant from Cormack et al. (2009)
HISTORY_TURNS = 4        # past messages used for query rewriting and generation

# Guardrails: below these scores we answer "insufficient information"
# without calling the LLM. The rerank threshold is a raw ms-marco logit;
# relevant passages typically score > 0, unrelated ones < -8.
MIN_DENSE_SIMILARITY = 0.22
MIN_RERANK_SCORE = -6.0

CACHE_MAX_ENTRIES = 500
