"""Step 6 - Retrieval.

Two modes share the same entry point:

* baseline: dense search in ChromaDB only (the minimum the brief asks for).
* enhanced: dense + BM25 candidates fused with Reciprocal Rank Fusion,
  then re-scored by a cross-encoder.

Each returned chunk carries the scores from every stage so the UI and the
evaluation script can show where a passage came from.
"""
import math
import re
import time
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import CANDIDATE_POOL, RERANKER_MODEL_NAME, RRF_K, TOP_K
from src.step4_embeddings import embed_query
from src.step5_vector_store import get_chroma_collection, load_all_chunks

_TOKEN = re.compile(r"[a-z0-9]+(?:[/'][a-z0-9]+)?")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how if in into is it its "
    "of on or that the their there this to was what when where which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class RetrievalResult:
    chunks: list[dict]
    timings_ms: dict = field(default_factory=dict)
    mode: str = "enhanced"


class _BM25Index:
    """In-memory BM25 over the Chroma collection, rebuilt if the collection changes."""

    def __init__(self):
        self._size = -1
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None

    def ensure_fresh(self) -> None:
        size = get_chroma_collection().count()
        if size != self._size:
            self.chunks = load_all_chunks()
            self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
            self._size = size

    def search(self, query: str, n: int, sources: list[str] | None) -> list[dict]:
        self.ensure_fresh()
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)

        hits = []
        for i in order:
            chunk = self.chunks[i]
            if sources and chunk["source"] not in sources:
                continue
            if scores[i] <= 0:
                break
            hits.append({**chunk, "bm25_score": float(scores[i])})
            if len(hits) == n:
                break
        return hits


_bm25_index = _BM25Index()
_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def dense_search(query: str, n: int, sources: list[str] | None = None) -> list[dict]:
    collection = get_chroma_collection()
    n = min(n, collection.count())
    if n == 0:
        return []

    kwargs = {}
    if sources:
        kwargs["where"] = {"source": {"$in": list(sources)}}
    res = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=n,
        include=["documents", "metadatas", "distances"],
        **kwargs,
    )
    return [
        {"id": cid, "text": doc, **meta, "similarity": round(1.0 - dist, 4)}
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def reciprocal_rank_fusion(ranked_lists: dict[str, list[dict]], k: int = RRF_K) -> list[dict]:
    """Merge ranked lists by summing 1 / (k + rank); keeps each list's rank and score."""
    fused: dict[str, dict] = {}
    for name, hits in ranked_lists.items():
        for rank, hit in enumerate(hits, start=1):
            entry = fused.setdefault(hit["id"], {**hit, "rrf_score": 0.0})
            entry.update({key: val for key, val in hit.items() if key not in entry})
            entry[f"{name}_rank"] = rank
            entry["rrf_score"] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda h: h["rrf_score"], reverse=True)


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return []
    scores = get_reranker().predict([(query, c["text"]) for c in candidates], show_progress_bar=False)
    for cand, score in zip(candidates, scores):
        cand["rerank_score"] = round(float(score), 4)
        cand["rerank_prob"] = round(1.0 / (1.0 + math.exp(-float(score))), 4)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


def _timed(timings: dict, key: str, fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    timings[key] = round((time.perf_counter() - start) * 1000, 1)
    return out


def retrieve(
    query: str,
    top_k: int = TOP_K,
    mode: str = "enhanced",
    sources: list[str] | None = None,
    candidate_pool: int = CANDIDATE_POOL,
) -> RetrievalResult:
    """Return the Top-k chunks for a query plus per-stage latency."""
    timings: dict[str, float] = {}

    if mode == "baseline":
        hits = _timed(timings, "dense", dense_search, query, top_k, sources)
        for rank, hit in enumerate(hits, start=1):
            hit["dense_rank"] = rank
        return RetrievalResult(hits, timings, mode)

    dense = _timed(timings, "dense", dense_search, query, candidate_pool, sources)
    sparse = _timed(timings, "bm25", _bm25_index.search, query, candidate_pool, sources)
    fused = _timed(timings, "fusion", reciprocal_rank_fusion, {"dense": dense, "bm25": sparse})
    ranked = _timed(timings, "rerank", rerank, query, fused[:candidate_pool])
    return RetrievalResult(ranked[:top_k], timings, mode)


def retrieve_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    """Plain dense retrieval, kept for the step-by-step demos."""
    return retrieve(query, top_k=top_k, mode="baseline").chunks


if __name__ == "__main__":
    q = "What happens if the goalkeeper holds the ball for more than 8 seconds?"
    result = retrieve(q)
    print("timings (ms):", result.timings_ms)
    for i, hit in enumerate(result.chunks, start=1):
        print(
            f"\n#{i} {hit['source']} p.{hit['page']} | dense={hit.get('similarity')} "
            f"bm25={hit.get('bm25_score')} rerank={hit.get('rerank_score')}"
        )
        print(hit["text"][:240])
