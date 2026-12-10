"""End-to-end question answering (steps 6 to 8) used by both app.py and evaluate.py."""
import time

from src.cache import QueryCache
from src.config import TOP_K
from src.step6_retriever import retrieve
from src.step7_prompt_builder import build_messages
from src.step8_generator import generate_answer, rewrite_query

_cache: QueryCache | None = None


def get_cache() -> QueryCache:
    global _cache
    if _cache is None:
        _cache = QueryCache()
    return _cache


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def ask(
    question: str,
    history: list[dict] | None = None,
    *,
    top_k: int = TOP_K,
    mode: str = "enhanced",
    sources: list[str] | None = None,
    use_cache: bool = True,
) -> dict:
    """Answer a question and return everything needed to display or evaluate it.

    mode="baseline" is the plain dense pipeline; mode="enhanced" adds query
    rewriting, hybrid retrieval, reranking and the response cache.
    """
    history = history or []
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    enhanced = mode == "enhanced"

    search_query = question
    if enhanced and history:
        t = time.perf_counter()
        search_query = rewrite_query(question, history)
        timings["rewrite"] = _ms(t)

    cache_key = None
    if enhanced and use_cache:
        cache = get_cache()
        cache_key = cache.make_key(search_query, top_k=top_k, mode=mode, sources=sources)
        cached = cache.get(cache_key)
        if cached:
            timings["total"] = _ms(t_start)
            return {**cached, "question": question, "rewritten_query": search_query,
                    "cached": True, "timings_ms": timings,
                    "original_timings_ms": cached.get("timings_ms", {})}

    retrieval = retrieve(search_query, top_k=top_k, mode=mode, sources=sources)
    timings.update(retrieval.timings_ms)

    # The rewritten query drives retrieval; the LLM still sees the user's own words
    # alongside the conversation, so the answer reads naturally.
    t = time.perf_counter()
    messages = build_messages(question, retrieval.chunks, history)
    result = generate_answer(messages, retrieval.chunks)
    timings["generation"] = _ms(t)
    timings["total"] = _ms(t_start)

    response = {
        "question": question,
        "rewritten_query": search_query,
        "mode": mode,
        "top_k": top_k,
        "sources_filter": sources or [],
        "chunks": retrieval.chunks,
        "timings_ms": timings,
        "cached": False,
        **result,
    }
    if cache_key and result.get("llm_called"):
        get_cache().set(cache_key, response)
    return response
