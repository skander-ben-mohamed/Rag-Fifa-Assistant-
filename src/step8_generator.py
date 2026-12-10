"""Step 8 - Answer generation with Groq, plus the source list shown to the user."""
import os
import re

from dotenv import load_dotenv
from groq import Groq

from src.config import (
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    MIN_DENSE_SIMILARITY,
    MIN_RERANK_SCORE,
    doc_label,
)
from src.step7_prompt_builder import INSUFFICIENT_MESSAGE, build_rewrite_messages

load_dotenv()

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_client: Groq | None = None


class MissingApiKeyError(RuntimeError):
    pass


def get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise MissingApiKeyError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        _client = Groq(api_key=api_key)
    return _client


def chat(messages: list[dict], model: str = LLM_MODEL_NAME, max_tokens: int = 1500,
         temperature: float = LLM_TEMPERATURE) -> str:
    completion = get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        reasoning_effort="low",
    )
    return (completion.choices[0].message.content or "").strip()


def rewrite_query(question: str, chat_history: list[dict]) -> str:
    """Turn a follow-up into a standalone question; no-op on the first turn."""
    if not chat_history:
        return question
    rewritten = chat(build_rewrite_messages(question, chat_history), max_tokens=120, temperature=0.0)
    rewritten = rewritten.strip().strip('"').splitlines()[0].strip() if rewritten else ""
    return rewritten or question


def is_context_relevant(chunks: list[dict]) -> bool:
    """Cheap pre-check before spending an LLM call on clearly unrelated context."""
    if not chunks:
        return False
    best = chunks[0]
    if "rerank_score" in best:
        return max(c["rerank_score"] for c in chunks) >= MIN_RERANK_SCORE
    return best.get("similarity", 0.0) >= MIN_DENSE_SIMILARITY


def cited_indices(answer: str, n_chunks: int) -> list[int]:
    """Excerpt numbers the model actually cited, in order of first appearance."""
    seen = []
    for group in _CITATION.findall(answer):
        for num in re.split(r"[,;]", group):
            idx = int(num)
            if 1 <= idx <= n_chunks and idx not in seen:
                seen.append(idx)
    return seen


def build_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """Cited excerpts grouped by document page; all excerpts if the model cited none."""
    indices = cited_indices(answer, len(chunks)) or list(range(1, len(chunks) + 1))
    grouped: dict[tuple, dict] = {}
    for idx in indices:
        chunk = chunks[idx - 1]
        key = (chunk["source"], chunk["page"])
        entry = grouped.setdefault(key, {
            "refs": [],
            "source": chunk["source"],
            "label": doc_label(chunk["source"]),
            "page": chunk["page"],
        })
        entry["refs"].append(idx)
    return list(grouped.values())


def generate_answer(messages: list[dict], retrieved_chunks: list[dict],
                    model: str = LLM_MODEL_NAME) -> dict:
    """Call the LLM on the augmented prompt and attach the sources it used."""
    if not is_context_relevant(retrieved_chunks):
        return {"answer": INSUFFICIENT_MESSAGE, "citations": [], "sources": [],
                "insufficient_info": True, "llm_called": False}

    answer = chat(messages, model=model)
    insufficient = "insufficient information" in answer.lower()
    citations = [] if insufficient else build_citations(answer, retrieved_chunks)
    return {
        "answer": answer,
        "citations": citations,
        "sources": [f"{c['source']} (p. {c['page']})" for c in citations],
        "insufficient_info": insufficient,
        "llm_called": True,
    }


if __name__ == "__main__":
    from src.step6_retriever import retrieve_chunks
    from src.step7_prompt_builder import build_messages

    q = "What happens if the goalkeeper holds the ball for more than 8 seconds?"
    chunks = retrieve_chunks(q)
    result = generate_answer(build_messages(q, chunks), chunks)
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:", result["sources"])
