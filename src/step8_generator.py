import os
from dotenv import load_dotenv
from groq import Groq
from src.config import LLM_MODEL_NAME

load_dotenv()

MIN_SIMILARITY_THRESHOLD = 0.22


def _extract_unique_sources(retrieved_chunks: list[dict]) -> list[str]:
    """Return deduplicated 'filename (p. X)' source labels."""
    seen = set()
    sources = []
    for chunk in retrieved_chunks:
        label = f"{chunk['source']} (p. {chunk['page']})"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def generate_answer(
    messages: list[dict],
    retrieved_chunks: list[dict],
    model: str = LLM_MODEL_NAME,
) -> dict:
    """Call Groq LLM to generate a grounded answer and return sources."""
    # Guardrail: if even the best retrieved chunk is irrelevant, short-circuit cleanly
    if not retrieved_chunks or retrieved_chunks[0]["similarity"] < MIN_SIMILARITY_THRESHOLD:
        return {
            "answer": (
                "Insufficient information: none of the indexed FIFA/IFAB documents "
                "contain relevant details to answer this question."
            ),
            "sources": [],
            "insufficient_info": True,
        }

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Add it to your .env file.")

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,  # Low temperature for faithful, factual RAG answers
        max_completion_tokens=700,
    )

    answer_text = completion.choices[0].message.content.strip()
    is_insufficient = "insufficient information" in answer_text.lower()

    return {
        "answer": answer_text,
        "sources": [] if is_insufficient else _extract_unique_sources(retrieved_chunks),
        "insufficient_info": is_insufficient,
    }


if __name__ == "__main__":
    from src.step6_retriever import retrieve_chunks
    from src.step7_prompt_builder import build_messages

    q = "What happens if the goalkeeper holds the ball for more than 8 seconds?"
    chunks = retrieve_chunks(q)
    msgs = build_messages(q, chunks)
    result = generate_answer(msgs, chunks)

    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:", result["sources"])