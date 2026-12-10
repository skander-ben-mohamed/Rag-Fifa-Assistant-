"""Step 7 - Context augmentation.

Builds the chat messages sent to the LLM: system rules, recent history and
the retrieved excerpts, each numbered so the model can cite them as [1], [2]...
Also holds the prompt used to rewrite follow-up questions before retrieval.
"""
from src.config import HISTORY_TURNS, doc_label

INSUFFICIENT_MESSAGE = (
    "Insufficient information: the indexed FIFA/IFAB documents do not contain "
    "enough detail to answer this question."
)

SYSTEM_PROMPT = f"""You are an assistant for football rules and regulations (IFAB Laws of the Game, FIFA regulations, tournament rules).
Answer using ONLY the numbered context excerpts supplied with each question.

Rules:
1. If the excerpts do not contain the information needed, reply exactly:
   "{INSUFFICIENT_MESSAGE}"
2. Never use outside knowledge and never invent rules, numbers or dates.
3. Cite the excerpts that support each statement with their numbers in square brackets, e.g. [1] or [2][3].
4. Be concise: a direct answer first, then short supporting detail or bullet points if useful.
5. When two documents disagree (e.g. two seasons of the Laws), say which edition each statement comes from."""

REWRITE_PROMPT = """You rewrite follow-up questions for a search engine over football rule documents.
Given the conversation and the latest question, return a single standalone question that
can be understood without the conversation: resolve pronouns and implicit references
(e.g. "it", "that rule", "and for goal kicks?"). Keep the user's wording where possible.
If the question is already standalone, return it unchanged.
Return only the question, with no preamble or quotes."""


def format_excerpt(index: int, chunk: dict) -> str:
    return f"[{index}] {doc_label(chunk['source'])} ({chunk['source']}, p. {chunk['page']})\n{chunk['text']}"


def build_messages(
    query: str,
    retrieved_chunks: list[dict],
    chat_history: list[dict] | None = None,
) -> list[dict]:
    """Assemble system prompt, recent history and the augmented user prompt."""
    context = "\n\n---\n\n".join(
        format_excerpt(i, chunk) for i, chunk in enumerate(retrieved_chunks, start=1)
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (chat_history or [])[-HISTORY_TURNS:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({
        "role": "user",
        "content": (
            f"CONTEXT EXCERPTS:\n{context}\n\n"
            f"QUESTION:\n{query}\n\n"
            "Answer from the excerpts above and cite them by number."
        ),
    })
    return messages


def build_rewrite_messages(question: str, chat_history: list[dict]) -> list[dict]:
    """Prompt asking the LLM to turn a follow-up into a standalone search query."""
    transcript = "\n".join(
        f"{turn['role'].upper()}: {turn['content'][:600]}"
        for turn in chat_history[-HISTORY_TURNS:]
    )
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Conversation:\n{transcript}\n\nLatest question: {question}"},
    ]


if __name__ == "__main__":
    from src.step6_retriever import retrieve_chunks

    q = "What is the 8-second rule for goalkeepers?"
    print(build_messages(q, retrieve_chunks(q, top_k=2))[-1]["content"])
