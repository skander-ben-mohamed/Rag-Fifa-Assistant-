SYSTEM_PROMPT = """You are a strict FIFA & IFAB Football Rules assistant.
Answer the user's question using ONLY the provided context excerpts.

Rules you MUST follow:
1. If the provided context does not contain enough information to answer the question, reply clearly:
   "Insufficient information: the provided FIFA/IFAB documents do not contain enough details to answer this question."
2. Never use outside knowledge or invent rules that are not present in the context.
3. Cite your sources inline using the exact format.
4. Keep your answer clear, structured, and concise."""


def build_messages(
    query: str,
    retrieved_chunks: list[dict],
    chat_history: list[dict] | None = None,
) -> list[dict]:
    """Build the chat messages list combining system rules, retrieved context, and the question."""
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        block = (
            f"[Excerpt {i} | Source: {chunk['source']}, p. {chunk['page']}]\n"
            f"{chunk['text']}"
        )
        context_blocks.append(block)

    formatted_context = "\n\n---\n\n".join(context_blocks)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Keep the last 4 turns of conversation history for follow-up questions
    if chat_history:
        for turn in chat_history[-4:]:
            messages.append({"role": turn["role"], "content": turn["content"]})

    user_prompt = (
        f"CONTEXT EXCERPTS:\n{formatted_context}\n\n"
        f"QUESTION:\n{query}\n\n"
        "Answer strictly from the context above and cite the source file and page number."
    )
    messages.append({"role": "user", "content": user_prompt})

    return messages


if __name__ == "__main__":
    from src.step6_retriever import retrieve_chunks

    q = "What is the 8-second rule for goalkeepers?"
    chunks = retrieve_chunks(q, top_k=2)
    msgs = build_messages(q, chunks)
    print(msgs[-1]["content"])