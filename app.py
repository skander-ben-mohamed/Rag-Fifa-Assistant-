import streamlit as st
from src.config import CHROMA_DIR, LLM_MODEL_NAME, EMBEDDING_MODEL_NAME, TOP_K
from src.step6_retriever import retrieve_chunks
from src.step7_prompt_builder import build_messages
from src.step8_generator import generate_answer

st.set_page_config(
    page_title="FIFA & IFAB Rules RAG Assistant",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ FIFA & IFAB Football Rules Assistant")
st.caption("RAG-powered Q&A grounded strictly in official IFAB Laws of the Game & FIFA regulations.")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Pipeline Settings")
    top_k = st.slider("Top-k retrieved chunks", min_value=1, max_value=8, value=TOP_K)
    diagnostic_mode = st.toggle("Diagnostic Mode (show retrieved chunks)", value=True)

    st.divider()
    st.markdown(f"**Embedding model:** `{EMBEDDING_MODEL_NAME}`")
    st.markdown(f"**LLM:** `{LLM_MODEL_NAME}`")
    st.markdown(f"**Vector DB:** ChromaDB (`chroma_db/`)")

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Check that the vector database exists before accepting questions
if not CHROMA_DIR.exists():
    st.error("Vector database not found! Run `python build_index.py` in your terminal first.")
    st.stop()

# --- Session State for Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if msg.get("sources"):
                st.markdown("**Sources:** " + " | ".join(f"`{s}`" for s in msg["sources"]))

            if diagnostic_mode and msg.get("chunks"):
                with st.expander(f"Diagnostic Mode — Retrieved Chunks ({len(msg['chunks'])})"):
                    for idx, ch in enumerate(msg["chunks"], start=1):
                        st.markdown(
                            f"**Chunk {idx}** — `{ch['source']}` (Page {ch['page']}) "
                            f"| Cosine Similarity: `{ch['similarity']}`"
                        )
                        st.info(ch["text"])

# --- New User Question ---
if question := st.chat_input("Ask a question about FIFA/IFAB football rules..."):
    # Show user message immediately
    with st.chat_message("user"):
        st.markdown(question)

    # Prepare lightweight history (only role + content) for Step 7
    history_for_llm = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant rule excerpts and generating answer..."):
            # Step 6: Retrieval
            retrieved_chunks = retrieve_chunks(question, top_k=top_k)

            # Step 7: Context Augmentation
            messages = build_messages(question, retrieved_chunks, history_for_llm)

            # Step 8: Answer Generation
            result = generate_answer(messages, retrieved_chunks)

        if result["insufficient_info"]:
            st.warning(result["answer"])
        else:
            st.markdown(result["answer"])

        if result["sources"]:
            st.markdown("**Sources:** " + " | ".join(f"`{s}`" for s in result["sources"]))

        if diagnostic_mode:
            with st.expander(f"Diagnostic Mode — Retrieved Chunks ({len(retrieved_chunks)})"):
                for idx, ch in enumerate(retrieved_chunks, start=1):
                    st.markdown(
                        f"**Chunk {idx}** — `{ch['source']}` (Page {ch['page']}) "
                        f"| Cosine Similarity: `{ch['similarity']}`"
                    )
                    st.info(ch["text"])

    # Save turn to session history
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "chunks": retrieved_chunks,
    })