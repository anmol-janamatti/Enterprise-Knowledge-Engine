"""
app.py — Main Streamlit chat page for the Enterprise Knowledge Engine.

This is the entry point of the app. Run it with:
    streamlit run app.py

It provides a chat interface where users can ask questions about their
uploaded documents. Behind the scenes, each question goes through the
full RAG pipeline:
    Query → Hybrid Search → Rerank → Guardrail → Generate Answer → Citations
"""

import streamlit as st
from rag.retrieval import hybrid_search
from rag.reranking import rerank
from rag.guardrail import check_relevance
from rag.chat import generate_answer
from rag.embeddings import get_collection

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise Knowledge Engine",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Enterprise Knowledge Engine")
st.caption("Ask questions about your uploaded documents. Upload docs in the Admin page →")

# ── Initialize session state ─────────────────────────────────────────────────
# Chat history persists across reruns (Streamlit reruns the whole script each
# time the user interacts with anything)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chat_sources" not in st.session_state:
    st.session_state.chat_sources = {}  # message_index -> list of source chunks


# ── Sidebar info ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This is a **RAG (Retrieval-Augmented Generation)** system. "
        "It searches your uploaded documents to find relevant information, "
        "then uses Google Gemini to generate an answer based on that information."
    )
    
    st.divider()
    
    # Show how many documents are in the store
    try:
        collection = get_collection()
        chunk_count = collection.count()
        st.metric("Chunks in Vector Store", chunk_count)
    except Exception:
        st.write("Vector store not initialized yet.")
    
    st.divider()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.chat_sources = {}
        st.rerun()


# ── Display chat history ─────────────────────────────────────────────────────
for i, message in enumerate(st.session_state.chat_history):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show citations for assistant messages (in an expandable section)
        if message["role"] == "assistant" and i in st.session_state.chat_sources:
            sources = st.session_state.chat_sources[i]
            if sources:
                with st.expander("📄 View Source Citations", expanded=False):
                    for j, source in enumerate(sources):
                        source_name = source.get("source", "Unknown")
                        page = source.get("page_number", -1)
                        page_str = f" | Page {page}" if page and page != -1 else ""
                        score = source.get("rerank_score", 0)
                        
                        st.markdown(f"**Source {j+1}: {source_name}{page_str}** (relevance: {score:.2f})")
                        st.text(source["text"][:300] + ("..." if len(source["text"]) > 300 else ""))
                        if j < len(sources) - 1:
                            st.divider()


# ── Chat input ───────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents..."):
    
    # Display user message
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            
            # Check if there are any documents in the store
            collection = get_collection()
            if collection.count() == 0:
                response_text = (
                    "📭 **No documents uploaded yet!** \n\n"
                    "Please go to the **Admin** page (in the sidebar) to upload "
                    "PDF or DOCX files first. I need documents to search through "
                    "before I can answer questions."
                )
                st.markdown(response_text)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response_text,
                })
            else:
                # ── RAG Pipeline ─────────────────────────────────────────
                
                # Step 1: Hybrid search (semantic + keyword)
                search_results = hybrid_search(prompt, n_results=20)
                
                # Step 2: Rerank with cross-encoder
                reranked = rerank(prompt, search_results, top_k=5)
                
                # Step 3: Guardrail check
                is_answerable, final_chunks = check_relevance(prompt, reranked)
                
                if not is_answerable:
                    # Guardrail triggered — don't hallucinate
                    response_text = (
                        "🤷 **I don't have enough information to answer that.**\n\n"
                        "The documents I have access to don't seem to contain "
                        "information relevant to your question. Try:\n"
                        "- Rephrasing your question\n"
                        "- Uploading more relevant documents in the Admin page\n"
                        "- Asking something related to the documents you've uploaded"
                    )
                    st.markdown(response_text)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response_text,
                    })
                else:
                    # Step 4: Generate answer with Gemini
                    response_text = generate_answer(
                        prompt,
                        final_chunks,
                        st.session_state.chat_history[:-1],  # exclude current question
                    )
                    
                    st.markdown(response_text)
                    
                    # Save the response and its sources
                    msg_index = len(st.session_state.chat_history)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response_text,
                    })
                    st.session_state.chat_sources[msg_index] = final_chunks
                    
                    # Show citations
                    if final_chunks:
                        with st.expander("📄 View Source Citations", expanded=False):
                            for j, source in enumerate(final_chunks):
                                source_name = source.get("source", "Unknown")
                                page = source.get("page_number", -1)
                                page_str = f" | Page {page}" if page and page != -1 else ""
                                score = source.get("rerank_score", 0)
                                
                                st.markdown(f"**Source {j+1}: {source_name}{page_str}** (relevance: {score:.2f})")
                                st.text(source["text"][:300] + ("..." if len(source["text"]) > 300 else ""))
                                if j < len(final_chunks) - 1:
                                    st.divider()
