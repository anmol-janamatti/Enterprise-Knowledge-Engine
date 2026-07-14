"""
1_Admin.py — Admin panel for uploading and deleting documents.

This page lets you:
- Upload PDF or DOCX files
- See all documents currently in the vector store
- Delete documents you no longer need

When you upload a file, it goes through:
    File → Extract Text → Chunk → Embed → Store in ChromaDB
"""

import streamlit as st
from rag.chunking import process_document
from rag.embeddings import add_document_to_store, delete_document_from_store, get_all_documents

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Admin - Enterprise Knowledge Engine",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ Admin Panel")
st.caption("Upload, view, and manage your documents")

# ── Upload section ───────────────────────────────────────────────────────────
st.header("📤 Upload Documents")

uploaded_files = st.file_uploader(
    "Choose PDF or DOCX files",
    type=["pdf", "docx"],
    accept_multiple_files=True,
    help="You can upload multiple files at once. Supported formats: PDF, DOCX.",
)

if uploaded_files:
    if st.button("🚀 Process & Upload", type="primary", use_container_width=True):
        
        for uploaded_file in uploaded_files:
            st.write(f"Processing **{uploaded_file.name}**...")
            
            progress_bar = st.progress(0, text=f"Reading {uploaded_file.name}...")
            
            try:
                # Step 1: Read file bytes
                file_bytes = uploaded_file.read()
                progress_bar.progress(20, text="Extracting text and chunking...")
                
                # Step 2: Extract text and chunk
                chunks = process_document(file_bytes, uploaded_file.name)
                
                if not chunks:
                    st.warning(f"⚠️ No text could be extracted from {uploaded_file.name}. "
                             "The file might be empty or image-based (scanned PDF).")
                    progress_bar.empty()
                    continue
                
                progress_bar.progress(50, text=f"Embedding {len(chunks)} chunks with Gemini...")
                
                # Step 3: Embed and store in ChromaDB
                add_document_to_store(chunks)
                
                progress_bar.progress(100, text="Done!")
                st.success(f"✅ **{uploaded_file.name}** — {len(chunks)} chunks added to the knowledge base.")
                
            except Exception as e:
                st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
                progress_bar.empty()
        
        st.balloons()


# ── Document list ────────────────────────────────────────────────────────────
st.divider()
st.header("📚 Documents in Knowledge Base")

documents = get_all_documents()

if not documents:
    st.info("📭 No documents uploaded yet. Use the uploader above to add some!")
else:
    # Show summary
    total_chunks = sum(doc["chunk_count"] for doc in documents)
    col1, col2 = st.columns(2)
    col1.metric("Total Documents", len(documents))
    col2.metric("Total Chunks", total_chunks)
    
    st.write("")
    
    # Show each document with a delete button
    for doc in documents:
        col_name, col_chunks, col_delete = st.columns([3, 1, 1])
        
        col_name.write(f"📄 **{doc['source']}**")
        col_chunks.write(f"{doc['chunk_count']} chunks")
        
        # Each delete button needs a unique key
        if col_delete.button("🗑️ Delete", key=f"delete_{doc['source']}", type="secondary"):
            with st.spinner(f"Deleting {doc['source']}..."):
                delete_document_from_store(doc["source"])
            st.success(f"Deleted **{doc['source']}** from the knowledge base.")
            st.rerun()  # refresh the page to show updated list
