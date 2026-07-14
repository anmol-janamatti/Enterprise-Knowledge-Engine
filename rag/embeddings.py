"""
embeddings.py — Generate embeddings with Google Gemini and store them in ChromaDB.

This module handles:
1. Connecting to ChromaDB (local, persistent storage in ./data/.chromadb)
2. Calling the Gemini API to turn text chunks into embedding vectors
3. Adding/removing documents from the vector store

An "embedding" is a list of numbers (a vector) that represents the meaning of
a piece of text. Similar texts get similar vectors, which is how semantic search
works — we find chunks whose vectors are closest to the query's vector.
"""

import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load the API key from .env file
load_dotenv()

# ── Gemini client setup ──────────────────────────────────────────────────────
# We create one client that we reuse for all embedding calls.
_client = None

def _get_gemini_client():
    """Get or create the Gemini API client."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "your_key_here":
            raise ValueError(
                "GEMINI_API_KEY not set! Please add your API key to the .env file. "
                "See README.md for instructions on getting a free key."
            )
        _client = genai.Client(api_key=api_key)
    return _client


# ── ChromaDB setup ───────────────────────────────────────────────────────────
# ChromaDB stores our embedding vectors on disk so they survive app restarts.
# The "collection" is like a table in a database — all our chunks go in one.

_chroma_client = None
_collection = None

# Path where ChromaDB stores its data (relative to where you run the app)
CHROMA_PATH = os.path.join("data", ".chromadb")
COLLECTION_NAME = "documents"

# Which Gemini model to use for embeddings
EMBEDDING_MODEL = "gemini-embedding-001"


def get_chroma_client():
    """Get or create the ChromaDB persistent client."""
    global _chroma_client
    if _chroma_client is None:
        # Create the data directory if it doesn't exist
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _chroma_client


def get_collection():
    """
    Get or create the ChromaDB collection.
    
    A collection is where all our document chunks and their embeddings live.
    We use get_or_create so it either opens the existing collection or makes
    a new one if this is the first run.
    """
    global _collection
    if _collection is None:
        client = get_chroma_client()
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # use cosine similarity
        )
    return _collection


def get_embeddings(texts):
    """
    Turn a list of text strings into embedding vectors using Gemini.
    
    We process in batches of 100 to avoid hitting API limits.
    Each embedding is a list of floats (the vector).
    
    Args:
        texts: List of text strings to embed
    
    Returns:
        List of embedding vectors (each is a list of floats)
    """
    client = _get_gemini_client()
    all_embeddings = []
    batch_size = 100  # Gemini can handle up to 100 texts per call
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
            ),
        )
        
        # Extract the vector values from each embedding object
        for embedding in response.embeddings:
            all_embeddings.append(embedding.values)
    
    return all_embeddings


def get_query_embedding(query):
    """
    Embed a single query string.
    
    We use a different task_type for queries vs documents — this tells the
    embedding model to optimize the vector for retrieval matching.
    
    Args:
        query: The search query text
    
    Returns:
        A single embedding vector (list of floats)
    """
    client = _get_gemini_client()
    
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
        ),
    )
    
    return response.embeddings[0].values


def add_document_to_store(chunks):
    """
    Embed document chunks and add them to ChromaDB.
    
    For each chunk, we store:
    - The embedding vector (for semantic search)
    - The original text (so we can show it to the user)
    - Metadata (source filename, chunk ID, page number)
    
    Args:
        chunks: List of chunk dicts from chunking.process_document()
               Each has: text, chunk_id, source, page_number
    """
    if not chunks:
        return
    
    collection = get_collection()
    
    # Extract just the text strings for embedding
    texts = [chunk["text"] for chunk in chunks]
    
    # Get embeddings from Gemini
    embeddings = get_embeddings(texts)
    
    # Prepare data for ChromaDB
    ids = [chunk["chunk_id"] for chunk in chunks]
    metadatas = [
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            # ChromaDB metadata values must be str, int, float, or bool
            "page_number": chunk["page_number"] if chunk["page_number"] is not None else -1,
        }
        for chunk in chunks
    ]
    
    # Add to ChromaDB (upsert = insert or update if ID already exists)
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )


def delete_document_from_store(filename):
    """
    Remove all chunks belonging to a specific file from ChromaDB.
    
    Args:
        filename: The source filename to delete (e.g. "report.pdf")
    """
    collection = get_collection()
    
    # Find all chunk IDs that belong to this file
    results = collection.get(
        where={"source": filename},
    )
    
    if results["ids"]:
        collection.delete(ids=results["ids"])


def get_all_documents():
    """
    Get a summary of all documents in the store.
    
    Returns:
        List of dicts with 'source' and 'chunk_count' for each unique file.
    """
    collection = get_collection()
    
    # Get all items (just metadata, not embeddings — faster)
    all_data = collection.get()
    
    if not all_data["ids"]:
        return []
    
    # Count chunks per source file
    source_counts = {}
    for metadata in all_data["metadatas"]:
        source = metadata["source"]
        source_counts[source] = source_counts.get(source, 0) + 1
    
    return [
        {"source": source, "chunk_count": count}
        for source, count in sorted(source_counts.items())
    ]
