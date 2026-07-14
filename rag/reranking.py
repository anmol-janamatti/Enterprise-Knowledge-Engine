"""
reranking.py — Rerank retrieved chunks using a local cross-encoder model.

After hybrid search returns ~20 candidate chunks, we use a cross-encoder to
re-score them more accurately. Here's why:

- Embedding-based search is FAST but APPROXIMATE — it compares compressed
  representations, so it can miss subtle relevance differences.
  
- A cross-encoder is SLOW but ACCURATE — it reads the query and each chunk
  together (as a pair) and directly predicts how relevant the chunk is.

So the strategy is: use fast search to get 20 candidates, then use the
accurate cross-encoder to pick the best 5. This is a standard two-stage
retrieval pattern used in production search systems.

The cross-encoder runs 100% locally on your CPU — no API calls, no cost.
It downloads once from HuggingFace (~80MB) and is cached.
"""

from sentence_transformers import CrossEncoder

# Which cross-encoder model to use
# ms-marco-MiniLM-L-6-v2 is small (~80MB), fast, and good for passage reranking
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Cache the model so we only load it once (it takes a few seconds)
_reranker = None


def _get_reranker():
    """Load the cross-encoder model (cached after first call)."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank(query, chunks, top_k=5):
    """
    Rerank chunks using the cross-encoder and return the top_k most relevant.
    
    The cross-encoder takes (query, chunk_text) pairs and outputs a relevance
    score. Higher scores = more relevant to the query.
    
    Args:
        query: The user's question
        chunks: List of chunk dicts from hybrid_search (must have 'text' key)
        top_k: How many top results to return (default 5)
    
    Returns:
        List of chunk dicts (same format as input) sorted by relevance,
        with an added 'rerank_score' field. Only the top_k are returned.
    """
    if not chunks:
        return []
    
    reranker = _get_reranker()
    
    # Create (query, chunk_text) pairs for the cross-encoder
    pairs = [(query, chunk["text"]) for chunk in chunks]
    
    # Get relevance scores (one per pair)
    scores = reranker.predict(pairs)
    
    # Attach scores to chunks
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)
    
    # Sort by rerank score (highest = most relevant) and take top_k
    chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
    
    return chunks[:top_k]
