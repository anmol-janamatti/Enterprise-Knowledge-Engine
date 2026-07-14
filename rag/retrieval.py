"""
retrieval.py — Hybrid search combining semantic search + keyword search.

This module implements "hybrid retrieval", which means we search for relevant
chunks using TWO different methods and combine the results:

1. SEMANTIC SEARCH (ChromaDB) — finds chunks with similar *meaning* to the query.
   Good at understanding paraphrases ("car" matches "automobile").

2. KEYWORD SEARCH (BM25) — finds chunks that contain the same *words* as the query.
   Good at matching specific terms, names, acronyms, etc.

Combining both gives us the best of both worlds. This is a common pattern in
real RAG systems — neither method alone is as good as both together.
"""

from rank_bm25 import BM25Okapi
from rag.embeddings import get_collection, get_query_embedding


def semantic_search(query, n_results=20):
    """
    Search ChromaDB for chunks whose embeddings are closest to the query.
    
    ChromaDB computes cosine similarity between the query embedding and all
    stored chunk embeddings, and returns the top matches.
    
    Args:
        query: The user's question as a string
        n_results: How many results to return (default 20)
    
    Returns:
        List of dicts, each with:
            - 'text': the chunk text
            - 'source': source filename
            - 'page_number': page number or -1
            - 'chunk_id': unique chunk identifier
            - 'score': similarity score (higher = more similar)
    """
    collection = get_collection()
    
    # Don't try to search an empty collection
    if collection.count() == 0:
        return []
    
    # Embed the query and search
    query_embedding = get_query_embedding(query)
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    
    # Convert ChromaDB's response format into a simple list of dicts
    search_results = []
    
    # ChromaDB returns nested lists (one per query); we only have one query
    for i in range(len(results["ids"][0])):
        # ChromaDB returns "distance" (lower = more similar for cosine).
        # We convert to a "score" (higher = more similar) for easier handling.
        distance = results["distances"][0][i]
        score = 1.0 - distance  # cosine distance → cosine similarity
        
        search_results.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page_number": results["metadatas"][0][i]["page_number"],
            "chunk_id": results["metadatas"][0][i]["chunk_id"],
            "score": score,
        })
    
    return search_results


def keyword_search(query, n_results=20):
    """
    Search all stored chunks using BM25 keyword matching.
    
    BM25 is a classic information retrieval algorithm (used by search engines
    since the 1990s). It scores documents based on how many query words appear
    in them, weighted by how rare those words are across all documents.
    
    We load ALL chunks from ChromaDB, build a temporary BM25 index, and search.
    This is fine for a learning project but wouldn't scale to millions of docs.
    
    Args:
        query: The user's question as a string
        n_results: How many results to return (default 20)
    
    Returns:
        Same format as semantic_search — list of dicts with text, source, etc.
    """
    collection = get_collection()
    
    if collection.count() == 0:
        return []
    
    # Load all chunks from ChromaDB
    all_data = collection.get(include=["documents", "metadatas"])
    
    if not all_data["documents"]:
        return []
    
    # BM25 expects tokenized documents (list of word lists)
    # Simple tokenization: lowercase and split on whitespace
    tokenized_docs = [doc.lower().split() for doc in all_data["documents"]]
    tokenized_query = query.lower().split()
    
    # Build BM25 index and get scores
    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(tokenized_query)
    
    # Pair each chunk with its score and sort by score (highest first)
    scored_results = []
    for i, score in enumerate(scores):
        if score > 0:  # only include chunks that have SOME keyword match
            scored_results.append({
                "text": all_data["documents"][i],
                "source": all_data["metadatas"][i]["source"],
                "page_number": all_data["metadatas"][i]["page_number"],
                "chunk_id": all_data["metadatas"][i]["chunk_id"],
                "score": float(score),
            })
    
    # Sort by score descending and take top N
    scored_results.sort(key=lambda x: x["score"], reverse=True)
    return scored_results[:n_results]


def _normalize_scores(results):
    """
    Normalize scores to 0-1 range using min-max normalization.
    
    This is needed because semantic search scores and BM25 scores are on
    completely different scales. To combine them fairly, we normalize both
    to the 0-1 range first.
    """
    if not results:
        return results
    
    scores = [r["score"] for r in results]
    min_score = min(scores)
    max_score = max(scores)
    
    # Avoid division by zero if all scores are the same
    score_range = max_score - min_score
    if score_range == 0:
        for r in results:
            r["normalized_score"] = 1.0
    else:
        for r in results:
            r["normalized_score"] = (r["score"] - min_score) / score_range
    
    return results


def hybrid_search(query, n_results=20, semantic_weight=0.5, keyword_weight=0.5):
    """
    Combine semantic search and keyword search for better results.
    
    Steps:
    1. Run both searches independently
    2. Normalize scores to 0-1 range (so they're comparable)
    3. Combine scores with weighted sum
    4. Deduplicate (same chunk might appear in both results)
    5. Return top N by combined score
    
    Args:
        query: The user's question
        n_results: How many final results to return
        semantic_weight: Weight for semantic search scores (default 0.5)
        keyword_weight: Weight for keyword search scores (default 0.5)
    
    Returns:
        List of dicts with text, source, page_number, chunk_id, combined_score
    """
    # Step 1: Run both searches
    semantic_results = semantic_search(query, n_results=n_results)
    keyword_results = keyword_search(query, n_results=n_results)
    
    # Step 2: Normalize scores
    semantic_results = _normalize_scores(semantic_results)
    keyword_results = _normalize_scores(keyword_results)
    
    # Step 3 & 4: Combine into one dict keyed by chunk_id (deduplicates)
    combined = {}
    
    for result in semantic_results:
        chunk_id = result["chunk_id"]
        combined[chunk_id] = {
            "text": result["text"],
            "source": result["source"],
            "page_number": result["page_number"],
            "chunk_id": chunk_id,
            "semantic_score": result.get("normalized_score", 0),
            "keyword_score": 0,  # may be updated below
        }
    
    for result in keyword_results:
        chunk_id = result["chunk_id"]
        if chunk_id in combined:
            # This chunk appeared in both searches — add the keyword score
            combined[chunk_id]["keyword_score"] = result.get("normalized_score", 0)
        else:
            # This chunk only appeared in keyword search
            combined[chunk_id] = {
                "text": result["text"],
                "source": result["source"],
                "page_number": result["page_number"],
                "chunk_id": chunk_id,
                "semantic_score": 0,
                "keyword_score": result.get("normalized_score", 0),
            }
    
    # Step 5: Calculate combined score and sort
    results = list(combined.values())
    for r in results:
        r["combined_score"] = (
            semantic_weight * r["semantic_score"] +
            keyword_weight * r["keyword_score"]
        )
    
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:n_results]
