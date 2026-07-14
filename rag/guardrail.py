"""
guardrail.py — Prevent the system from hallucinating when it doesn't have
enough information to answer a question.

This is a simple two-level check:

1. SCORE CHECK — If the best reranking score is below a threshold, the
   retrieved chunks probably aren't relevant. Don't even try to answer.

2. LLM JUDGE — If the scores look okay, ask Gemini itself: "Given this
   context, can you answer this question?" If Gemini says no, we don't
   force it to make something up.

Without this guardrail, the system would confidently generate plausible-
sounding but completely wrong answers when the uploaded documents don't
contain the information needed. This is called "hallucination" and it's
one of the biggest problems with LLM-based systems.
"""

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Minimum reranker score to consider chunks "relevant enough"
# Cross-encoder scores for ms-marco-MiniLM typically range from -10 to +10
# A score below 0.1 usually means very weak relevance
RELEVANCE_THRESHOLD = -2.0

# Gemini model for the LLM judge check
JUDGE_MODEL = "gemini-2.5-flash"


def _get_client():
    """Get a Gemini client for the guardrail check."""
    api_key = os.getenv("GEMINI_API_KEY")
    return genai.Client(api_key=api_key)


def check_relevance(query, reranked_chunks):
    """
    Check whether the retrieved chunks contain enough information to answer.
    
    Args:
        query: The user's question
        reranked_chunks: List of chunk dicts with 'rerank_score' from reranking
    
    Returns:
        Tuple of (is_answerable: bool, chunks: list)
        - If is_answerable is True, the chunks are good enough to use
        - If False, the system should say "I don't have enough information"
    """
    # No chunks at all? Definitely can't answer.
    if not reranked_chunks:
        return False, []
    
    # ── Level 1: Score check ─────────────────────────────────────────────
    best_score = max(chunk.get("rerank_score", -999) for chunk in reranked_chunks)
    
    if best_score < RELEVANCE_THRESHOLD:
        return False, reranked_chunks
    
    # ── Level 2: Ask Gemini if the context is sufficient ─────────────────
    # Build a context string from the chunks
    context_text = "\n\n---\n\n".join(
        f"[Source: {chunk['source']}]\n{chunk['text']}"
        for chunk in reranked_chunks
    )
    
    judge_prompt = f"""You are a relevance judge. Given the following context passages and a question, determine if the context contains enough information to answer the question.

CONTEXT:
{context_text}

QUESTION: {query}

Can the question be answered using ONLY the information in the context above?
Reply with exactly one word: YES or NO"""

    try:
        client = _get_client()
        response = client.models.generate_content(
            model=JUDGE_MODEL,
            contents=judge_prompt,
        )
        
        answer = response.text.strip().upper()
        
        # If Gemini says NO, the context isn't sufficient
        if "NO" in answer:
            return False, reranked_chunks
            
    except Exception:
        # If the judge call fails, err on the side of attempting an answer
        # (better to try than to block the user)
        pass
    
    return True, reranked_chunks
