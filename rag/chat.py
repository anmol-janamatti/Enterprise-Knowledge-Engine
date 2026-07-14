"""
chat.py — Generate answers using Google Gemini with conversation memory.

This is the final step in the RAG pipeline. We take:
1. The user's question
2. The relevant context chunks (from retrieval + reranking)
3. The conversation history (from Streamlit session state)

...and build a prompt that tells Gemini to answer the question using ONLY the
provided context, while citing which source documents it used.

The conversation history lets users ask follow-up questions like "tell me more
about that" or "what about the second point?" — the model remembers what was
discussed earlier in the chat.
"""

import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# Which Gemini model to use for generating answers
CHAT_MODEL = "gemini-2.5-flash"

# System instruction that shapes how Gemini behaves
SYSTEM_INSTRUCTION = """You are an Enterprise Knowledge Assistant. Your job is to answer questions based ONLY on the provided context documents.

Rules:
1. ONLY use information from the provided context to answer questions.
2. If the context doesn't contain enough information to fully answer the question, say so clearly.
3. ALWAYS cite your sources by mentioning the document name in [Source: filename] format.
4. Be concise and clear. Use bullet points or numbered lists when appropriate.
5. If multiple sources contain relevant information, synthesize them into a coherent answer.
6. Do NOT make up information that isn't in the context."""


def _get_client():
    """Get a Gemini client for chat generation."""
    api_key = os.getenv("GEMINI_API_KEY")
    return genai.Client(api_key=api_key)


def _build_prompt(query, context_chunks, chat_history):
    """
    Build the full prompt to send to Gemini.
    
    The prompt has three sections:
    1. Context documents (the retrieved + reranked chunks)
    2. Conversation history (previous Q&A pairs)
    3. The current question
    
    Args:
        query: The user's current question
        context_chunks: List of chunk dicts with 'text' and 'source'
        chat_history: List of {role, content} dicts from session state
    
    Returns:
        The assembled prompt string
    """
    # Section 1: Context documents
    context_section = "## CONTEXT DOCUMENTS\n\n"
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("source", "Unknown")
        page = chunk.get("page_number", -1)
        page_str = f" (Page {page})" if page and page != -1 else ""
        context_section += f"### Document {i} [Source: {source}{page_str}]\n"
        context_section += f"{chunk['text']}\n\n"
    
    # Section 2: Conversation history (last 10 exchanges to keep context manageable)
    history_section = ""
    if chat_history:
        history_section = "## CONVERSATION HISTORY\n\n"
        # Keep only the last 10 messages to avoid exceeding context limits
        recent_history = chat_history[-10:]
        for msg in recent_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_section += f"**{role}:** {msg['content']}\n\n"
    
    # Section 3: Current question
    full_prompt = f"""{context_section}
{history_section}
## CURRENT QUESTION
{query}

Please answer the question using ONLY the information from the context documents above. Cite your sources using [Source: filename] format."""

    return full_prompt


def generate_answer(query, context_chunks, chat_history=None):
    """
    Generate an answer using Gemini, with context and conversation history.
    
    This is the main function called by the Streamlit app. It:
    1. Builds a prompt with context + history + question
    2. Sends it to Gemini with a system instruction
    3. Returns the generated answer
    
    Args:
        query: The user's question
        context_chunks: Relevant chunks from retrieval + reranking
        chat_history: Previous messages (list of {role, content} dicts)
    
    Returns:
        The generated answer as a string
    """
    if chat_history is None:
        chat_history = []
    
    client = _get_client()
    prompt = _build_prompt(query, context_chunks, chat_history)
    
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.3,  # lower = more focused/factual answers
            max_output_tokens=2048,
        ),
    )
    
    return response.text


def generate_judge_response(prompt):
    """
    Helper for the evaluation page — sends a simple prompt to Gemini.
    
    Used for LLM-as-judge evaluation (faithfulness and relevance checks).
    
    Args:
        prompt: The judge prompt string
    
    Returns:
        Gemini's response text
    """
    client = _get_client()
    
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,  # deterministic for judging
            max_output_tokens=10,
        ),
    )
    
    return response.text.strip()
