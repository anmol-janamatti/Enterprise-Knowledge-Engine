"""
2_Evaluation.py — Simple RAG evaluation page using LLM-as-judge.

This page runs a set of test questions through the full RAG pipeline and
evaluates the results using Gemini as a judge. It checks two things:

1. FAITHFULNESS — "Is the answer actually supported by the retrieved context?"
   (Catches hallucination: the model making stuff up that isn't in the docs)

2. CONTEXT RELEVANCE — "Is the retrieved context relevant to the question?"
   (Catches retrieval failure: pulling in irrelevant chunks)

For each test question, Gemini is asked to judge YES or NO on each metric.
The results are shown in a table with pass rates.

This is a basic evaluation approach. Production systems use more sophisticated
metrics (RAGAS, etc.), but this gives a quick sense of how well the system works.
"""

import streamlit as st
from rag.retrieval import hybrid_search
from rag.reranking import rerank
from rag.chat import generate_answer, generate_judge_response
from rag.embeddings import get_collection

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Evaluation - Enterprise Knowledge Engine",
    page_icon="📊",
    layout="wide",
)

st.title("📊 RAG Evaluation")
st.caption("Test the system's retrieval and generation quality")

# ── Default test questions ───────────────────────────────────────────────────
DEFAULT_QUESTIONS = """What is the main topic of the uploaded documents?
What are the key findings or conclusions?
Who are the authors or stakeholders mentioned?
What recommendations are made?
What are the limitations discussed?"""

st.header("📝 Test Questions")
st.write("Edit the test questions below (one per line), then click **Run Evaluation**.")

test_questions_text = st.text_area(
    "Test Questions (one per line)",
    value=DEFAULT_QUESTIONS,
    height=200,
    help="Enter questions you'd expect to be answerable from your uploaded documents.",
)

# Parse questions (one per line, skip empty lines)
test_questions = [q.strip() for q in test_questions_text.strip().split("\n") if q.strip()]

st.write(f"**{len(test_questions)} questions** ready to evaluate.")


# ── Run evaluation ───────────────────────────────────────────────────────────
if st.button("🚀 Run Evaluation", type="primary", use_container_width=True):
    
    # Check if there are documents in the store
    collection = get_collection()
    if collection.count() == 0:
        st.error("❌ No documents in the knowledge base! Upload some documents in the Admin page first.")
    elif not test_questions:
        st.error("❌ No test questions provided. Add at least one question above.")
    else:
        results = []
        progress_bar = st.progress(0, text="Starting evaluation...")
        
        for i, question in enumerate(test_questions):
            progress_text = f"Evaluating question {i+1}/{len(test_questions)}: {question[:50]}..."
            progress_bar.progress((i) / len(test_questions), text=progress_text)
            
            try:
                # ── Run the RAG pipeline ─────────────────────────────────
                # Step 1: Retrieve
                search_results = hybrid_search(question, n_results=20)
                
                # Step 2: Rerank
                reranked = rerank(question, search_results, top_k=5)
                
                # Step 3: Generate answer (no chat history for evaluation)
                if reranked:
                    answer = generate_answer(question, reranked, chat_history=[])
                else:
                    answer = "No relevant context found."
                
                # Build context string for judging
                context_text = "\n\n".join(
                    chunk["text"] for chunk in reranked
                ) if reranked else "No context retrieved."
                
                # ── Judge: Faithfulness ──────────────────────────────────
                faithfulness_prompt = f"""You are an evaluation judge. Determine if the answer is supported by the given context.

CONTEXT:
{context_text}

ANSWER:
{answer}

Is this answer fully supported by and faithful to the context? Reply with exactly one word: YES or NO"""

                faithfulness_response = generate_judge_response(faithfulness_prompt)
                is_faithful = "YES" in faithfulness_response.upper()
                
                # ── Judge: Context Relevance ─────────────────────────────
                relevance_prompt = f"""You are an evaluation judge. Determine if the retrieved context is relevant to the question.

QUESTION:
{question}

CONTEXT:
{context_text}

Is this context relevant to answering the question? Reply with exactly one word: YES or NO"""

                relevance_response = generate_judge_response(relevance_prompt)
                is_relevant = "YES" in relevance_response.upper()
                
                results.append({
                    "question": question,
                    "answer": answer[:200] + ("..." if len(answer) > 200 else ""),
                    "faithfulness": is_faithful,
                    "context_relevance": is_relevant,
                    "num_chunks": len(reranked),
                    "top_rerank_score": reranked[0]["rerank_score"] if reranked else 0,
                })
                
            except Exception as e:
                results.append({
                    "question": question,
                    "answer": f"Error: {str(e)}",
                    "faithfulness": False,
                    "context_relevance": False,
                    "num_chunks": 0,
                    "top_rerank_score": 0,
                })
        
        progress_bar.progress(1.0, text="Evaluation complete!")
        
        # ── Show results ─────────────────────────────────────────────────
        st.divider()
        st.header("📋 Results")
        
        # Aggregate scores
        if results:
            faithful_count = sum(1 for r in results if r["faithfulness"])
            relevant_count = sum(1 for r in results if r["context_relevance"])
            total = len(results)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Questions Tested", total)
            col2.metric("Faithfulness Pass Rate", f"{faithful_count}/{total} ({100*faithful_count//total}%)")
            col3.metric("Relevance Pass Rate", f"{relevant_count}/{total} ({100*relevant_count//total}%)")
        
        st.write("")
        
        # Detailed results table
        for i, result in enumerate(results):
            with st.expander(
                f"{'✅' if result['faithfulness'] and result['context_relevance'] else '❌'} "
                f"Q{i+1}: {result['question'][:80]}",
                expanded=False,
            ):
                st.write(f"**Question:** {result['question']}")
                st.write(f"**Answer:** {result['answer']}")
                st.write(f"**Chunks Retrieved:** {result['num_chunks']}")
                st.write(f"**Top Rerank Score:** {result['top_rerank_score']:.3f}")
                
                col1, col2 = st.columns(2)
                col1.write(f"**Faithfulness:** {'✅ Pass' if result['faithfulness'] else '❌ Fail'}")
                col2.write(f"**Context Relevance:** {'✅ Pass' if result['context_relevance'] else '❌ Fail'}")
