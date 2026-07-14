# 🔍 Enterprise Knowledge Engine

**A simple, readable RAG (Retrieval-Augmented Generation) system built from scratch in Python.**

This app lets you upload PDF or DOCX documents, then ask questions about them in a chat interface. It finds the most relevant parts of your documents and uses Google's Gemini AI to generate accurate answers with source citations — so you always know where the information came from.

**What is RAG?** Imagine you have a smart AI assistant, but it only knows what it was trained on. RAG fixes this by giving the AI access to YOUR documents. When you ask a question, the system first *searches* your documents for relevant information, then *feeds* that information to the AI along with your question. The AI reads the relevant passages and writes an answer based on them — not from its general knowledge. This means the answers are grounded in your actual documents and the AI can cite its sources.

---

## 📋 Prerequisites

Before you start, make sure you have these installed:

| What | Minimum Version | Download Link |
|------|----------------|---------------|
| **Python** | 3.10 or higher | [python.org/downloads](https://www.python.org/downloads/) |
| **pip** | Comes with Python | Already included when you install Python |
| **Git** (optional) | Any version | [git-scm.com/downloads](https://git-scm.com/downloads) |





## 🚀 Step-by-Step Setup

### 1. Download the Project

**Option A: Clone with Git** (if you have Git installed)

```bash
git clone <your-repo-url>
cd enterprise-knowledge-engine
```


### 2. Create a Virtual Environment

A virtual environment keeps this project's packages separate from your other Python projects. Always use one.

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the beginning of your terminal prompt. This means the virtual environment is active.

> **Tip:** Every time you open a new terminal to work on this project, you need to activate the virtual environment again using the `activate` command above.

---

### 3. Install Dependencies

With your virtual environment active, run:

```bash
pip install -r requirements.txt
```

This installs all the Python packages the project needs. It may take a few minutes (the sentence-transformers package downloads some large files).

If you see any errors, try upgrading pip first:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### 4. Get a Free Gemini API Key

You need a free API key from Google to use the Gemini AI models. 
### 5. Set Up the .env File

The project reads your API key from a file called `.env` in the project root. An example file is provided — copy it and add your key:

**Windows:**
```bash
copy .env.example .env
```

**Mac/Linux:**
```bash
cp .env.example .env
```

Then open `.env` and replace `your_key_here` with your actual API key:

```
GEMINI_API_KEY=AIzaSyD... (paste your actual key here)
```

> **Important:** The `.env` file is in `.gitignore` and should never be committed. Only `.env.example` (with the placeholder) is safe to push.

---

### 6. Run the App

With your virtual environment active and the `.env` file set up, run:

```bash
streamlit run app.py
```

You should see output like:

```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open **http://localhost:8501** in your web browser. You'll see the chat interface!

> **First launch note:** The first time you ask a question, the app will download the cross-encoder reranking model (~80MB). This only happens once — after that it's cached locally.

---

## 💡 How to Use It

### Step 1: Upload Documents

1. Click **"Admin"** in the left sidebar (or navigate to the Admin page)
2. Click **"Browse files"** and select one or more PDF or DOCX files
3. Click **"🚀 Process & Upload"**
4. Wait for the progress bars to complete — each file gets split into chunks and embedded

### Step 2: Ask Questions

1. Go back to the **main chat page** (click "Enterprise Knowledge Engine" at the top of the sidebar)
2. Type a question in the chat input at the bottom
3. The system will search your documents, find relevant passages, and generate an answer
4. Click **"📄 View Source Citations"** to see exactly which document chunks were used

### Step 3: Check the Evaluation

1. Navigate to the **"Evaluation"** page in the sidebar
2. Edit the test questions if you want (one per line)
3. Click **"🚀 Run Evaluation"**
4. See how well the system answers each question, with faithfulness and relevance scores

### Step 4: Manage Documents

In the **Admin** page, you can:
- See all uploaded documents and their chunk counts
- Delete individual documents by clicking the 🗑️ button next to them

---

## 📁 Project Structure

```
enterprise-knowledge-engine/
│
├── app.py                    # Main Streamlit chat page (the entry point)
│
├── pages/
│   ├── 1_Admin.py            # Upload/delete documents (admin panel)
│   └── 2_Evaluation.py       # RAG evaluation with LLM-as-judge
│
├── rag/                      # All RAG logic lives here
│   ├── __init__.py           # Makes rag/ a Python package
│   ├── chunking.py           # PDF/DOCX text extraction + chunking
│   ├── embeddings.py         # Gemini embeddings + ChromaDB storage
│   ├── retrieval.py          # Hybrid search (semantic + keyword)
│   ├── reranking.py          # Cross-encoder reranking
│   ├── guardrail.py          # "I don't know" detection
│   └── chat.py               # Gemini answer generation + memory
│
├── data/                     # Created automatically at runtime
│   └── .chromadb/            # ChromaDB stores vectors here
│
├── .env                      # Your GEMINI_API_KEY goes here
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## 🧠 How the RAG Pipeline Works

Here's a plain-English walkthrough of what happens when you upload a document and ask a question. No ML background needed.

### When You Upload a Document

```
📄 File Upload  →  📝 Extract Text  →  ✂️ Chunk  →  🔢 Embed  →  💾 Store
```

1. **Upload** — You give the app a PDF or DOCX file through the web interface.

2. **Extract Text** — The app reads the file and pulls out all the text. For PDFs, it extracts text page by page (using PyPDF2). For DOCX files, it reads all paragraphs (using python-docx).

3. **Chunk** — The full text is too long to process at once, so we split it into smaller pieces called "chunks." Each chunk is about 500 characters with a 50-character overlap between neighbors. The overlap ensures we don't accidentally cut important sentences in half.

4. **Embed** — Each chunk is sent to Google's Gemini embedding model, which converts it into a list of numbers (a "vector"). These numbers capture the *meaning* of the text — similar chunks get similar numbers. Think of it like converting text into coordinates on a map, where nearby points have similar meanings.

5. **Store** — The chunks (both the original text and the number vectors) are saved in ChromaDB, a local database on your machine. This database lets us quickly find chunks with similar meanings later.

### When You Ask a Question

```
❓ Question  →  🔍 Search  →  🏆 Rerank  →  🛡️ Guardrail  →  💬 Generate  →  📄 Citations
```

1. **Question** — You type a question in the chat box.

2. **Hybrid Search** — We search for relevant chunks using TWO methods:
   - **Semantic search:** Convert your question into a vector (just like we did with chunks) and find the chunks whose vectors are closest. This finds chunks with similar *meaning*, even if they use different words.
   - **Keyword search (BM25):** Look for chunks that contain the same *words* as your question. This catches specific terms, names, and acronyms that semantic search might miss.
   
   We combine results from both methods to get the best of both worlds. This is called "hybrid search."

3. **Rerank** — The hybrid search returns about 20 candidate chunks. A separate AI model (a "cross-encoder" running locally on your computer) reads each chunk together with your question and scores how relevant it actually is. We keep the top 5 most relevant chunks. This step is slower but much more accurate than the initial search.

4. **Guardrail** — Before generating an answer, we check: "Do these chunks actually contain enough information to answer the question?" We do this two ways:
   - Check if the reranking scores are above a minimum threshold
   - Ask Gemini itself: "Can you answer this question from this context?"
   
   If the answer is no, we respond with "I don't have enough information" instead of making something up (hallucinating).

5. **Generate** — We send Gemini the top chunks, your conversation history, and your question, with instructions to answer ONLY based on the provided context and to cite its sources. Gemini reads everything and writes a coherent answer.

6. **Citations** — The answer includes source citations showing which documents (and which chunks from those documents) were used. You can expand the citations to see the exact text passages.

---





## 🛠️ Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| UI | Streamlit | Simple Python-based web UI, no JavaScript needed |
| Vector Database | ChromaDB | Local, persistent, no server to manage |
| Embeddings | Google Gemini (`gemini-embedding-001`) | Free API, high-quality embeddings |
| Chat/Generation | Google Gemini (`gemini-2.5-flash`) | Fast, cheap, good at following instructions |
| Keyword Search | BM25 (rank-bm25) | Classic, proven keyword matching algorithm |
| Reranking | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | Runs locally, no API cost, accurate reranking |
| PDF Extraction | PyPDF2 | Simple, reliable PDF text extraction |
| DOCX Extraction | python-docx | Standard DOCX reading library |

---
