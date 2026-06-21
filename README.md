# Multi-Query RAG Pipeline

A Retrieval-Augmented Generation (RAG) pipeline built from scratch to answer document-specific questions using LLMs — with multi-query retrieval, FAISS vector search, re-ranking, memory, and evaluation.

---

## What It Does

Standard LLMs answer from general training data — useful, but not specific to your documents. This pipeline grounds LLM responses in a specific source document, reducing hallucination and producing accurate, source-based answers.

**Example use case:** A company wants a chatbot that answers HR policy questions accurately from their own documents — not with generic answers from the LLM's training.

---

## Pipeline Architecture

```
User Query
    ↓
Multi-Query Generation (3 similar queries via GPT)
    ↓
Document Chunking (sliding window, window=4, overlap=1)
    ↓
Embedding Creation (text-embedding-3-small)
    ↓
FAISS Vector Search (HNSW index)
    ↓
Re-Ranking (GPT selects most relevant chunks)
    ↓
Memory RAG (retrieves relevant past conversation context)
    ↓
Grounded Final Answer (GPT answers from chunks only)
    ↓
Evaluation (keyword-based pass/fail test cases)
```

---

## Key Components

### 1. Multi-Query Retrieval
A single query can miss relevant chunks that are slightly far in embedding space. The pipeline generates 3 similar queries and searches with all of them — casting a wider net without changing the document.

### 2. Sliding Window Chunking
Documents are split into overlapping chunks (window=4 sentences, step=3) to preserve context across chunk boundaries. Pronouns and references that span sentences are kept meaningful.

### 3. FAISS Vector Search
Three index types implemented:
- **IndexFlatL2** — brute force, exact, good for small datasets
- **IndexIVFFlat** — cluster-based, scales to large datasets
- **IndexHNSWFlat** — graph navigation, fastest at scale (currently active)

### 4. Re-Ranking
FAISS ranks by vector distance — linguistic similarity. But the most relevant chunk isn't always the closest vector. Re-ranking sends top chunks to GPT, which judges actual relevance to the question. Better input = better answer.

### 5. Memory RAG
Follow-up questions use pronouns ("it", "this", "that") that lose meaning without context. Memory RAG embeds past Q&A pairs and retrieves the most semantically relevant ones for each new query — not just the last 2-3 messages, but the most contextually relevant past exchanges.

### 6. Evaluation
Basic pass/fail evaluation using keyword matching. Test cases verify both correct retrieval (must_contain keywords present) and out-of-scope handling (system returns "need more information" instead of hallucinating).

---

## Tech Stack

| Library | Purpose |
|--------|---------|
| `openai` | Embeddings (text-embedding-3-small) and LLM responses (gpt-4.1-mini) |
| `faiss-cpu` | Fast vector similarity search — Facebook AI Similarity Search |
| `numpy` | Converts Python lists to float32 arrays compatible with FAISS (C++ backend) |
| `nltk` | Sentence tokenization for accurate document chunking |
| `python-dotenv` | Secure API key loading from .env file |
| `pathlib` | Clean file path handling |

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/Ashiprog/Multi-Query-RAG-Pipeline.git
cd Multi-Query-RAG-Pipeline
```

**2. Install dependencies**
```bash
pip install openai faiss-cpu numpy nltk python-dotenv
```

**3. Set up your API key**

Create a `.env` file in the project root (see `.env.example`):
```
MY_API_KEY=your_openai_api_key_here
```

**4. Add your document**

Replace `Lightening.txt` with your own `.txt` document. Update the file path in the code accordingly.

**5. Run**
```bash
python main.py
```

---

## Project Structure

```
Multi-Query-RAG-Pipeline/
├── main.py              # Main pipeline code
├── Lightening.txt       # Sample source document (lightning & thunder)
├── .env.example         # Template for API key setup
├── .gitignore           # Excludes .env and other local files
└── README.md            # This file
```

---

## Limitations & Future Improvements

- **Chunking** — `sent_tokenize` doesn't always split semantically. Semantic chunking would improve retrieval quality.
- **Out-of-scope queries** — system handles these with a "need more information" response, but could be more robust.
- **API cost** — every query makes multiple OpenAI calls. A production system would cache embeddings and batch requests.
- **Real-time updates** — document changes require restarting the program. A persistent vector store (e.g. Pinecone, Weaviate) would fix this.
- **Evaluation depth** — current keyword matching is basic. Semantic similarity scoring would be more meaningful.
- **Index persistence** — FAISS index is rebuilt on every run. Saving to disk would significantly reduce startup time.

---

## Built By
Ashrita R — exploring AI/ML engineering, building this project independently while working full time. Every component was studied and built from genuine understanding, not tutorials.
