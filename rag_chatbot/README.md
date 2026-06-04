# 🤖 RAG Chatbot — Knowledge Base QA

A Retrieval-Augmented Generation (RAG) chatbot that answers user queries based **only** on a provided knowledge base. Designed to avoid hallucinations by grounding every answer in retrieved source documents.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Tasks Implemented](#tasks-implemented)
- [Configuration](#configuration)
- [Example Questions](#example-questions)

---

## Overview

**Flow:** User Query → Embed Query → Retrieve Top-K Chunks → Build Prompt → LLM Generate → Return Answer + Sources

The chatbot:
- ✅ Avoids hallucinations — answers strictly from the knowledge base
- ✅ Cites sources with relevance scores
- ✅ Supports PDF, TXT, and HTML documents
- ✅ Works with FAISS or Chroma vector stores
- ✅ Supports Groq (cloud) and HuggingFace (local) LLM backends

---

## Project Structure

```
rag_chatbot/
│
├── chatbot.py                  # CLI entry point
├── requirements.txt            # Python dependencies
├── .env.example                # API key template (copy to .env)
├── .gitignore
│
├── scripts/
│   ├── docs/                   # Knowledge base documents (TXT, PDF, HTML)
│   └── load_hf_dataset.py      # Script to load HuggingFace dataset into docs/
│
├── src/
│   ├── document_processor.py   # Task 1 — Load, clean, chunk documents
│   ├── embeddings.py           # Task 2 — Generate embeddings
│   ├── vector_store.py         # Task 3 — FAISS / Chroma vector store
│   ├── retriever.py            # Task 4 — Top-K similarity search
│   ├── llm_integration.py      # Task 5 — LLM (Groq / HuggingFace)
│   └── rag_pipeline.py         # Task 6 — Full RAG pipeline
│
└── vector_db/                  # Auto-created — persisted vector store
```

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd rag_chatbot
```

### 2. Create and activate virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Copy the example env file and add your Groq API key:

```bash
copy .env.example .env       # Windows
cp .env.example .env         # Mac/Linux
```

Edit `.env`:
```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at: https://console.groq.com

### 5. Load the knowledge base

```bash
python scripts/load_hf_dataset.py
```

This downloads the HR policy dataset from HuggingFace and saves 50 documents into `scripts/docs/`.

---

## Usage

### Ingest documents and start chatting

```bash
python chatbot.py --ingest --docs-dir ./scripts/docs --chat
```

### Reset vector DB, re-ingest, and chat

```bash
python chatbot.py --reset --ingest --docs-dir ./scripts/docs --chat
```

### Single query (no chat loop)

```bash
python chatbot.py --query "What is the compensatory off policy?"
```

### Use FAISS instead of Chroma

```bash
python chatbot.py --ingest --docs-dir ./scripts/docs --store faiss --chat
```

### Use HuggingFace local model instead of Groq

```bash
python chatbot.py --ingest --docs-dir ./scripts/docs --backend huggingface --chat
```

### CLI Arguments

| Argument | Description | Default |
|---|---|---|
| `--ingest` | Load and index documents | False |
| `--docs-dir` | Path to documents folder | `./scripts/docs` |
| `--chat` | Start interactive chat loop | False |
| `--query` | Run a single query | None |
| `--store` | Vector store: `faiss` or `chroma` | `chroma` |
| `--backend` | LLM backend: `groq` or `huggingface` | `groq` |
| `--reset` | Wipe vector DB before ingesting | False |

---

## Tasks Implemented

### Task 1 — Document Processing (`src/document_processor.py`)
- Loads PDF, TXT, and HTML files using LangChain document loaders
- Cleans text: removes control characters, normalizes whitespace
- Splits documents into overlapping chunks using `RecursiveCharacterTextSplitter`

### Task 2 — Embedding Generation (`src/embeddings.py`)
- Uses `sentence-transformers` (`all-MiniLM-L6-v2`) — free, local, no API key
- Produces 384-dimensional normalized embeddings
- Supports batch processing with progress bar

### Task 3 — Vector Database (`src/vector_store.py`)
- Supports **FAISS** (exact inner-product search) and **Chroma** (cosine similarity)
- Persistent storage — save and reload between sessions
- Unified interface for both backends

### Task 4 — Retrieval System (`src/retriever.py`)
- Top-K similarity search over the vector store
- Optional score threshold to filter low-quality results
- Returns ranked chunks with relevance scores

### Task 5 — LLM Integration (`src/llm_integration.py`)
- **Groq backend**: Uses LLaMA 3.1 8B (open-source) via Groq cloud API
- **HuggingFace backend**: Any local text-generation or seq2seq model
- Prompt-grounded generation — LLM is instructed to use only the provided context

### Task 6 — RAG Pipeline (`src/rag_pipeline.py`)
- Combines retriever + generator into a single pipeline
- Deduplicates retrieved chunks before sending to LLM
- Returns structured `RAGResponse` with answer, sources, and query

---

## Configuration

Edit `DEFAULT_CONFIG` in `chatbot.py` to change defaults:

```python
DEFAULT_CONFIG = {
    "chunk_size": 500,          # Characters per chunk
    "chunk_overlap": 50,        # Overlap between chunks
    "embedding_model": "all-MiniLM-L6-v2",
    "vector_store": "chroma",   # "faiss" or "chroma"
    "persist_dir": "./vector_db",
    "top_k": 5,                 # Number of chunks to retrieve
    "llm_model": "llama-3.1-8b-instant",
    "llm_backend": "groq",      # "groq" or "huggingface"
    "max_tokens": 512,
}
```

---

## Example Questions

The default knowledge base uses HR policy documents. Try these:

```
What is the policy for compensatory off?
What happens if someone violates company policy?
Who should I contact for anti-bribery questions?
Can employees claim overtime without approval?
What are ethical business practices?
How often is the company policy reviewed?
Can I report corruption anonymously?
```

---

## Requirements

See `requirements.txt`. Key dependencies:

```
langchain
langchain-community
sentence-transformers
faiss-cpu
chromadb==0.4.24
groq
transformers
torch
python-dotenv
datasets
unstructured
pypdf
```

---

## Dataset

Knowledge base: `strova-ai/hr-policies-qa-dataset` from HuggingFace
- 644 rows of HR policy Q&A
- Topics: leave, overtime, anti-bribery, code of conduct, compliance
- Format: Parquet (no loading script required)

---

## Notes

- Never commit your `.env` file — it contains your API key
- The `vector_db/` folder is auto-generated and can be deleted safely
- Use `--reset` flag to wipe and re-ingest if you change your documents
- Groq provides free API access to LLaMA models at https://console.groq.com