"""
RAG Pipeline — Core module that combines retriever + generator.
Handles the full flow: Query → Retrieve → Generate → Cite Sources
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from document_processor import DocumentProcessor
from embeddings import EmbeddingGenerator
from vector_store import VectorStore
from retriever import Retriever
from llm_integration import LLMIntegration


@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""
    answer: str
    sources: List[Dict[str, Any]]
    query: str


class RAGPipeline:
    """
    Full Retrieval-Augmented Generation pipeline.

    Flow: User Query → Embed Query → Retrieve Top-K Docs →
          Build Prompt → LLM Generate → Return Answer + Sources
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.top_k = self.config.get("top_k", 5)

        self.doc_processor = DocumentProcessor(
            chunk_size=self.config.get("chunk_size", 500),
            chunk_overlap=self.config.get("chunk_overlap", 50),
        )
        self.embedder = EmbeddingGenerator(
            model_name=self.config.get("embedding_model", "all-MiniLM-L6-v2")
        )
        self.vector_store = VectorStore(
            store_type=self.config.get("vector_store", "faiss"),
            persist_dir=self.config.get("persist_dir", "./vector_db"),
        )
        self.retriever = Retriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            top_k=self.top_k,
        )
        self.llm = LLMIntegration(
            model_name=self.config.get("llm_model"),
            backend=self.config.get("llm_backend", "groq"),
            max_tokens=self.config.get("max_tokens", 512),
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_documents(self, docs_dir: str) -> int:
        """
        Load, chunk, embed, and store all documents in docs_dir.
        Returns the total number of chunks stored.
        """
        print(f"[RAG] Loading documents from: {docs_dir}")
        documents = self.doc_processor.load_directory(docs_dir)

        if not documents:
            print("[RAG] No documents found — check your docs directory.")
            return 0

        print(f"[RAG] Splitting {len(documents)} documents into chunks …")
        chunks = self.doc_processor.split_documents(documents)
        print(f"[RAG] Created {len(chunks)} chunks.")

        print("[RAG] Generating embeddings …")
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        print("[RAG] Storing embeddings in vector store …")
        self.vector_store.add(chunks, embeddings)
        print(f"[RAG] Ingestion complete — {len(chunks)} chunks indexed.")
        return len(chunks)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, user_query: str) -> RAGResponse:
        """
        Answer a user question using retrieved context only.
        """
        if not user_query.strip():
            raise ValueError("Query cannot be empty.")

        # 1. Retrieve relevant chunks
        retrieved = self.retriever.retrieve(user_query)
        if not retrieved:
            return RAGResponse(
                answer="I could not find relevant information in the knowledge base.",
                sources=[],
                query=user_query,
            )

        # 2. Build context string — deduplicate by text content
        seen_texts: set = set()
        unique_chunks = []
        for chunk in retrieved:
            txt = chunk["text"]
            if txt not in seen_texts:
                seen_texts.add(txt)
                unique_chunks.append(chunk)

        context_parts = []
        for i, chunk in enumerate(unique_chunks, 1):
            source = chunk["metadata"].get("source", "Unknown")
            context_parts.append(f"[Source {i}: {source}]\n{chunk['text']}")
        context = "\n\n".join(context_parts)

        # 3. Generate answer
        answer = self.llm.generate(query=user_query, context=context)

        # 4. Build source list
        sources = [
            {
                "index": i,
                "source": chunk["metadata"].get("source", "Unknown"),
                "page": chunk["metadata"].get("page", None),
                "score": chunk.get("score", None),
                "excerpt": (
                    chunk["text"][:200] + "…"
                    if len(chunk["text"]) > 200
                    else chunk["text"]
                ),
            }
            for i, chunk in enumerate(unique_chunks, 1)
        ]

        return RAGResponse(answer=answer, sources=sources, query=user_query)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        """Persist the vector store to disk."""
        self.vector_store.save()
        print("[RAG] Vector store saved.")

    def load(self):
        """Load a previously persisted vector store from disk."""
        self.vector_store.load()
        print("[RAG] Vector store loaded.")