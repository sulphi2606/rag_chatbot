"""
Vector Store — Task 3
Stores and retrieves embeddings using FAISS or Chroma.
"""

import os
import json
import pickle
from typing import List, Dict, Any, Optional
import numpy as np


class VectorStore:
    """
    Unified interface to FAISS or Chroma vector databases.

    Usage:
        store = VectorStore(store_type="faiss", persist_dir="./vector_db")
        store.add(chunks, embeddings)
        results = store.search(query_embedding, top_k=5)
        store.save()
    """

    def __init__(self, store_type: str = "faiss", persist_dir: str = "./vector_db"):
        self.store_type = store_type.lower()
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        if self.store_type == "faiss":
            self._store = FAISSStore(persist_dir)
        elif self.store_type == "chroma":
            self._store = ChromaStore(persist_dir)
        else:
            raise ValueError(f"Unknown store_type: {store_type}. Choose 'faiss' or 'chroma'.")

    def add(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray):
        self._store.add(chunks, embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        return self._store.search(query_embedding, top_k)

    def save(self):
        self._store.save()

    def load(self):
        self._store.load()

    def __len__(self):
        return len(self._store)


# ---------------------------------------------------------------------------
# FAISS backend
# ---------------------------------------------------------------------------

class FAISSStore:
    """FAISS-based vector store with metadata stored alongside."""

    def __init__(self, persist_dir: str):
        import faiss  # lazy import — only needed if store_type="faiss"
        self.faiss = faiss
        self.persist_dir = persist_dir
        self.index: Optional[Any] = None
        self.chunks: List[Dict[str, Any]] = []

    def add(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray):
        dim = embeddings.shape[1]
        if self.index is None:
            # IndexFlatIP — exact inner-product search (works with normalized embeddings)
            self.index = self.faiss.IndexFlatIP(dim)

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None or len(self.chunks) == 0:
            return []

        q = query_embedding.reshape(1, -1).astype(np.float32)
        top_k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def save(self):
        import faiss
        faiss.write_index(self.index, os.path.join(self.persist_dir, "faiss.index"))
        with open(os.path.join(self.persist_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[FAISS] Saved {len(self.chunks)} chunks to {self.persist_dir}")

    def load(self):
        import faiss
        index_path = os.path.join(self.persist_dir, "faiss.index")
        chunks_path = os.path.join(self.persist_dir, "chunks.pkl")
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            self.index = faiss.read_index(index_path)
            with open(chunks_path, "rb") as f:
                self.chunks = pickle.load(f)
            print(f"[FAISS] Loaded {len(self.chunks)} chunks from {self.persist_dir}")
        else:
            print("[FAISS] No saved index found — starting fresh.")

    def __len__(self):
        return len(self.chunks)


# ---------------------------------------------------------------------------
# Chroma backend
# ---------------------------------------------------------------------------

class ChromaStore:
    """Chroma-based vector store."""

    COLLECTION_NAME = "rag_knowledge_base"

    def __init__(self, persist_dir: str):
        import chromadb  # lazy import
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray):
        ids = [f"chunk_{self.collection.count() + i}" for i in range(len(chunks))]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "score": 1 - dist,  # cosine distance → similarity
                }
            )
        return chunks

    def save(self):
        # Chroma with PersistentClient auto-saves
        print("[Chroma] Data is persisted automatically.")

    def load(self):
        print(f"[Chroma] Collection '{self.COLLECTION_NAME}' has {self.collection.count()} items.")

    def __len__(self):
        return self.collection.count()