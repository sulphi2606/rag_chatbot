"""
Retriever — Task 4
Top-K similarity search over the vector store.
"""

from typing import List, Dict, Any
import numpy as np

from embeddings import EmbeddingGenerator
from vector_store import VectorStore


class Retriever:
    """
    Retrieves the most relevant document chunks for a given query.

    Steps:
      1. Embed the query using the same model used during ingestion.
      2. Perform top-K similarity search in the vector store.
      3. Optionally apply a score threshold to filter low-quality results.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingGenerator,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Return the top-K most relevant chunks for *query*.

        Results are ordered by descending relevance score.
        Chunks with score < score_threshold are dropped.
        """
        # 1. Embed query
        query_embedding: np.ndarray = self.embedder.embed_query(query)

        # 2. Search vector store
        results = self.vector_store.search(query_embedding, top_k=self.top_k)

        # 3. Filter by threshold
        if self.score_threshold > 0:
            results = [r for r in results if r.get("score", 0) >= self.score_threshold]

        return results