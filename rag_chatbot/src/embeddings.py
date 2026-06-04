"""
Embedding Generator — Task 2
Converts text chunks into dense vector representations.
Uses Sentence Transformers (free, local, no API key required).
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Wraps a SentenceTransformer model to produce text embeddings.

    Default model: ``all-MiniLM-L6-v2``
    - 384-dimensional embeddings
    - Fast, lightweight, good quality for retrieval tasks
    - Runs fully locally — no API key needed

    Alternatives (set via config):
    - ``all-mpnet-base-v2``        → higher quality, slower
    - ``multi-qa-MiniLM-L6-cos-v1``→ tuned for QA retrieval
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        print(f"[Embedder] Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Embedding dimension: {self.dimension}")

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of texts.
        Returns a 2D numpy array of shape (len(texts), dimension).
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=True,   # cosine similarity → dot product
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.
        Returns a 1D numpy array of shape (dimension,).
        """
        return self.embed_texts([query])[0]