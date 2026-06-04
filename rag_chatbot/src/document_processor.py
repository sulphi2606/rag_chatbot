"""
Document Processor — Task 1
Loads PDF, TXT, and HTML documents, cleans text, and splits into chunks.
"""

import os
import re
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredHTMLLoader,
)


class DocumentProcessor:
    """
    Handles loading and chunking of documents.

    Supported formats: .pdf, .txt, .html / .htm
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load a single file and return a list of page-level document dicts.
        Each dict has keys: ``text``, ``metadata``.
        """
        ext = os.path.splitext(file_path)[1].lower()
        loaders = {
            ".pdf":  PyPDFLoader,
            ".txt":  TextLoader,
            ".html": UnstructuredHTMLLoader,
            ".htm":  UnstructuredHTMLLoader,
        }
        loader_cls = loaders.get(ext)
        if loader_cls is None:
            raise ValueError(f"Unsupported file type: {ext}")

        loader = loader_cls(file_path)
        pages = loader.load()

        documents = []
        for page in pages:
            cleaned = self._clean_text(page.page_content)
            if cleaned:
                documents.append(
                    {
                        "text": cleaned,
                        "metadata": {
                            "source": os.path.basename(file_path),
                            "file_path": file_path,
                            **page.metadata,
                        },
                    }
                )
        return documents

    def load_directory(self, directory: str) -> List[Dict[str, Any]]:
        """
        Recursively load all supported documents from *directory*.
        """
        documents = []
        supported = {".pdf", ".txt", ".html", ".htm"}
        for root, _, files in os.walk(directory):
            for fname in files:
                if os.path.splitext(fname)[1].lower() in supported:
                    fpath = os.path.join(root, fname)
                    try:
                        docs = self.load_file(fpath)
                        documents.extend(docs)
                        print(f"  Loaded: {fpath} ({len(docs)} pages)")
                    except Exception as exc:
                        print(f"  [WARN] Could not load {fpath}: {exc}")
        return documents

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def split_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Split page-level documents into smaller chunks.
        Each chunk inherits the parent document's metadata.
        """
        chunks = []
        for doc in documents:
            splits = self.splitter.split_text(doc["text"])
            for i, split_text in enumerate(splits):
                chunks.append(
                    {
                        "text": split_text,
                        "metadata": {
                            **doc["metadata"],
                            "chunk_index": i,
                        },
                    }
                )
        return chunks

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove noise: extra whitespace, control characters, etc."""
        # Replace form feeds / carriage returns
        text = text.replace("\f", "\n").replace("\r", "\n")
        # Collapse multiple blank lines into one
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Strip leading / trailing whitespace
        text = text.strip()
        # Remove non-printable characters (except common ones)
        text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", "", text)
        return text
    
    