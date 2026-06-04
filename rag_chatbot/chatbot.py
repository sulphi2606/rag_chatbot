"""
chatbot.py — Command-line interface for the RAG chatbot.
"""

import argparse
import sys
import os
from dotenv import load_dotenv

load_dotenv()  # Load GROQ_API_KEY from .env file — never hardcode keys!

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from rag_pipeline import RAGPipeline

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
DEFAULT_CONFIG = {
    "chunk_size": 500,
    "chunk_overlap": 50,
    "embedding_model": "all-MiniLM-L6-v2",
    "vector_store": "chroma",
    "persist_dir": "./vector_db",
    "top_k": 5,
    "llm_model": "llama-3.1-8b-instant",
    "llm_backend": "groq",
    "max_tokens": 512,
}


def print_separator(char="─", width=60):
    print(char * width)


def display_response(response):
    print_separator()
    print("🤖 Answer:\n")
    print(response.answer)
    print()

    if response.sources:
        print("📚 Sources:\n")
        for src in response.sources:
            print(f"[{src['index']}] {src['source']}")
            if src.get("page"):
                print(f"    Page: {src['page']}")
            if src.get("score") is not None:
                print(f"    Score: {src['score']:.3f}")
            print(f"    → {src['excerpt']}")
            print()

    print_separator()


def main():
    parser = argparse.ArgumentParser(description="RAG Chatbot CLI")
    parser.add_argument("--ingest", action="store_true", help="Ingest documents into vector store")
    parser.add_argument("--docs-dir", default="./scripts/docs", help="Path to documents directory")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat")
    parser.add_argument("--query", type=str, help="Single query mode")
    parser.add_argument("--store", choices=["faiss", "chroma"], default="chroma")
    parser.add_argument("--backend", choices=["groq", "huggingface"], default="groq")
    parser.add_argument("--reset", action="store_true", help="Delete vector DB and re-ingest fresh")
    args = parser.parse_args()

    # Validate API key early
    if args.backend == "groq" and not os.environ.get("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY is not set. Add it to a .env file.")
        sys.exit(1)

    config = {**DEFAULT_CONFIG, "vector_store": args.store, "llm_backend": args.backend}

    print("\n🤖 RAG Chatbot — Knowledge Base QA")
    print_separator("═")

    # Optional: wipe vector DB before re-ingesting
    if args.reset:
        import shutil
        persist_dir = config["persist_dir"]
        if os.path.exists(persist_dir):
            shutil.rmtree(persist_dir)
            print(f"[RESET] Deleted vector store at: {persist_dir}")

    pipeline = RAGPipeline(config=config)

    if args.ingest:
        if not os.path.isdir(args.docs_dir):
            print(f"[ERROR] Docs directory not found: {args.docs_dir}")
            sys.exit(1)
        n = pipeline.ingest_documents(args.docs_dir)
        pipeline.save()
        print(f"\n✅ Ingested {n} chunks successfully.\n")
    else:
        pipeline.load()

    if args.query:
        response = pipeline.query(args.query)
        display_response(response)
        return

    if args.chat:
        print("\nType your question. Type 'exit' to stop.\n")
        print_separator()
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            try:
                print("\n🤖 Thinking...\n")
                response = pipeline.query(user_input)
                display_response(response)
            except Exception as exc:
                print(f"[ERROR] {exc}\n")


if __name__ == "__main__":
    main()