"""
load_hf_dataset.py
Loads the strova-ai/hr-policies-qa-dataset from HuggingFace.
This is a confirmed Parquet dataset with 644 rows of real HR policy content.
Extracts the assistant's policy answers as paragraph-style documents.
"""

import os
import sys
from datasets import load_dataset

# ------------------------------------------------------------------
# DATASET CONFIG
# ------------------------------------------------------------------
DATASET_NAME = "strova-ai/hr-policies-qa-dataset"
SPLIT        = "train"
MAX_DOCS     = 50
OUTPUT_DIR   = "./scripts/docs"
# ------------------------------------------------------------------


def extract_text(row):
    """
    Each row has a 'messages' list with roles: system, user, assistant.
    We extract the user question + assistant answer as one paragraph.
    This gives RAG rich HR policy context to search over.
    """
    messages = row.get("messages", [])
    question = ""
    answer = ""
    for msg in messages:
        if msg.get("role") == "user":
            question = msg.get("content", "").strip()
        elif msg.get("role") == "assistant":
            answer = msg.get("content", "").strip()

    if question and answer:
        return f"Q: {question}\nA: {answer}"
    return answer or question


def clean_text(text):
    """Remove encoding issues and extra whitespace."""
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\r", " ")
    text = " ".join(text.split())
    text = text.encode("ascii", errors="ignore").decode("ascii")
    return text.strip()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading dataset: {DATASET_NAME}...")

    try:
        dataset = load_dataset(DATASET_NAME, split=SPLIT)
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        print("Check your internet connection and try again.")
        sys.exit(1)

    print(f"Loaded {len(dataset)} rows.")
    print(f"Fields: {dataset.column_names}")
    print(f"Saving up to {MAX_DOCS} documents to '{OUTPUT_DIR}'...\n")

    saved = 0
    seen = set()

    for row in dataset:
        if saved >= MAX_DOCS:
            break

        text = extract_text(row)
        text = clean_text(text)

        if len(text) < 50 or text in seen:
            continue

        seen.add(text)

        filename = os.path.join(OUTPUT_DIR, f"doc_{saved:03d}.txt")
        with open(filename, "w", encoding="ascii", errors="ignore") as f:
            f.write(text)

        print(f"  Saved: doc_{saved:03d}.txt ({len(text)} chars)")
        saved += 1

    print(f"\n✅ Saved {saved} HR policy documents to '{OUTPUT_DIR}/'")
    print("\nNext step:")
    print("  python chatbot.py --reset --ingest --docs-dir ./scripts/docs --chat")


if __name__ == "__main__":
    main()