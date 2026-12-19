"""Measure RAG retrieval accuracy on a synthetic PDF with known facts on known pages.

Uses a temporary vector store, so the real chroma_db is never modified.
Makes embedding calls only (no generation calls).
"""
import tempfile
from pathlib import Path

import chromadb

import rag

PDF_PATH = Path(__file__).resolve().parent / "fixtures" / "helio_freight.pdf"
TOP_K = 3

# (question, page that contains the answer)
QUESTIONS = [
    ("Where was the company founded?", 1),
    ("Who is the chief executive?", 1),
    ("How many people work at the company?", 1),
    ("How much does Cargo Tracker Pro cost?", 2),
    ("Which product displays live vehicle positions?", 2),
    ("What was the revenue in fiscal year 2023?", 3),
    ("What is the biggest expense category?", 3),
    ("How many days a week can staff work from home?", 4),
    ("How long do customers have to request a refund?", 4),
    ("When is customer support available?", 4),
    ("How many electric vans are in the fleet?", 5),
    ("By what year does the company aim for net zero emissions?", 5),
]


def run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        client = chromadb.PersistentClient(path=tmp)
        rag.collection = client.get_or_create_collection(name="eval_documents")

        print(rag.ingest_pdf(PDF_PATH))
        print(f"Chunks in temporary store: {rag.collection.count()}\n")

        ranks = []
        for question, expected_page in QUESTIONS:
            results = rag.search_documents(question, n=TOP_K)
            pages = [item["metadata"].get("page") for item in results]
            rank = pages.index(expected_page) + 1 if expected_page in pages else None
            ranks.append(rank)
            status = f"rank {rank}" if rank else "MISS"
            print(f"[{status:>6}] expected p{expected_page}, got {pages}  |  {question}")

    total = len(ranks)
    hit1 = sum(1 for r in ranks if r == 1)
    hit_k = sum(1 for r in ranks if r is not None)
    mrr = sum(1 / r for r in ranks if r) / total

    print(f"\nQuestions: {total}")
    print(f"Hit@1: {hit1}/{total} = {hit1 / total:.0%}")
    print(f"Hit@{TOP_K}: {hit_k}/{total} = {hit_k / total:.0%}")
    print(f"MRR: {mrr:.3f}")


if __name__ == "__main__":
    run()