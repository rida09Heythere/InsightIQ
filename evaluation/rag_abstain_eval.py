"""Check that the RAG system declines to answer when the document has no answer.

Uses a temporary vector store (the real chroma_db is untouched).
Makes a few generation calls, so it uses a little API quota.
"""
import tempfile
from pathlib import Path

import chromadb

import rag

PDF_PATH = Path(__file__).resolve().parent / "fixtures" / "helio_freight.pdf"

# Questions the document cannot answer. Several are near-misses on purpose.
UNANSWERABLE = [
    "What is the chief executive's phone number?",
    "How many customers does the company have?",
    "What was the revenue in fiscal year 2022?",
    "What does Route Optimizer cost per month?",
    "In which city is the company's New York office?",
]

# Controls the document can answer: (question, text the answer should contain)
CONTROLS = [
    ("Where was the company founded?", "lisbon"),
    ("How much does Cargo Tracker Pro cost per month?", "49"),
]

DECLINE_MARKERS = [
    "no mention", "does not", "do not", "doesn't", "not mention", "not provided",
    "not specified", "not stated", "no information", "not available",
    "not contain", "cannot", "can't", "unable", "insufficient",
    "not include", "not explicitly",
]


def looks_like_decline(answer):
    text = answer.lower()
    return any(marker in text for marker in DECLINE_MARKERS)


def is_service_error(answer):
    return answer.startswith("InsightIQ could not generate")


def run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        client = chromadb.PersistentClient(path=tmp)
        rag.collection = client.get_or_create_collection(name="eval_abstain")
        print(rag.ingest_pdf(PDF_PATH), "\n")

        declined = 0
        errors = 0
        print("=== UNANSWERABLE QUESTIONS (should decline) ===")
        for question in UNANSWERABLE:
            answer = rag.answer_question(question)
            if is_service_error(answer):
                errors += 1
                status = "ERROR"
            elif looks_like_decline(answer):
                declined += 1
                status = "DECLINED"
            else:
                status = "CHECK"
            print(f"\n[{status}] {question}\n{answer}\n{'-' * 60}")

        answered = 0
        print("\n=== CONTROL QUESTIONS (should answer correctly) ===")
        for question, expected in CONTROLS:
            answer = rag.answer_question(question)
            if is_service_error(answer):
                errors += 1
                status = "ERROR"
            elif expected in answer.lower():
                answered += 1
                status = "CORRECT"
            else:
                status = "CHECK"
            print(f"\n[{status}] {question}\n{answer}\n{'-' * 60}")

    print("\nSummary (automatic screening; read the answers above to confirm):")
    print(f"Unanswerable declined: {declined}/{len(UNANSWERABLE)}")
    print(f"Controls answered correctly: {answered}/{len(CONTROLS)}")
    if errors:
        print(f"Service errors (quota/timeouts): {errors} - rerun later for a clean result")


if __name__ == "__main__":
    run()