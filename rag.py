import os
import re
import hashlib
import uuid
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

# The app should still start without a key; AI features report it when used.
client = (
    genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(timeout=60000)
    )
    if API_KEY
    else None
)

BASE_DIR = Path(__file__).resolve().parent

db = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = db.get_or_create_collection(
    name="insightiq_documents"
)

from model_config import GENERATION_MODELS, is_available, mark_failed, logged_generate
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def get_embedding(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Embedding text cannot be empty.")

    if client is None:
        raise ValueError("The AI service is not configured.")

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )

    if not result.embeddings:
        raise ValueError("Gemini returned no embedding.")

    return result.embeddings[0].values


def split_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    text = text.strip()

    if not text:
        return []

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Chunk size must be positive and overlap smaller "
            "than chunk size."
        )

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def create_chunk_id(
    document_id,
    version_id,
    page_number,
    chunk_index
):
    unique_key = (
        f"{document_id}:{version_id}:"
        f"{page_number}:{chunk_index}"
    )

    return hashlib.sha256(
        unique_key.encode("utf-8")
    ).hexdigest()


def add_document(
    text,
    source,
    page_number=None,
    document_id=None,
    version_id="manual",
    owner=None
):
    chunks = split_into_chunks(text)

    if not chunks:
        return 0

    document_id = document_id or hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for index, chunk in enumerate(chunks):
        chunk_id = create_chunk_id(
            document_id,
            version_id,
            page_number,
            index
        )

        metadata = {
            "source": source,
            "document_id": document_id,
            "version_id": version_id,
            "chunk": index + 1
        }

        if page_number is not None:
            metadata["page"] = page_number

        if owner is not None:
            metadata["owner"] = owner

        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append(metadata)
        embeddings.append(get_embedding(chunk))

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def ingest_pdf(pdf_path, owner=None):
    """Index a PDF without deleting the newly indexed version."""

    pdf_path = Path(pdf_path)

    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files can be indexed.")

    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            extracted_pages.append((page_number, page_text))

    if not extracted_pages:
        return (
            "No extractable text found. The PDF may be scanned. "
            "Existing indexed data was preserved."
        )

    source = pdf_path.name

    identity = str(pdf_path.resolve())

    if owner is not None:
        identity = f"{identity}|{owner}"

    document_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    version_id = uuid.uuid4().hex

    # IMPORTANT:
    # Capture old IDs BEFORE indexing the new version.
    existing = collection.get(
        where={"source": source},
        include=["metadatas"]
    )

    old_ids = []

    for chunk_id, metadata in zip(
        existing.get("ids", []),
        existing.get("metadatas", [])
    ):
        metadata = metadata or {}

        old_document_id = metadata.get("document_id")

        if (
            old_document_id == document_id
            or old_document_id is None
        ):
            old_ids.append(chunk_id)

    staged_ids = []
    total_chunks = 0

    try:
        for page_number, page_text in extracted_pages:

            chunks = split_into_chunks(page_text)

            # Record all IDs before attempting insertion.
            for index in range(len(chunks)):
                staged_ids.append(
                    create_chunk_id(
                        document_id,
                        version_id,
                        page_number,
                        index
                    )
                )

            total_chunks += add_document(
                page_text,
                source=source,
                page_number=page_number,
                document_id=document_id,
                version_id=version_id,
                owner=owner
            )

        if total_chunks == 0:
            raise ValueError("No indexable text was found.")

    except Exception:
        # Remove only the failed indexing attempt.
        if staged_ids:
            collection.delete(ids=staged_ids)

        raise

    # Delete only IDs that existed before this indexing attempt.
    cleanup_warning = ""

    if old_ids:
        try:
            collection.delete(ids=old_ids)

        except Exception as error:
            cleanup_warning = (
                f"\nWarning: New version indexed, but old-version "
                f"cleanup failed: {error}"
            )

    return (
        f"Successfully indexed {source}: {total_chunks} chunks "
        f"from {len(reader.pages)} pages. "
        f"Previous version chunks removed: {len(old_ids)}."
        f"{cleanup_warning}"
    )


def search_documents(question, n=5, owner=None):
    if not isinstance(question, str) or not question.strip():
        return []

    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("Retrieval limit must be a positive integer.")

    total_documents = collection.count()

    if total_documents == 0:
        return []

    embedding = get_embedding(question)

    query_args = {}

    if owner is not None:
        query_args["where"] = {"owner": {"$in": [owner, "shared"]}}

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(n, total_documents),
        **query_args
    )

    retrieved = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    for chunk_id, document, metadata in zip(
        ids,
        documents,
        metadatas
    ):
        retrieved.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata or {}
        })

    return retrieved


def generate_answer(prompt):
    if client is None:
        return "The AI service is not configured."

    errors = []

    for model in GENERATION_MODELS:
        if not is_available(model):
            errors.append(f"{model}: skipped (recently out of quota)")
            continue

        try:
            print(
                f"InsightIQ: Trying {model}...",
                flush=True
            )

            response = logged_generate(
                client,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=3000
                )
            )

            answer = response.text

            if answer and answer.strip():
                print(
                    f"InsightIQ: Successfully generated using {model}.",
                    flush=True
                )

                return answer.strip()

            errors.append(f"{model}: Empty response")

        except Exception as error:
            errors.append(f"{model}: {error}")
            mark_failed(model, error)

            print(
                f"InsightIQ: {model} failed: {error}",
                flush=True
            )

            error_text = str(error).lower()

            permanent_errors = (
                "401",
                "403",
                "api key not valid",
                "invalid_argument",
                "400 bad request"
            )

            if any(term in error_text for term in permanent_errors):
                break

    return (
        "InsightIQ could not generate an answer right now. "
        "The AI service may be busy or over its usage limit. "
        "Please try again later."
    )


def answer_question(question, owner=None):
    if not isinstance(question, str) or not question.strip():
        return "Please enter a valid question."

    retrieved = search_documents(question, owner=owner)

    if not retrieved:
        return "No documents are available to answer this question."

    context_parts = []

    for item in retrieved:
        metadata = item["metadata"]

        source = re.sub(
            r"^[0-9a-f]{20}_",
            "",
            metadata.get("source", "Unknown"),
        )
        page = metadata.get("page")

        citation = f"Source: {source}"

        if page is not None:
            citation += f", page {page}"

        context_parts.append(
            f"{citation}\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are InsightIQ, a document understanding and business
intelligence assistant.

Answer the user's question using the supplied document context.

DOCUMENT UNDERSTANDING RULES:
- Interpret headings, titles, tables, captions, URLs, usernames,
  labels, and surrounding text as meaningful evidence.
- Connect related information across passages when supported.
- Answer directly when sufficient evidence exists.
- Explain uncertainty instead of presenting assumptions as facts.
- If evidence is insufficient, explain what is missing.
- Never fabricate names, dates, statistics, or details.
- Cite the source filename and page number when available.

CONTEXT:
{context}

QUESTION:
{question}
"""

    return generate_answer(prompt)


def sample_is_indexed(source_name):
    """Return True if a shared sample document with this name is already indexed."""
    found = collection.get(
        where={"$and": [{"source": source_name}, {"owner": "shared"}]},
        limit=1,
    )
    return bool(found.get("ids"))


if __name__ == "__main__":
    sample_path = (
        BASE_DIR / "data" / "documents" / "company.txt"
    )

    if sample_path.exists():
        sample_text = sample_path.read_text(encoding="utf-8")

        count = add_document(
            sample_text,
            source=sample_path.name
        )

        print(f"Sample document indexed into {count} chunks.")

    else:
        print("Sample document not found.")

    print("\nInsightIQ RAG pipeline is ready.")