from pathlib import Path

import chromadb

import rag

PDF = Path(__file__).resolve().parent.parent / "evaluation" / "fixtures" / "helio_freight.pdf"


def fake_embedding(text):
    return [float(len(text) % 5), float(len(text) % 3), 1.0, 0.5]


def test_visitors_only_see_their_own_and_shared_chunks(monkeypatch, tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    monkeypatch.setattr(rag, "collection", client.get_or_create_collection("iso_test"))
    monkeypatch.setattr(rag, "get_embedding", fake_embedding)

    rag.ingest_pdf(PDF, owner="visitor_a")
    rag.ingest_pdf(PDF, owner="visitor_b")

    results = rag.search_documents("revenue", n=10, owner="visitor_a")
    assert {item["metadata"].get("owner") for item in results} == {"visitor_a"}

    assert rag.sample_is_indexed("helio_freight.pdf") is False
    rag.ingest_pdf(PDF, owner="shared")
    assert rag.sample_is_indexed("helio_freight.pdf") is True

    results = rag.search_documents("revenue", n=20, owner="visitor_a")
    assert {item["metadata"].get("owner") for item in results} == {"visitor_a", "shared"}
