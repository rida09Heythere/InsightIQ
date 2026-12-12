import types

import pytest

import model_config
import rag


def test_empty_text_gives_no_chunks():
    assert rag.split_into_chunks("   ") == []


def test_chunks_respect_size_limit():
    chunks = rag.split_into_chunks(("word " * 1000).strip())
    assert len(chunks) > 1
    assert max(len(c) for c in chunks) <= rag.CHUNK_SIZE


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        rag.split_into_chunks("abc", chunk_size=100, overlap=100)


def test_non_string_rejected():
    with pytest.raises(TypeError):
        rag.split_into_chunks(123)


def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.setattr(rag, "client", None)
    assert rag.generate_answer("hi") == "The AI service is not configured."


def test_all_models_failing_gives_friendly_message(monkeypatch):
    monkeypatch.setattr(model_config, "_COOLDOWN_UNTIL", {})

    def fake(**kw):
        raise Exception("429 RESOURCE_EXHAUSTED")

    fake_client = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=fake))
    monkeypatch.setattr(rag, "client", fake_client)
    message = rag.generate_answer("hi")
    assert "could not generate an answer" in message
    assert "429" not in message
