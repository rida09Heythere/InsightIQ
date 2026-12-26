"""Headless smoke tests for the Streamlit app. No browser, no Gemini calls."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def new_app():
    return AppTest.from_file(APP_PATH, default_timeout=60)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("INSIGHTIQ_PASSCODE", raising=False)
    monkeypatch.delenv("INSIGHTIQ_MAX_AI_CALLS", raising=False)


def test_app_starts_without_errors():
    at = new_app().run()
    assert not at.exception


def test_sample_dataset_button_loads_data():
    at = new_app().run()
    at.sidebar.radio[0].set_value("Business Analytics").run()
    at.button(key="use_sample_dataset").click().run()
    assert not at.exception
    assert at.session_state["analytics_filename"] == "sample_sales.csv"
    assert len(at.session_state["analytics_df"]) > 0


def test_passcode_locks_app_until_correct_code(monkeypatch):
    monkeypatch.setenv("INSIGHTIQ_PASSCODE", "letmein")
    at = new_app().run()
    assert len(at.sidebar.radio) == 0

    at.text_input(key="passcode_input").input("wrong").run()
    assert len(at.error) == 1
    assert len(at.sidebar.radio) == 0

    at.text_input(key="passcode_input").input("letmein").run()
    assert at.session_state["authenticated"] is True
    assert len(at.sidebar.radio) == 1


def test_ai_call_limit_blocks_before_any_gemini_call(monkeypatch):
    monkeypatch.setenv("INSIGHTIQ_MAX_AI_CALLS", "0")
    at = new_app().run()
    at.text_input(key="document_question").input("What is this?").run()
    at.button(key="ask_document").click().run()
    assert any("Demo limit reached" in e.value for e in at.error)


def test_visitor_id_only_exists_when_isolation_is_on(monkeypatch):
    monkeypatch.delenv("INSIGHTIQ_ISOLATE_UPLOADS", raising=False)
    at = new_app().run()
    assert "visitor_id" not in at.session_state

    monkeypatch.setenv("INSIGHTIQ_ISOLATE_UPLOADS", "1")
    at = new_app().run()
    assert len(at.session_state["visitor_id"]) == 32
