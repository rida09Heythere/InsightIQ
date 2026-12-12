import pytest


@pytest.fixture(autouse=True)
def isolated_usage_log(tmp_path, monkeypatch):
    monkeypatch.setenv("INSIGHTIQ_USAGE_LOG", str(tmp_path / "usage.jsonl"))
