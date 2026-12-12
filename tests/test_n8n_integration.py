import requests

import n8n_integration as n8n

PAYLOAD = {"source": "InsightIQ", "event": "business_report"}


class FakeResponse:
    def __init__(self, status=200, data=None, bad_json=False):
        self.status_code = status
        self.ok = status < 400
        self.text = "plain text"
        self._data = data or {}
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._data


def configure(monkeypatch):
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://example.test/hook")
    monkeypatch.setenv("N8N_WEBHOOK_SECRET", "secret")


def test_not_configured(monkeypatch):
    monkeypatch.delenv("N8N_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("N8N_WEBHOOK_SECRET", raising=False)
    result = n8n.send_report_to_n8n(PAYLOAD)
    assert result["configured"] is False
    assert result["success"] is False


def test_success_sends_secret_header_and_long_timeout(monkeypatch):
    configure(monkeypatch)
    seen = {}

    def fake_post(url, json, headers, timeout):
        seen.update(headers=headers, timeout=timeout)
        return FakeResponse(200, {"email_sent": True})

    monkeypatch.setattr(n8n.requests, "post", fake_post)
    result = n8n.send_report_to_n8n(PAYLOAD)
    assert result["success"] is True and result["status_code"] == 200
    assert seen["headers"]["x-insightiq-key"] == "secret"
    assert seen["timeout"] >= 30


def test_server_error_is_reported(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(n8n.requests, "post", lambda *a, **kw: FakeResponse(500, {"email_sent": False}))
    result = n8n.send_report_to_n8n(PAYLOAD)
    assert result["success"] is False and result["status_code"] == 500


def test_non_json_response_is_handled(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(n8n.requests, "post", lambda *a, **kw: FakeResponse(200, bad_json=True))
    result = n8n.send_report_to_n8n(PAYLOAD)
    assert "message" in result["response"]


def test_connection_error_does_not_crash(monkeypatch):
    configure(monkeypatch)

    def boom(*a, **kw):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(n8n.requests, "post", boom)
    result = n8n.send_report_to_n8n(PAYLOAD)
    assert result["success"] is False
    assert "status_code" not in result
