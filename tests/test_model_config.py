import time

import model_config as mc


def setup_function():
    mc._COOLDOWN_UNTIL.clear()


def test_default_order_is_lite_first(monkeypatch):
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    assert mc.get_models()[0] == "gemini-3.5-flash-lite"


def test_env_override(monkeypatch):
    monkeypatch.setenv("GEMINI_MODELS", "a, b")
    assert mc.get_models() == ["a", "b"]


def test_daily_quota_error_puts_model_on_cooldown():
    assert mc.is_available("m")
    mc.mark_failed("m", Exception("429 RESOURCE_EXHAUSTED PerDay limit"))
    assert not mc.is_available("m")


def test_other_errors_do_not_trigger_cooldown():
    mc.mark_failed("m", Exception("500 internal error"))
    assert mc.is_available("m")


def test_per_minute_quota_cooldown_is_short():
    mc.mark_failed("m", Exception("429 RESOURCE_EXHAUSTED per minute"))
    assert 0 < mc._COOLDOWN_UNTIL["m"] - time.time() <= 61
