import types

import pytest

import model_config as mc


def make_client(fn):
    return types.SimpleNamespace(models=types.SimpleNamespace(generate_content=fn))


def test_success_is_logged():
    client = make_client(lambda **kw: "response")
    assert mc.logged_generate(client, model="m1", contents="x") == "response"
    assert mc.usage_today() == {"m1": {"ok": 1, "failed": 0}}


def test_failure_is_logged_and_reraised():
    def boom(**kw):
        raise Exception("429 RESOURCE_EXHAUSTED")

    with pytest.raises(Exception):
        mc.logged_generate(make_client(boom), model="m2", contents="x")
    assert mc.usage_today() == {"m2": {"ok": 0, "failed": 1}}


def test_no_log_file_means_no_usage():
    assert mc.usage_today() == {}
