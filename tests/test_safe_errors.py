from safe_errors import safe_message


def test_quota_errors_become_friendly():
    message = safe_message(Exception("429 RESOURCE_EXHAUSTED key=abc"), "fallback")
    assert "usage limit" in message
    assert "abc" not in message


def test_timeouts_become_friendly():
    assert "too long" in safe_message(Exception("504 deadline exceeded"), "fallback")


def test_text_with_urls_or_keys_is_hidden():
    message = safe_message(RuntimeError("failed at https://x.test/?key=SECRET"), "Something went wrong.")
    assert message == "Something went wrong."


def test_short_plain_value_errors_are_kept():
    assert safe_message(ValueError("Only PDF files can be indexed."), "fallback") == "Only PDF files can be indexed."


def test_value_errors_with_paths_are_hidden():
    assert safe_message(ValueError("bad file /home/user/x.csv"), "fallback") == "fallback"


def test_details_are_logged_but_not_returned(capsys):
    message = safe_message(RuntimeError("secret-detail"), "fallback")
    assert message == "fallback"
    assert "secret-detail" in capsys.readouterr().out
