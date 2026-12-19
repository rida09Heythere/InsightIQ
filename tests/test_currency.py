from agents import remove_currency_symbols


def test_removes_symbols_before_numbers():
    text = "Revenue $4,268,664.00, profit € 692,968.50, cost £5 and ₹7."
    assert remove_currency_symbols(text) == (
        "Revenue 4,268,664.00, profit 692,968.50, cost 5 and 7."
    )


def test_leaves_text_without_symbols_unchanged():
    text = "Sales grew 38.23% in June."
    assert remove_currency_symbols(text) == text


def test_keeps_symbol_not_followed_by_a_number():
    assert remove_currency_symbols("The $ sign alone stays.") == "The $ sign alone stays."
