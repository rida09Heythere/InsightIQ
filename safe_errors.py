"""Turn internal exceptions into short messages that are safe to show visitors."""

_SUSPICIOUS = ("http", "key", "token", "secret", "password", "/", "\\")


def safe_message(exc, fallback):
    """Return a short message for a visitor; the real error goes to the terminal only."""
    detail = f"{type(exc).__name__}: {exc}"
    print(f"[error] {fallback} | {detail[:300]}", flush=True)

    if type(exc).__name__ == "DemoLimitReached":
        return str(exc)

    text = str(exc).lower()
    compact = text.replace(" ", "")
    if "429" in text or "resource_exhausted" in compact or "quota" in text:
        return "The AI service is busy or over its usage limit. Please try again later."
    if "504" in text or "deadline" in text or "timed out" in text or "timeout" in text:
        return "The AI service took too long to respond. Please try again."
    if isinstance(exc, ValueError):
        message = str(exc).strip()
        lowered = message.lower()
        if 0 < len(message) <= 160 and not any(w in lowered for w in _SUSPICIOUS):
            return message
    return fallback
