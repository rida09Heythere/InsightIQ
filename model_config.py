"""One place to set which Gemini models InsightIQ tries, in order."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# Lite models first: they have a much larger free daily allowance.
DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
]


def get_models():
    """Return the model order; GEMINI_MODELS in .env (comma-separated) overrides it."""
    raw = os.getenv("GEMINI_MODELS", "")
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or DEFAULT_MODELS


GENERATION_MODELS = get_models()


# ---- Quota cooldown: skip a model for a while after it reports "out of quota" ----
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

_COOLDOWN_UNTIL = {}


def _seconds_until_pacific_midnight():
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int((reset - now).total_seconds())


def is_available(model):
    return time.time() >= _COOLDOWN_UNTIL.get(model, 0)


def mark_failed(model, error):
    """After a quota (429) error, skip the model: until the daily reset if the
    message says per-day, otherwise for 60 seconds."""
    text = str(error).lower().replace(" ", "")
    if "429" not in text and "resource_exhausted" not in text:
        return
    seconds = _seconds_until_pacific_midnight() if "perday" in text else 60
    _COOLDOWN_UNTIL[model] = time.time() + seconds
