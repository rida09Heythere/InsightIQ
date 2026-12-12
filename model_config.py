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


# ---- AI usage log: one JSON line per generation call ----
import json
from datetime import timezone


def _usage_log_path():
    custom = os.getenv("INSIGHTIQ_USAGE_LOG")
    if custom:
        return Path(custom)
    return Path(__file__).resolve().parent / "logs" / "ai_usage.jsonl"


def _pacific_today():
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")


def log_call(model, ok, seconds, reason=""):
    try:
        path = _usage_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "day": _pacific_today(),
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": model,
            "ok": bool(ok),
            "seconds": round(seconds, 2),
            "reason": reason,
        }
        with path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def logged_generate(client, **kwargs):
    """Call client.models.generate_content and record the model, time and outcome."""
    model = kwargs.get("model", "unknown")
    start = time.time()
    try:
        response = client.models.generate_content(**kwargs)
    except Exception as exc:
        text = str(exc).lower()
        quota = "429" in text or "resource_exhausted" in text
        log_call(model, False, time.time() - start, "quota" if quota else type(exc).__name__)
        raise
    log_call(model, True, time.time() - start)
    return response


def usage_today():
    """Return {model: {"ok": n, "failed": n}} for today's Pacific day."""
    counts = {}
    path = _usage_log_path()
    if not path.exists():
        return counts
    today = _pacific_today()
    try:
        with path.open() as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if entry.get("day") != today:
                    continue
                bucket = counts.setdefault(entry.get("model", "?"), {"ok": 0, "failed": 0})
                bucket["ok" if entry.get("ok") else "failed"] += 1
    except OSError:
        pass
    return counts
