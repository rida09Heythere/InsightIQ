"""Screen an AI-written report for numbers that cannot be traced to the calculated evidence.

This is a screening tool, not proof. A number counts as supported if it appears in the
evidence or is a simple derivative of it: a percentage of two evidence numbers, a sum of
up to three evidence numbers, or a percentage of a KPI total made from such a sum.
Unsupported numbers need a manual look. It can miss an invented number that happens to
equal a derived value.
"""
import bisect
import itertools
import numbers
import re

TOKEN = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(%?)")


def flatten_numbers(obj):
    """Collect every numeric value found anywhere inside nested dicts and lists."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, numbers.Real):
        value = float(obj)
        return [] if value != value else [value]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in flatten_numbers(v)]
    if isinstance(obj, (list, tuple)):
        return [n for v in obj for n in flatten_numbers(v)]
    return []


def extract_report_numbers(report):
    """Return (text, value, decimals, is_percent) for each checkable number in a report."""
    text = re.sub(r"(?m)^\s*\d+\.\s", "", report)
    items = []
    for raw, pct in TOKEN.findall(text):
        raw = raw.rstrip(",")
        if not raw:
            continue
        value = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        is_plain_int = decimals == 0 and not pct
        if is_plain_int and (abs(value) <= 31 or 1900 <= value <= 2100):
            continue
        items.append((raw + pct, value, decimals, bool(pct)))
    return items


def _near(sorted_values, target, tol):
    i = bisect.bisect_left(sorted_values, target - tol)
    return i < len(sorted_values) and sorted_values[i] <= target + tol


def check_report(report, evidence):
    """Return how many report numbers can be traced to the evidence, and which cannot."""
    nums = sorted({round(abs(x), 6) for x in flatten_numbers(evidence)})
    kpis = evidence.get("kpis") if isinstance(evidence, dict) else None
    totals = [abs(t) for t in flatten_numbers(kpis) if t] if kpis else []
    big = sorted((n for n in nums if n >= 100), reverse=True)[:150]
    sums = sorted({
        round(sum(c), 6)
        for r in (2, 3)
        for c in itertools.combinations(big, r)
    })

    def supported(value, decimals, is_pct):
        v = abs(value)
        tol = 0.5 * 10 ** -decimals + 1e-9
        if _near(nums, v, tol) or _near(sums, v, tol):
            return True
        if is_pct:
            for a in nums:
                for b in nums:
                    if b and abs(100 * a / b - v) <= tol:
                        return True
            for t in totals:
                if _near(sums, v * t / 100, tol * t / 100):
                    return True
        return False

    items = extract_report_numbers(report)
    unsupported = [raw for raw, value, dec, pct in items if not supported(value, dec, pct)]
    checked = len(items)
    return {
        "checked": checked,
        "supported": checked - len(unsupported),
        "unsupported": unsupported,
        "score": 1.0 if not checked else (checked - len(unsupported)) / checked,
    }
