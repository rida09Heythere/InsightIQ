"""Measure the reliability and latency of the full LangGraph report workflow.

Runs the real workflow several times on the sample dataset. Each run makes at
least one Gemini generation call, so it uses API quota.
"""
import statistics
import time
from pathlib import Path

import pandas as pd

from agents import run_insight_workflow, validate_report
from model_config import usage_today

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
RUNS = 5
PAUSE_SECONDS = 5
QUESTION = "Analyze sales performance, identify weaknesses, and recommend improvements."


def snapshot():
    """Copy today's per-model call counts."""
    return {m: dict(c) for m, c in usage_today().items()}


def diff(before, after):
    """Return {model: (ok_calls, failed_calls)} made between two snapshots."""
    changes = {}
    for model, counts in after.items():
        old = before.get(model, {"ok": 0, "failed": 0})
        ok = counts["ok"] - old["ok"]
        failed = counts["failed"] - old["failed"]
        if ok or failed:
            changes[model] = (ok, failed)
    return changes


def run():
    df = pd.read_csv(DATA_PATH)
    results = []

    for number in range(1, RUNS + 1):
        before = snapshot()
        start = time.time()
        try:
            result = run_insight_workflow(df, question=QUESTION)
            error = result.get("error", "")
            report = result.get("report", "")
        except Exception as exc:
            error, report = f"{type(exc).__name__}: {exc}", ""
        seconds = time.time() - start

        sections_ok = bool(report) and validate_report(report)[0]
        success = sections_ok and not error
        models = diff(before, snapshot())
        results.append({"success": success, "seconds": seconds})

        status = "OK" if success else "FAIL"
        print(f"Run {number}: {status} in {seconds:.1f}s | models: {models}")
        if not success:
            print(f"   reason: {(error or 'incomplete report')[:300]}")

        if number < RUNS:
            time.sleep(PAUSE_SECONDS)

    successes = [r for r in results if r["success"]]
    times = [r["seconds"] for r in results]
    print(f"\nRuns: {RUNS}")
    print(f"Success rate: {len(successes)}/{RUNS} = {len(successes) / RUNS:.0%}")
    print(
        f"Latency (all runs): fastest {min(times):.1f}s, "
        f"median {statistics.median(times):.1f}s, slowest {max(times):.1f}s"
    )


if __name__ == "__main__":
    run()