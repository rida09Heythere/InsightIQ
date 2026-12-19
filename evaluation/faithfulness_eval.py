"""Run the faithfulness screen on real AI-generated reports.

Generates reports with the real workflow (uses Gemini generation calls), then
checks every number in each report against the calculated evidence.
"""
import time
from pathlib import Path

import pandas as pd

from agents import run_insight_workflow
from evaluation.faithfulness import check_report

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
RUNS = 3
PAUSE_SECONDS = 5
QUESTION = "Analyze sales performance, identify weaknesses, and recommend improvements."


def run():
    df = pd.read_csv(DATA_PATH)
    total_checked = 0
    total_supported = 0

    for number in range(1, RUNS + 1):
        result = run_insight_workflow(df, question=QUESTION)
        report = result.get("report", "")
        evidence = result.get("evidence", {})

        if not report or result.get("error"):
            print(f"Run {number}: no usable report ({result.get('error', 'empty')[:200]})")
            continue

        check = check_report(report, evidence)
        total_checked += check["checked"]
        total_supported += check["supported"]
        print(
            f"Run {number}: {check['supported']}/{check['checked']} numbers traced "
            f"to evidence ({check['score']:.0%})"
        )

        if check["unsupported"]:
            print(f"   UNTRACED: {check['unsupported']}")
            print("   --- full report for manual review ---")
            print(report)
            print("   --- end of report ---")

        if number < RUNS:
            time.sleep(PAUSE_SECONDS)

    if total_checked:
        print(
            f"\nOverall: {total_supported}/{total_checked} numbers traced "
            f"({total_supported / total_checked:.0%}) across {RUNS} runs"
        )


if __name__ == "__main__":
    run()