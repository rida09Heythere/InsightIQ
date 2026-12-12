from pathlib import Path

import pandas as pd

from agents import build_group_summaries
from analytics import calculate_kpis
from evaluation.faithfulness import check_report

CSV = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


def make_case():
    df = pd.read_csv(CSV)
    evidence = {"kpis": calculate_kpis(df), "group_summaries": build_group_summaries(df)}
    total = df["Sales"].sum()
    top = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    name, value = top.index[0], top.iloc[0]
    report = (
        "## Executive Summary\n"
        f"Total revenue was {total:,.2f}. Best region: {name} with {value:,.2f} sales "
        f"({100 * value / total:.1f}% of revenue)."
    )
    return report, evidence


def test_correct_numbers_are_supported():
    report, evidence = make_case()
    result = check_report(report, evidence)
    assert result["checked"] >= 3
    assert result["unsupported"] == []


def test_invented_number_is_flagged():
    report, evidence = make_case()
    result = check_report(report + " Profit reached 987,654.32.", evidence)
    assert "987,654.32" in result["unsupported"]
