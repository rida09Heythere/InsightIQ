"""Compare InsightIQ's calculated numbers with independent pandas results. No AI calls.

Run from the project root:  python -m evaluation.check_analytics
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from agents import build_group_summaries
from analytics import calculate_kpis

ROOT = Path(__file__).resolve().parent.parent


def close(a, b, tol=0.01):
    return abs(float(a) - float(b)) <= tol


def run(csv_path):
    df = pd.read_csv(csv_path)
    results = []

    sales, profit = df["Sales"].sum(), df["Profit"].sum()
    expected = {
        "Total Revenue": sales,
        "Average Sales": df["Sales"].mean(),
        "Total Profit": profit,
        "Average Profit": df["Profit"].mean(),
        "Profit Margin (%)": 100 * profit / sales,
        "Total Quantity": df["Quantity"].sum(),
    }
    kpis = calculate_kpis(df)
    for name, exp in expected.items():
        actual = kpis.get(name)
        results.append((f"KPI: {name}", exp, actual, actual is not None and close(actual, exp)))

    summaries = build_group_summaries(df)
    fields = [
        ("row_count", "rows"),
        ("sales_total", "sales"),
        ("profit_total", "profit"),
        ("quantity_total", "qty"),
    ]
    for dim in ("Region", "Product", "Category"):
        block = summaries.get(dim.lower(), {})
        groups = {g.get(dim): g for g in block.get("top_groups", [])}
        truth = df.groupby(dim).agg(
            rows=("Sales", "size"), sales=("Sales", "sum"),
            profit=("Profit", "sum"), qty=("Quantity", "sum"),
        )
        for group_name, row in truth.iterrows():
            group = groups.get(group_name)
            if group is None:
                if block.get("omitted_groups", 0) > 0:
                    continue
                results.append((f"{dim} {group_name}", "present", "missing", False))
                continue
            for app_key, truth_key in fields:
                exp, act = row[truth_key], group.get(app_key)
                results.append(
                    (f"{dim} {group_name}: {app_key}", exp, act, act is not None and close(act, exp))
                )
    return results


def main():
    csv_path = ROOT / "data" / "sample_sales.csv"
    results = run(csv_path)
    passed = sum(1 for r in results if r[3])
    failed = [r for r in results if not r[3]]

    lines = [
        "# Analytics verification",
        "",
        f"Checked on {date.today()} against independent pandas calculations "
        f"on `data/sample_sales.csv`. No AI calls are involved.",
        "",
        f"**Result: {passed} of {len(results)} checks passed.**",
        "",
    ]
    if failed:
        lines += ["| Check | Expected | InsightIQ |", "|---|---|---|"]
        lines += [f"| {c} | {e} | {a} |" for c, e, a, _ in failed]
    (ROOT / "evaluation" / "results.md").write_text("\n".join(lines) + "\n")

    print(f"{passed} of {len(results)} checks passed")
    for check, exp, act, _ in failed[:15]:
        print("FAIL", check, "expected", exp, "got", act)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
