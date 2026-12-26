
import json
import os
import re

import pandas as pd

from dotenv import load_dotenv
from safe_errors import safe_message
from google import genai
from google.genai import types
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from analytics import (
    calculate_kpis,
    calculate_monthly_trends,
    generate_business_insights,
    detect_anomalies,
    make_json_safe,
)


load_dotenv()


# Preferred model first, followed by fallback models.
from model_config import GENERATION_MODELS as MODELS, is_available, mark_failed, logged_generate


REQUIRED_SECTIONS = [
    "Executive Summary",
    "Key Findings",
    "Recommended Actions",
    "Data Limitations",
]


class InsightState(TypedDict, total=False):
    dataset_json: str
    question: str
    evidence: dict
    analysis: str
    recommendations: str
    report: str
    error: str


def get_client():
    """Create Gemini client with a finite request timeout."""
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60000),
    )


def validate_report(report):
    """Check whether all required report sections are present."""
    missing_sections = [
        section
        for section in REQUIRED_SECTIONS
        if not re.search(
            rf"^##\s+{re.escape(section)}\s*$",
            report,
            re.IGNORECASE | re.MULTILINE,
        )
    ]

    if missing_sections:
        return False, missing_sections

    return True, []


def extract_recommendations(report):
    """Extract the Recommended Actions section from the report."""
    match = re.search(
        r"^##\s+Recommended Actions\s*$"
        r"(.*?)"
        r"(?=^##\s+|\Z)",
        report,
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )

    if not match:
        return ""

    return match.group(1).strip()


def remove_currency_symbols(text):
    """Remove currency symbols attached to numbers.

    The dataset carries no currency information, so any symbol the model adds
    is unsupported by the evidence.
    """
    return re.sub(r"[$€£₹]\s?(?=\d)", "", text)


def build_group_summaries(df):
    """
    Calculate local business performance summaries
    grouped by Region, Product, and Category.
    """

    dimensions = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    measures = {
        "sales": "sales_total",
        "profit": "profit_total",
        "quantity": "quantity_total",
    }

    summaries = {}

    for dimension_name in ["region", "product", "category"]:

        column = dimensions.get(dimension_name)

        # Skip dimensions that do not exist.
        if column is None:
            continue

        working = df.copy()

        # Replace missing group names.
        working[column] = working[column].astype("object")
        working[column] = working[column].where(
            working[column].notna(),
            "Unknown"
        )

        aggregations = {
            "row_count": (column, "size")
        }

        # Add available numeric measures.
        for measure, output_name in measures.items():

            measure_column = dimensions.get(measure)

            if measure_column is None:
                continue

            working[measure_column] = pd.to_numeric(
                working[measure_column],
                errors="coerce"
            )

            aggregations[output_name] = (
                measure_column,
                "sum"
            )

        grouped = (
            working.groupby(column, dropna=False)
            .agg(**aggregations)
            .reset_index()
        )

        # Sort by total sales when available.
        sort_column = (
            "sales_total"
            if "sales_total" in grouped.columns
            else "row_count"
        )

        grouped = grouped.sort_values(
            sort_column,
            ascending=False
        )

        total_groups = len(grouped)

        summaries[dimension_name] = {
            "group_count": int(total_groups),
            "top_groups": grouped.head(10).to_dict(
                orient="records"
            ),
            "omitted_groups": max(0, total_groups - 10)
        }

    return summaries


def call_gemini(
    prompt,
    max_output_tokens=3000,
    required_sections=None,
):
    """Try configured Gemini models and reject incomplete reports."""
    client = get_client()
    errors = []

    for model in MODELS:
        if not is_available(model):
            errors.append(f"{model}: skipped (recently out of quota)")
            continue

        try:
            print(f"Trying {model}...", flush=True)

            response = logged_generate(
                client,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=max_output_tokens,
                ),
            )

            # Check whether Gemini stopped because of the token limit.
            candidates = response.candidates or []

            if candidates:
                finish_reason = str(candidates[0].finish_reason).upper()

                if "MAX_TOKENS" in finish_reason:
                    raise ValueError(
                        "Response was truncated because the output token "
                        "limit was reached."
                    )

            report = response.text

            if not report or not report.strip():
                raise ValueError("Gemini returned an empty response.")

            report = report.strip()

            # Reject reports missing any required section.
            if required_sections:
                missing = [
                    section
                    for section in required_sections
                    if not re.search(
                        rf"^##\s+{re.escape(section)}\s*$",
                        report,
                        re.IGNORECASE | re.MULTILINE,
                    )
                ]

                if missing:
                    raise ValueError(
                        "Incomplete report. Missing sections: "
                        + ", ".join(missing)
                    )

            print(f"Success: {model}", flush=True)

            return report

        except Exception as exc:
            error_message = f"{model}: {exc}"
            errors.append(error_message)
            mark_failed(model, exc)

            print(f"Failed: {model} — {exc}", flush=True)

    raise RuntimeError(
        "All configured Gemini models failed:\n"
        + "\n".join(errors)
    )


def data_analyst(state: InsightState):
    """Calculate business evidence locally using pandas."""
    try:
        records = json.loads(state["dataset_json"])
        df = pd.DataFrame(records)

        if df.empty:
            return {
                "error": "The supplied dataset is empty."
            }

        trends_result = calculate_monthly_trends(df)

        # Support either a DataFrame or a tuple.
        if isinstance(trends_result, tuple):
            trends_df = next(
                (
                    item
                    for item in trends_result
                    if isinstance(item, pd.DataFrame)
                ),
                None,
            )

            trend_error = next(
                (
                    item
                    for item in trends_result
                    if isinstance(item, str) and item
                ),
                None,
            )

            if trend_error:
                trends_df = None

        else:
            trends_df = trends_result

        monthly_trends = (
            trends_df.to_dict(orient="records")
            if isinstance(trends_df, pd.DataFrame)
            else []
        )

        # detect_anomalies returns (DataFrame, error).
        anomalies, anomaly_error = detect_anomalies(df)

        anomaly_count = (
            int(len(anomalies))
            if isinstance(anomalies, pd.DataFrame)
            and not anomaly_error
            else 0
        )

        evidence = {
            "row_count": int(len(df)),
            "columns": list(df.columns),
            "kpis": calculate_kpis(df),
            "business_insights": generate_business_insights(df),
            "monthly_trends": monthly_trends,

            # New: regional, product, and category summaries.
            "group_summaries": build_group_summaries(df),

            "anomaly_count": anomaly_count,
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "question": state.get("question", ""),
        }

        return {
            "evidence": make_json_safe(evidence)
        }

    except Exception as exc:
        return {
            "error": safe_message(exc, "Data analysis failed. Please check your dataset and try again.")
        }


def insight_generator(state: InsightState):
    """Generate a complete business intelligence report using Gemini."""
    if state.get("error"):
        return {}

    prompt = f"""
You are a professional business intelligence analyst.

USER REQUEST:
{state.get("question", "Analyze business performance.")}

CALCULATED DATA EVIDENCE:
{json.dumps(state.get("evidence", {}), indent=2, allow_nan=False)}

Prepare a complete, concise, evidence-based business report.

Use exactly these four sections:

## Executive Summary
Summarize overall business performance using verified metrics.

## Key Findings
Provide 3-5 important findings supported by the calculated evidence.
Use regional, product, and category comparisons whenever available.

## Recommended Actions
Provide 3-5 practical, prioritized actions.
Explain what the business should do and why.

## Data Limitations
Identify relevant limitations in the available dataset and analysis.

IMPORTANT RULES:
- Complete all four sections.
- Do not omit any section.
- Do not invent figures, metrics, or statistics.
- Do not claim unsupported causation.
- The dataset has no currency information. Never write currency symbols
  ($, €, £, ₹) or currency names; write plain numbers only.
- Distinguish measured facts from hypotheses.
- Avoid repeating the same finding unnecessarily.
- Make recommendations specific and actionable.
- Do not describe statistical anomalies as confirmed errors.
- Use group summaries only when they are present in the evidence.
- Do not claim regional, product, or category analysis if the corresponding data is unavailable.
"""

    try:
        report = call_gemini(
            prompt,
            max_output_tokens=3000,
            required_sections=REQUIRED_SECTIONS,
        )

        return {
            "analysis": report,
        }

    except Exception as exc:
        return {
            "error": safe_message(exc, "Report generation failed. Please try again later."),
            "analysis": "",
        }


def report_finalizer(state: InsightState):
    """Validate the generated report and prepare final outputs."""
    if state.get("error"):
        return {
            "report": "",
            "recommendations": "",
        }

    draft = state.get("analysis", "")

    if not draft:
        return {
            "error": "No report was generated.",
            "report": "",
            "recommendations": "",
        }

    is_valid, missing_sections = validate_report(draft)

    if not is_valid:
        return {
            "error": (
                "The generated report is incomplete. Missing sections: "
                + ", ".join(missing_sections)
            ),
            "report": "",
            "recommendations": "",
        }

    draft = remove_currency_symbols(draft)
    recommendations = extract_recommendations(draft)

    return {
        "report": draft,
        "recommendations": recommendations,
    }


# --------------------------------------------------
# Build the LangGraph workflow
# --------------------------------------------------

builder = StateGraph(InsightState)

builder.add_node("data_analyst", data_analyst)
builder.add_node("insight_generator", insight_generator)
builder.add_node("report_finalizer", report_finalizer)

builder.add_edge(START, "data_analyst")
builder.add_edge("data_analyst", "insight_generator")
builder.add_edge("insight_generator", "report_finalizer")
builder.add_edge("report_finalizer", END)

insight_graph = builder.compile()


def run_insight_workflow(
    df: pd.DataFrame,
    question="Analyze business performance and recommend improvements",
):
    """Run the complete three-stage InsightIQ workflow."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "run_insight_workflow expects a pandas DataFrame."
        )

    if df.empty:
        raise ValueError("The supplied dataset is empty.")

    dataset_json = df.to_json(
        orient="records",
        date_format="iso",
    )

    result = insight_graph.invoke({
        "dataset_json": dataset_json,
        "question": question,
    })

    return {
        "evidence": result.get("evidence", {}),
        "analysis": result.get("analysis", ""),
        "report": result.get("report", ""),
        "recommendations": result.get("recommendations", ""),
        "error": result.get("error", ""),
    }
