import hashlib
import hmac
import os
import re
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from rag import answer_question, ingest_pdf, sample_is_indexed
from agents import run_insight_workflow
from n8n_integration import send_report_to_n8n
from safe_errors import safe_message
from model_config import usage_today
from analytics import (
    load_dataset,
    profile_dataset,
    clean_dataset,
    numeric_summary,
    create_chart,
    analyze_data_question,
    execute_analysis_plan,
    calculate_kpis,
    calculate_monthly_trends,
    detect_anomalies,
    generate_business_insights,
    generate_ai_recommendations,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="InsightIQ",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def safe_filename(filename):
    """Remove unsafe characters from an uploaded filename."""
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or "uploaded_file"


def get_upload_path(uploaded_file):
    """Create a stable path unique to filename and file contents."""
    file_bytes = uploaded_file.getvalue()

    identity = hashlib.sha256(
        uploaded_file.name.encode("utf-8") + file_bytes
    ).hexdigest()

    filename = safe_filename(uploaded_file.name)

    return UPLOAD_DIR / f"{identity[:20]}_{filename}"


def get_dataset_identity(uploaded_file):
    """Identify a dataset by its name and actual contents."""
    content_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    identity = hashlib.sha256(
        f"{uploaded_file.name}:{content_hash}".encode("utf-8")
    ).hexdigest()

    return identity


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("InsightIQ")

st.caption(
    "AI-powered document intelligence and business analytics"
)


# --------------------------------------------------
# OPTIONAL PER-VISITOR AI CALL LIMIT (for the public demo)
# --------------------------------------------------

_MAX_AI_CALLS = os.getenv("INSIGHTIQ_MAX_AI_CALLS", "").strip()


class DemoLimitReached(Exception):
    pass


def _limit_ai(function):
    """Count AI actions per visitor session when INSIGHTIQ_MAX_AI_CALLS is set."""

    def wrapper(*args, **kwargs):
        if _MAX_AI_CALLS.isdigit():
            used = st.session_state.get("ai_calls_used", 0)
            if used >= int(_MAX_AI_CALLS):
                raise DemoLimitReached(
                    "Demo limit reached: each visitor gets a small number "
                    "of AI actions."
                )
            st.session_state["ai_calls_used"] = used + 1
        return function(*args, **kwargs)

    wrapper.__name__ = function.__name__
    return wrapper


answer_question = _limit_ai(answer_question)
run_insight_workflow = _limit_ai(run_insight_workflow)
generate_ai_recommendations = _limit_ai(generate_ai_recommendations)
analyze_data_question = _limit_ai(analyze_data_question)


# --------------------------------------------------
# OPTIONAL ACCESS CODE (for the public demo)
# --------------------------------------------------

APP_PASSCODE = os.getenv("INSIGHTIQ_PASSCODE", "")

if APP_PASSCODE and not st.session_state.get("authenticated"):
    entered_code = st.text_input(
        "Demo access code",
        type="password",
        key="passcode_input",
    )

    if entered_code:
        if hmac.compare_digest(
            entered_code.encode("utf-8"),
            APP_PASSCODE.encode("utf-8"),
        ):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect access code.")

    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.header("Workspace")

    workspace = st.radio(
        "Choose a workspace",
        ["Document Q&A", "Business Analytics"],
    )

    with st.expander("AI usage today", expanded=False):
        daily_usage = usage_today()
        if not daily_usage:
            st.caption("No Gemini calls logged today.")
        else:
            for model_name, counts in sorted(daily_usage.items()):
                st.markdown(f"**{model_name}**")
                success_col, failed_col = st.columns(2)
                success_col.metric("Successful", counts["ok"])
                failed_col.metric("Failed", counts["failed"])


# ==================================================
# DOCUMENT Q&A WORKSPACE
# ==================================================

visitor_id = (
    st.session_state.setdefault("visitor_id", uuid.uuid4().hex)
    if os.getenv("INSIGHTIQ_ISOLATE_UPLOADS", "") == "1"
    else None
)
SAMPLE_PDF = BASE_DIR / "evaluation" / "fixtures" / "helio_freight.pdf"

if workspace == "Document Q&A":

    st.header("Document Q&A")

    st.write(
        "Upload a PDF and ask questions about its contents."
    )

    uploaded_pdf = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        key="document_pdf",
    )

    if uploaded_pdf is not None:

        if st.button("Index PDF", key="index_pdf"):

            saved_path = get_upload_path(uploaded_pdf)

            try:
                with st.spinner(
                    "Extracting and indexing document..."
                ):

                    if not saved_path.exists():
                        saved_path.write_bytes(
                            uploaded_pdf.getvalue()
                        )

                    result = ingest_pdf(saved_path, owner=visitor_id)

                if result.startswith("Successfully indexed"):
                    st.success(result)
                else:
                    st.error(result)

            except Exception as exc:
                st.error(
                    safe_message(exc, "Could not index the PDF. Please try another file.")
                )

    if SAMPLE_PDF.exists() and st.button(
        "Use the sample PDF (Helio Freight report)",
        key="use_sample_pdf",
    ):
        try:
            if sample_is_indexed(SAMPLE_PDF.name):
                st.info("The sample PDF is ready. Ask a question below.")
            else:
                with st.spinner("Indexing the sample document..."):
                    st.success(ingest_pdf(SAMPLE_PDF, owner="shared"))
        except Exception:
            st.error("Could not prepare the sample PDF.")

    st.divider()

    st.subheader("Ask a question")

    question = st.text_input(
        "Your question",
        placeholder="e.g., Summarize this document",
        key="document_question",
    )

    if st.button("Ask InsightIQ", key="ask_document"):

        if not question.strip():
            st.warning("Enter a question first.")

        else:
            with st.spinner(
                "Searching documents and generating an answer..."
            ):

                try:
                    answer = answer_question(question, owner=visitor_id)

                    st.markdown("### Answer")
                    st.write(answer)

                except Exception as exc:
                    st.error(
                        safe_message(exc, "Could not answer the question. Please try again.")
                    )


# ==================================================
# BUSINESS ANALYTICS WORKSPACE
# ==================================================

elif workspace == "Business Analytics":

    st.header("Business Analytics")

    st.write(
        "Explore datasets, calculate KPIs, identify trends, "
        "detect anomalies, and generate business recommendations."
    )

    # ----------------------------------------------
    # DATASET UPLOAD AND IDENTITY
    # ----------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        key="analytics_file",
    )

    if uploaded_file is not None:

        try:
            dataset_identity = get_dataset_identity(uploaded_file)

            previous_identity = st.session_state.get(
                "analytics_dataset_id"
            )

            if dataset_identity != previous_identity:

                df = load_dataset(uploaded_file)

                if df.empty or len(df.columns) == 0:
                    st.warning(
                        "The uploaded dataset is empty."
                    )
                    st.stop()

                # Store the new dataset.
                st.session_state["analytics_df"] = df
                st.session_state["analytics_filename"] = (
                    uploaded_file.name
                )
                st.session_state["analytics_dataset_id"] = (
                    dataset_identity
                )

                # Remove results generated from the previous dataset.
                stale_keys = [
                    "workflow_result",
                    "n8n_result",
                    "workflow_key",
                    "n8n_payload",
                    "previous_ai_recommendations",
                    "previous_business_insights",
                    "previous_data_analysis",
                ]

                for key in stale_keys:
                    st.session_state.pop(key, None)

        except Exception as exc:
            st.error(
                safe_message(exc, "Could not read this file. Please upload a valid CSV or Excel file.")
            )
            st.stop()

    if uploaded_file is None and st.button(
        "Use the sample sales dataset",
        key="use_sample_dataset",
    ):
        st.session_state["analytics_df"] = pd.read_csv(
            BASE_DIR / "data" / "sample_sales.csv"
        )
        st.session_state["analytics_filename"] = "sample_sales.csv"
        st.session_state["analytics_dataset_id"] = "sample_sales"

        for stale_key in [
            "workflow_result",
            "n8n_result",
            "n8n_payload",
            "workflow_key",
            "previous_ai_recommendations",
            "previous_business_insights",
            "previous_data_analysis",
        ]:
            st.session_state.pop(stale_key, None)

    df = st.session_state.get("analytics_df")

    if df is None:
        st.info(
            "Upload a CSV or Excel file to begin."
        )
        st.stop()

    # ----------------------------------------------
    # DATASET PREVIEW
    # ----------------------------------------------

    st.subheader(
        f"Dataset Preview — "
        f"{st.session_state.get('analytics_filename', 'Dataset')}"
    )

    st.dataframe(
        df.head(20),
        use_container_width=True,
    )

    # ----------------------------------------------
    # DATASET PROFILE
    # ----------------------------------------------

    profile = profile_dataset(df)

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Rows",
        f"{profile['rows']:,}",
    )

    metric2.metric(
        "Columns",
        f"{profile['columns']:,}",
    )

    metric3.metric(
        "Missing Values",
        f"{profile['missing_values']:,}",
    )

    metric4.metric(
        "Duplicate Rows",
        f"{profile['duplicate_rows']:,}",
    )

    with st.expander("Data types and missing values"):

        details = pd.DataFrame({
            "Data Type": profile["data_types"],
            "Missing Values": profile["missing_by_column"],
        })

        st.dataframe(
            details,
            use_container_width=True,
        )

    with st.expander("Dataset summary"):

        st.dataframe(
            profile["summary"],
            use_container_width=True,
        )

    # ----------------------------------------------
    # NUMERIC SUMMARY
    # ----------------------------------------------

    st.subheader("Numeric Summary")

    summary = numeric_summary(df)

    if summary.empty:
        st.info("No numeric columns were found.")

    else:
        st.dataframe(
            summary,
            use_container_width=True,
        )

    st.divider()

    # ----------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # ----------------------------------------------

    st.subheader("Key Performance Indicators")

    kpis = calculate_kpis(df)

    if "Notice" in kpis:

        st.info(kpis["Notice"])

    else:

        kpi_items = list(kpis.items())

        for start in range(0, len(kpi_items), 4):

            cols = st.columns(4)

            for col, (label, value) in zip(
                cols,
                kpi_items[start:start + 4],
            ):

                if value is None:
                    display_value = "N/A"

                elif isinstance(value, (int, float)):

                    display_value = (
                        f"{value:,.2f}%"
                        if "Margin" in label
                        else f"{value:,.2f}"
                    )

                else:
                    display_value = str(value)

                col.metric(
                    label,
                    display_value,
                )

    st.divider()

    # ----------------------------------------------
    # MONTHLY TREND ANALYSIS
    # ----------------------------------------------

    st.subheader("Monthly Trend Analysis")

    date_columns = [
        column
        for column in df.columns
        if "date" in str(column).lower()
    ]

    numeric_columns = list(
        df.select_dtypes(include="number").columns
    )

    if date_columns and numeric_columns:

        trend_col1, trend_col2 = st.columns(2)

        with trend_col1:

            date_column = st.selectbox(
                "Date column",
                date_columns,
                key="trend_date",
            )

        with trend_col2:

            trend_metric = st.selectbox(
                "Metric to analyze",
                numeric_columns,
                key="trend_metric",
            )

        monthly, error = calculate_monthly_trends(
            df,
            date_column=date_column,
            metric_column=trend_metric,
        )

        if error:
            st.warning(error)

        elif not monthly.empty:

            st.dataframe(
                monthly,
                use_container_width=True,
            )

            fig = px.line(
                monthly,
                x="Month",
                y=trend_metric,
                markers=True,
                title=f"Monthly {trend_metric}",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    else:

        st.info(
            "Monthly trends require a date column "
            "and a numeric column."
        )

    st.divider()

    # ----------------------------------------------
    # ANOMALY DETECTION
    # ----------------------------------------------

    st.subheader("Anomaly Detection")

    if numeric_columns:

        anomaly_column = st.selectbox(
            "Choose a metric",
            numeric_columns,
            key="anomaly_metric",
        )

        if st.button("Detect Anomalies"):

            anomalies, error = detect_anomalies(
                df,
                anomaly_column,
            )

            if error:
                st.info(error)

            elif anomalies.empty:

                st.success(
                    "No unusual values were detected "
                    "using the IQR method."
                )

            else:

                st.warning(
                    f"Found {len(anomalies)} unusual value(s). "
                    "These statistical flags are not necessarily errors."
                )

                st.dataframe(
                    anomalies,
                    use_container_width=True,
                )

    else:

        st.info(
            "Anomaly detection requires numeric columns."
        )

    st.divider()

    # ----------------------------------------------
    # BUSINESS INSIGHTS
    # ----------------------------------------------

    st.subheader("Business Insights")

    if st.button("Generate Business Insights"):

        insights = generate_business_insights(df)

        for insight in insights:
            st.markdown(f"- {insight}")

    st.divider()

    # ----------------------------------------------
    # AI BUSINESS RECOMMENDATIONS
    # ----------------------------------------------

    st.subheader("AI Business Recommendations")

    st.caption(
        "Generate actionable recommendations based on "
        "calculated KPIs, monthly trends, and detected anomalies."
    )

    if st.button(
        "Generate AI Recommendations",
        key="ai_recommendations",
    ):

        with st.spinner(
            "Analyzing business performance..."
        ):

            try:

                recommendations = generate_ai_recommendations(df)

                if (
                    recommendations.startswith(
                        "Could not generate business recommendations"
                    )
                    or recommendations.startswith(
                        "Recommendations unavailable"
                    )
                ):

                    st.error(recommendations)

                else:

                    st.markdown(recommendations)

            except Exception as exc:

                st.error(
                    safe_message(exc, "Could not generate recommendations. Please try again later.")
                )

    st.divider()

    # ----------------------------------------------
    # LANGGRAPH AI BUSINESS INTELLIGENCE WORKFLOW
    # ----------------------------------------------

    st.subheader("AI Business Intelligence Workflow")

    st.caption(
        "Use a multi-stage AI workflow to analyze your dataset, "
        "generate a structured business report, and extract "
        "actionable recommendations."
    )

    workflow_question = st.text_area(
        "What should InsightIQ investigate?",
        placeholder=(
            "e.g., Analyze sales performance, identify "
            "weaknesses, and recommend improvements."
        ),
        key="workflow_question",
    )

    if st.button(
        "Run AI Analysis",
        key="run_insight_workflow",
    ):

        if not workflow_question.strip():
            st.warning("Enter a business question first.")

        else:
            dataset_id = st.session_state.get("analytics_dataset_id")
            cache_key = (dataset_id, workflow_question.strip())

            cached_result = st.session_state.get("workflow_result")

            if (
                st.session_state.get("workflow_key") == cache_key
                and cached_result
                and cached_result.get("report")
                and not cached_result.get("error")
            ):
                st.info(
                    "Showing the saved report for this question and dataset. "
                    "No new AI call was made."
                )

            else:
                with st.spinner(
                    "InsightIQ is analyzing your data "
                    "and generating a business report..."
                ):
                    try:
                        result = run_insight_workflow(
                            df,
                            question=workflow_question.strip(),
                        )

                        st.session_state["workflow_result"] = result
                        st.session_state["workflow_dataset_id"] = dataset_id
                        st.session_state["n8n_result"] = None

                        if result.get("report") and not result.get("error"):
                            # Cache only successfully generated reports.
                            st.session_state["workflow_key"] = cache_key

                            payload = {
                                "source": "InsightIQ",
                                "event": "business_report",
                                "dataset_name": st.session_state.get(
                                    "analytics_filename",
                                    "Uploaded dataset",
                                ),
                                "report": result["report"],
                                "recommendations": result.get(
                                    "recommendations",
                                    "",
                                ),
                                "evidence": result.get("evidence", {}),
                            }

                            # Keep the report ready; the user sends it by clicking the button.
                            st.session_state["n8n_payload"] = payload

                    except Exception as exc:
                        st.session_state["workflow_result"] = {
                            "error": safe_message(exc, "The analysis could not be completed. Please try again."),
                            "report": "",
                            "evidence": {},
                            "recommendations": "",
                        }
                        st.session_state["workflow_dataset_id"] = dataset_id

    workflow_result = st.session_state.get(
        "workflow_result"
    )

    # Display only results belonging to the currently loaded dataset.
    if (
        workflow_result
        and st.session_state.get("workflow_dataset_id")
        == st.session_state.get("analytics_dataset_id")
    ):

        if workflow_result.get("error"):

            st.error(
                workflow_result["error"]
            )

        elif workflow_result.get("report"):

            st.markdown(
                "### AI-Generated Business Report"
            )

            st.markdown(
                workflow_result["report"]
            )

            if st.button(
                "Send report by email",
                key="send_report_email",
            ):
                saved_payload = st.session_state.get("n8n_payload")

                if saved_payload:
                    with st.spinner("Sending report..."):
                        try:
                            st.session_state["n8n_result"] = (
                                send_report_to_n8n(saved_payload)
                            )
                        except Exception as send_exc:
                            print(f"n8n send error: {type(send_exc).__name__}")
                            st.session_state["n8n_result"] = {
                                "configured": True,
                                "success": False,
                                "message": "Could not send the report. Check the n8n connection.",
                            }
                else:
                    st.warning("No report available to send.")

            n8n_result = st.session_state.get("n8n_result")

            if n8n_result:
                if not n8n_result.get("configured", True):
                    st.info(
                        "n8n delivery is not configured. "
                        "The business report was generated locally."
                    )
                elif n8n_result.get("success"):
                    response_data = n8n_result.get("response", {})
                    if isinstance(response_data, dict) and response_data.get("email_sent"):
                        st.success("Report emailed successfully.")
                    else:
                        st.success("Report delivered to n8n.")
                    with st.expander("View n8n response"):
                        st.json(n8n_result.get("response", {}))
                else:
                    status_code = n8n_result.get("status_code")
                    reasons = {
                        400: "n8n rejected the report format.",
                        401: "n8n rejected the secret key.",
                        403: "n8n rejected the secret key.",
                        404: "n8n webhook not found. Check that n8n is running and the workflow is published.",
                        500: "The email step failed. The SMTP email connection in n8n may need checking.",
                    }
                    if status_code is None:
                        reason = "Could not reach n8n. Check that it is running."
                    else:
                        reason = reasons.get(
                            status_code,
                            f"n8n returned HTTP {status_code}.",
                        )
                    st.warning(
                        "The business report was generated, but the email "
                        f"was not sent: {reason}"
                    )
                    if n8n_result.get("status_code") is not None:
                        st.caption(
                            f"n8n HTTP status: {n8n_result['status_code']}"
                        )

            with st.expander(
                "View calculated data evidence"
            ):

                st.json(
                    workflow_result.get("evidence", {})
                )

            with st.expander(
                "View extracted recommendations"
            ):

                st.markdown(
                    workflow_result.get(
                        "recommendations",
                        "No recommendations available.",
                    )
                )

    st.divider()

    # ----------------------------------------------
    # INTERACTIVE CHARTS
    # ----------------------------------------------

    st.subheader("Interactive Charts")

    chart_type = st.selectbox(
        "Chart type",
        ["Bar", "Line", "Scatter", "Histogram"],
    )

    columns = list(df.columns)

    x_column = st.selectbox(
        "X-axis / Category",
        columns,
    )

    y_column = None

    if chart_type in ["Bar", "Line", "Scatter"]:

        y_column = st.selectbox(
            "Y-axis / Value",
            columns,
            index=1 if len(columns) > 1 else 0,
        )

    if st.button("Generate Chart"):

        try:

            figure = create_chart(
                df,
                chart_type,
                x_column,
                y_column,
            )

            st.plotly_chart(
                figure,
                use_container_width=True,
            )

        except Exception as exc:

            st.error(
                safe_message(exc, "Could not create this chart. Try different columns.")
            )

    st.divider()

    # ----------------------------------------------
    # NATURAL LANGUAGE DATA ANALYSIS
    # ----------------------------------------------

    st.subheader("Ask InsightIQ About Your Data")

    st.caption(
        "Ask questions about totals, averages, rankings, "
        "grouped metrics, missing values, duplicates, or correlations."
    )

    data_question = st.text_input(
        "Business question",
        placeholder=(
            "e.g., Which category has the highest sales?"
        ),
        key="data_question",
    )

    if st.button(
        "Analyze Data",
        key="analyze_dataset",
    ):

        if not data_question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            with st.spinner(
                "Analyzing your question..."
            ):

                try:

                    plan = analyze_data_question(
                        df,
                        data_question,
                    )

                    if plan.startswith(
                        "Analysis planning failed:"
                    ):

                        st.error(plan)

                    else:

                        result = execute_analysis_plan(
                            df,
                            plan,
                        )

                        st.markdown(
                            "### Analysis Result"
                        )

                        st.write(result)

                except Exception as exc:

                    st.error(
                        safe_message(exc, "The analysis failed. Try rephrasing your question.")
                    )

    st.divider()

    # ----------------------------------------------
    # DATA CLEANING AND DOWNLOAD
    # ----------------------------------------------

    st.subheader("Clean Dataset")

    cleaned_df = clean_dataset(df)

    removed_rows = len(df) - len(cleaned_df)

    st.write(
        f"Duplicate rows that will be removed: "
        f"**{removed_rows:,}**"
    )

    st.dataframe(
        cleaned_df.head(20),
        use_container_width=True,
    )

    csv_data = cleaned_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Cleaned CSV",
        data=csv_data,
        file_name="insightiq_cleaned.csv",
        mime="text/csv",
    )