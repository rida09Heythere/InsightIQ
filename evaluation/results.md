# Analytics verification

Checked on 2026-12-12 against independent pandas calculations on `data/sample_sales.csv`. No AI calls are involved.

**Result: 58 of 58 checks passed.**


# RAG retrieval evaluation

Run on 2026-12-19 with `python -m evaluation.rag_eval`. It indexes a synthetic 5-page PDF (`evaluation/fixtures/helio_freight.pdf`, built by `make_test_pdf.py`) into a temporary vector store and asks 12 questions whose answer page is known. Only embedding calls are made.

| Metric | Result |
|---|---|
| Hit@1 (correct page ranked first) | 11/12 (92%) |
| Hit@3 (correct page in top 3) | 12/12 (100%) |
| Mean reciprocal rank | 0.958 |

The one miss: "How many people work at the company?" ranked the policies page first and the correct overview page second.

**Limits:** the document has only 5 chunks, so a top-3 retrieval covers more than half of it. This shows retrieval works on a small controlled document. It does not measure accuracy on long or messy real documents, answer quality, or "answer not in the document" behavior.

# RAG "answer not in the document" evaluation

Run on 2026-12-19 with `python -m evaluation.rag_abstain_eval` on the same synthetic PDF, using gemini-3.5-flash-lite (7 generation calls).

| Check | Result |
|---|---|
| Unanswerable questions correctly declined (manual review) | 5/5 |
| Unanswerable questions declined (automatic keyword screen, before wording fix) | 3/5 |
| Answerable control questions answered correctly | 2/2 |

The questions included near-misses (revenue for a different year, a price for a product whose price is not in the document). No invented answers were found.

**Limits:** only 5 unanswerable questions on a 5-page synthetic document, so this is a spot check and not a reliability rate. One refusal cited "pages 1-5" as its source, which is a minor citation weakness.

# Workflow reliability and latency

Run on 2026-12-19 with `python -m evaluation.workflow_eval`: the full LangGraph report workflow on `data/sample_sales.csv`, 5 runs, 5 seconds apart. A run counts as a success only if a report with all four required sections came back with no error.

| Metric | Result |
|---|---|
| Success rate | 5/5 (100%) |
| Latency | fastest 3.4s, median 4.2s, slowest 5.2s |
| Models used | gemini-3.5-flash-lite for every run (one generation call each) |

**Limits:** 5 runs on one small synthetic dataset. The first model answered every time, so the quota fallback was not exercised. This is a happy-path measurement, not a reliability guarantee.
