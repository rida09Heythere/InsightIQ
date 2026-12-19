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
