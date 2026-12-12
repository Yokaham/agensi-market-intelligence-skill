---
name: market-intelligence-analyst
description: Evidence-based financial market, company, industry, policy, and sentiment research skill. Use when an AI agent needs structured, cited, timestamp-preserved market intelligence or asset favorability assessments without conflating news with price action.
allowed-tools:
  - search_web
  - fetch_url
---

# Market Intelligence Analyst

An evidence-first research workflow for investigating financial markets, companies, industries, commodities, currencies, cryptocurrencies, and government policy developments.

## Core Principles
1. **Evidence Before Conclusions:** Gather primary and secondary sources before synthesizing an assessment.
2. **Preserve Timestamps & Citations:** Every factual claim must carry its source URL/identifier and UTC provenance timestamps without conflating them (`published_at` for original publication/filing date, `observed_at` for aggregator observation time when publication time is unknown, and `retrieved_at` for system collection time).
3. **Preserve Content Scope:** Distinguish `METADATA_ONLY` (can establish supported filing metadata such as form, filing date, accession, report period, or 8-K items, never substantive filing contents), `EXCERPT` (bounded retrieved passages, with truncation disclosed when clipped), and `FULL_TEXT`. Do not imply full-document semantic analysis when only excerpts are retrieved.
4. **Separate Facts from Interpretation:** Distinguish verified events from analytical inference.
5. **No Naive Price Extrapolation:** Positive news does not automatically imply positive future price movement; always report uncertainty and counter-risks.
6. **Never Invent Missing Data:** Explicitly state when coverage is sparse, delayed, or unavailable.

## Workflow
1. Identify target entity/asset, asset class, and relevant ecosystem (competitors, suppliers, customers, regulators, macro drivers).
2. Collect timestamped evidence across news, filings, and policy announcements.
3. Assess source credibility and relevance.
4. Synthesize sentiment and asset-specific favorability with explicit confidence and uncertainty bounds.
5. Emit a structured `ResearchReport` separating verified facts, risks, and interpretations.

## SEC EDGAR Configuration & Behavior
- **SEC User-Agent:** SEC EDGAR is only enabled when a valid User-Agent with a real contact email is supplied (`--sec-user-agent`, `sec_user_agent=...`, or `collection.sec_user_agent`). Placeholder contacts like `research@example.com` are rejected.
- **`sec_fetch_documents` (default `true`):** Enables bounded document retrieval and plain-text excerpt extraction for supported SEC forms (`10-K`, `10-Q`, `8-K`).
- **`sec_max_documents` (default `10`, range `0`–`20`):** Caps the number of primary SEC filing documents downloaded per request.
- **Retrieval-Failure Fallback:** If document retrieval fails, times out, or extracts no substantive text, the filing falls back to `METADATA_ONLY` with `retrieval_failure_reason` disclosed in `information_gaps` and Markdown/JSON sources.

## Usage
```python
from market_intelligence_skill import render_markdown, research

report = research(
    subject="NVIDIA",
    question="Assess NVIDIA's competitive position and major business risks.",
    as_of="2026-12-11T00:00:00Z",
    sec_user_agent="YourOrgResearch/1.0 (analyst@yourdomain.com)",  # Required for SEC EDGAR
)
print(render_markdown(report))
```

CLI:
```bash
python -m market_intelligence_skill "NVIDIA" --question "Assess competitive position and risks." --sec-user-agent "YourOrgResearch/1.0 (analyst@yourdomain.com)" --format markdown
```
