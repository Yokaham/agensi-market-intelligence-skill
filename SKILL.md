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
2. **Preserve Timestamps & Citations:** Every factual claim must carry its source URL/identifier and UTC publication timestamp.
3. **Separate Facts from Interpretation:** Distinguish verified events from analytical inference.
4. **No Naive Price Extrapolation:** Positive news does not automatically imply positive future price movement; always report uncertainty and counter-risks.
5. **Never Invent Missing Data:** Explicitly state when coverage is sparse, delayed, or unavailable.

## Workflow
1. Identify target entity/asset, asset class, and relevant ecosystem (competitors, suppliers, customers, regulators, macro drivers).
2. Collect timestamped evidence across news, filings, and policy announcements.
3. Assess source credibility and relevance.
4. Synthesize sentiment and asset-specific favorability with explicit confidence and uncertainty bounds.
5. Emit a structured `ResearchReport` separating verified facts, risks, and interpretations.

## Usage
```python
from market_intelligence_skill import render_markdown, research

report = research(
    subject="NVIDIA",
    question="Assess NVIDIA's competitive position and major business risks.",
    as_of="2026-12-11T00:00:00Z",
)
print(render_markdown(report))
```

CLI:
```bash
python -m market_intelligence_skill "NVIDIA" --question "Assess competitive position and risks." --format markdown
```
