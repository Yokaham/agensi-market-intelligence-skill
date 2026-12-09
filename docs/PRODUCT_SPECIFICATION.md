# Product Specification: Market Intelligence Analyst

## 1. Purpose
**Market Intelligence Analyst** is an independent, evidence-first AI agent skill for investigating financial markets, companies, industries, commodities, currencies, cryptocurrencies, and government policy developments. It is designed to be useful both for non-traders (analysts, researchers, founders, policymakers) and for trading-oriented workflows.

## 2. Supported Research Domains (12 Capabilities)
1. Company research (fundamentals, filings, leadership, catalysts).
2. Industry research (sector structure, demand cycles, supply bottlenecks).
3. Competitor analysis (market share, product launches, pricing pressure).
4. Supplier and customer ecosystem analysis (upstream/downstream dependencies).
5. Government policy and regulatory developments (tariffs, bans, subsidies, central banks).
6. Macroeconomic research (inflation, rates, liquidity, employment).
7. Financial news collection with strict UTC timestamps.
8. Market sentiment assessment (bullish/bearish/mixed/uncertain).
9. Asset-specific market favorability analysis.
10. Evidence-based research reports (`ResearchReport`).
11. Optional technical analysis context (clearly separated from news evidence).
12. Optional trading-oriented risk/catalyst assessments.

## 3. Non-Negotiable Product Principles
- **Evidence before conclusions:** Sources must be collected and cited before forming an assessment.
- **Timestamp preservation:** Every factual claim carries its UTC publication timestamp.
- **Fact vs. interpretation separation:** `FactualClaim` objects are strictly separated from `Interpretation` / `SentimentAssessment`.
- **Source credibility & relevance:** Each source carries a credibility tier and relevance weight.
- **Explicit uncertainty & confidence:** Low coverage or conflicting evidence reduces confidence and surfaces limitations.
- **No naive price extrapolation:** Positive news is never automatically equated with future price appreciation.
- **No invented data:** Missing data is reported explicitly as a coverage gap.
