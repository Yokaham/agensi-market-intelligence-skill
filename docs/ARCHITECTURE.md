# Architecture & Dependency Decisions

## 1. Modular Architecture
```text
Source Evidence (News / Filings / Policy)
        │
        ▼
  SourceCitation + FactualClaim (UTC timestamped, credibility-scored)
        │
        ▼
  MarketIntelligenceAnalyzer (Evidence-before-conclusions synthesis)
        │
        ▼
  SentimentAssessment + ResearchReport (Facts, Risks, Uncertainty, Limitations)
```

## 2. Dependency Decisions
- **Required:** `pydantic>=2.7.0` (strict UTC timestamp validation and immutable DTOs), `pyyaml>=6.0.1` (configuration loading).
- **Dev:** `pytest`, `ruff`, `mypy`.
- **Zero dependency** on `hybrid-ai-trading-agent`, `lightgbm`, `xgboost`, `yfinance`, or broker SDKs. Any future adapter connecting to external data providers will implement a clean `EvidenceProvider` protocol.

## 3. Testing Approach
- **Unit & Contract Tests:** Verify UTC enforcement, empty/sparse-coverage handling, fact-vs-interpretation separation, credibility weighting, and prohibition on naive price claims.
- **Static Analysis:** `ruff check .`, `ruff format --check .`, `mypy --strict src`.
