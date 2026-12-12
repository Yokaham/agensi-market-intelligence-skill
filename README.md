# Market Intelligence Analyst (Agensi Skill)

An independent, evidence-first AI agent skill for investigating financial markets, companies, industries, competitors, suppliers, government policies, macroeconomic drivers, and market sentiment.

> **Workspace Independence:** This project is architecturally and operationally separate from `hybrid-ai-trading-agent`. It has its own `pyproject.toml`, source code, configuration, documentation, and tests.

## Project Structure

```text
agensi-market-intelligence-skill/
├── SKILL.md                  # Agensi / AgentSkills.io progressive-disclosure entrypoint
├── README.md                 # Project overview and quickstart
├── pyproject.toml            # Standalone Python 3.12+ package & dev dependencies
├── configuration/
│   └── default_config.yaml   # Credibility weights, confidence bounds, and source policies
├── docs/
│   ├── PRODUCT_SPECIFICATION.md
│   ├── AGENSI_COMPATIBILITY.md
│   ├── ARCHITECTURE.md
│   └── ROADMAP.md
├── src/market_intelligence_skill/
│   ├── __init__.py
│   ├── models.py             # Cited facts, timestamps, entity, relationship, impact, and ResearchReport DTOs
│   ├── config.py             # Typed SkillConfig YAML loader & validation
│   ├── entity_resolution.py  # Ambiguity-aware entity identification & canonical ID resolution
│   ├── planner.py            # Multi-provider query planning
│   ├── collector.py          # Fault-isolated evidence collection with timeouts & dedup
│   ├── evaluator.py          # Credibility, relevance, recency, strength, and syndication evaluation
│   ├── relationships.py      # Evidence-backed relationship extraction (confirmed/reported/inferred)
│   ├── impact.py             # Directional impact & sentiment assessment with counterevidence
│   ├── report_builder.py     # Structured A–K ResearchReport builder & Markdown renderer
│   ├── sec_extractor.py      # Bounded stdlib HTML-to-text & SEC section excerpt extractor
│   ├── orchestrator.py       # ResearchEngine & programmatic `research()` entry point
│   ├── cli.py                # `market-intel` / `python -m market_intelligence_skill` CLI
│   ├── analyzer.py           # Legacy/direct FactualClaim analyzer
│   └── providers/            # Pluggable EvidenceProvider base & 4 public adapters
├── tests/
│   ├── test_adversarial_validation.py
│   ├── test_claim_sensitive_metadata.py
│   ├── test_collector_and_evaluator.py
│   ├── test_concurrency_and_cache.py
│   ├── test_config.py
│   ├── test_content_scope.py
│   ├── test_entity_resolution.py
│   ├── test_models_and_analyzer.py
│   ├── test_orchestrator_and_report.py
│   ├── test_providers.py
│   ├── test_relationships_and_impact.py
│   ├── test_sec_audit_remediations.py
│   ├── test_sec_hardening.py
│   ├── test_sec_retrieval_and_extraction.py
│   ├── test_timeout_isolation.py
│   └── test_timestamp_provenance.py
└── examples/
    └── sample_research_query.py
```

## SEC EDGAR Integration & Evidence Provenance

- **SEC User-Agent Requirement:** SEC EDGAR is disabled by default unless you supply a descriptive User-Agent containing a real contact email (for example, `YourOrgResearch/1.0 (analyst@yourdomain.com)`) via `--sec-user-agent`, `sec_user_agent` in `research()`, or `collection.sec_user_agent` in YAML config. Placeholder emails such as `research@example.com` are rejected.
- **Metadata vs. Document Excerpts:** `SECEdgarSubmissionsProvider` retrieves filing metadata from `data.sec.gov` (form, filing date, report period, accession number, 8-K items, acceptance timestamp) and, when `sec_fetch_documents: true` (default), performs bounded retrieval of primary HTML/text documents from `www.sec.gov` for supported forms (`10-K`, `10-Q`, `8-K`, up to `sec_max_documents: 10`, max 512 KB per document).
- **Content Scope & Fallback:** Successful document extractions receive `ContentScope.EXCERPT` (with `excerpt_truncated` disclosed in `information_gaps` if clipped to budget). If a document download fails, times out, or yields no extractable text, the item safely falls back to `ContentScope.METADATA_ONLY` with `retrieval_failure_reason` recorded; metadata-only records can establish filing metadata facts but never substantive filing contents.
- **Timestamp Distinctions:** Every evidence item preserves distinct UTC timestamps without substituting one for another: `published_at` (original publisher/filing date, `None` if unknown), `observed_at` (aggregator observation time such as GDELT `seendate`), `accepted_at` (SEC `acceptanceDateTime`), `retrieved_at` (initial collection time), and `document_retrieved_at` (SEC filing document download time).
- **Limitations:** SEC HTML extraction performs bounded plain-text extraction (preserving table cell/row separation) rather than reconstructing structured multi-column XBRL or financial statements.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -e ".[dev]"
pytest -q -m "not live"
python examples/sample_research_query.py
python -m market_intelligence_skill "NVIDIA" --question "Assess NVIDIA's competitive position and major business risks." --sec-user-agent "YourOrgResearch/1.0 (analyst@yourdomain.com)" --format markdown
```
