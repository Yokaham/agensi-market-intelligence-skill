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
│   ├── orchestrator.py       # ResearchEngine & programmatic `research()` entry point
│   ├── cli.py                # `market-intel` / `python -m market_intelligence_skill` CLI
│   ├── analyzer.py           # Legacy/direct FactualClaim analyzer
│   └── providers/            # Pluggable EvidenceProvider base & 4 public adapters
├── tests/
│   ├── test_models_and_analyzer.py
│   ├── test_providers.py
│   ├── test_config.py
│   ├── test_entity_resolution.py
│   ├── test_collector_and_evaluator.py
│   ├── test_relationships_and_impact.py
│   ├── test_orchestrator_and_report.py
│   └── test_adversarial_validation.py
└── examples/
    └── sample_research_query.py
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -e ".[dev]"
pytest -q -m "not live"
python examples/sample_research_query.py
python -m market_intelligence_skill "NVIDIA" --question "Assess NVIDIA's competitive position and major business risks." --format markdown
```
