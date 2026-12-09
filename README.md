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
│   ├── models.py             # Cited facts, timestamps, sentiment, and ResearchReport DTOs
│   └── analyzer.py           # Evidence-first analysis pipeline & protocols
├── tests/
│   └── test_models_and_analyzer.py
└── examples/
    └── sample_research_query.py
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -e ".[dev]"
pytest -q
```
