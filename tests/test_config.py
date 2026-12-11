"""Tests for typed runtime configuration loading, validation, and propagation."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from market_intelligence_skill import (
    ConfigurationError,
    CredibilityTier,
    CredibilityTiersConfig,
    EvaluationThresholdsConfig,
    FactualClaim,
    ImpactDirection,
    MarketIntelligenceAnalyzer,
    SentimentStance,
    SkillConfig,
    SourceCitation,
    load_config,
    research,
)
from market_intelligence_skill.cli import main as cli_main
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceQuery,
    RateLimiter,
)


class _StubProvider(EvidenceProvider):
    def __init__(self, name: str, items: list[EvidenceItem]) -> None:
        super().__init__(rate_limiter=RateLimiter(0.0))
        self._name = name
        self._items = items

    @property
    def provider_name(self) -> str:
        return self._name

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        _ = query, retrieved_at
        return list(self._items)


def test_load_default_config_matches_yaml() -> None:
    cfg = load_config()
    assert cfg.skill_name == "market-intelligence-analyst"
    assert cfg.evidence_policy.max_source_age_days == 30
    assert cfg.credibility_tiers.primary_filing_or_policy == 1.0
    assert cfg.credibility_tiers.aggregator_or_discovery == 0.50
    assert cfg.confidence_bounds.min_sources_for_high_confidence == 3
    assert cfg.confidence_bounds.sparse_coverage_threshold == 1


def test_missing_or_malformed_config_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="empty"):
        load_config(empty_file)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(":::\n  - [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="parse YAML"):
        load_config(bad_yaml)

    bad_weight = tmp_path / "bad_weight.yaml"
    bad_weight.write_text("credibility_tiers:\n  primary_filing_or_policy: 1.8\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid configuration"):
        load_config(bad_weight)


def test_changing_config_changes_runtime_behavior(tmp_path: Path) -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    providers = (
        _StubProvider(
            "sec_edgar_submissions",
            [
                EvidenceItem(
                    canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/1/10q.htm",
                    title="NVIDIA CORP SEC Form 10-Q reports revenue growth",
                    summary="Quarterly filing.",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=as_of - timedelta(days=2),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                )
            ],
        ),
    )

    # Default directional_score_threshold=0.15 -> POSITIVE
    default_report = research(subject="NVIDIA", as_of=as_of, providers=providers)
    assert default_report.impact_assessment is not None
    assert default_report.impact_assessment.direction == ImpactDirection.POSITIVE

    # High directional_score_threshold=0.95 -> NEUTRAL (same evidence!)
    strict_cfg = SkillConfig(
        evaluation=EvaluationThresholdsConfig(directional_score_threshold=0.95)
    )
    strict_report = research(subject="NVIDIA", as_of=as_of, providers=providers, config=strict_cfg)
    assert strict_report.impact_assessment is not None
    assert strict_report.impact_assessment.direction == ImpactDirection.NEUTRAL

    # Custom YAML config file changes lookback_days and credibility weighting
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "evidence_policy:\n  max_source_age_days: 7\n"
        "confidence_bounds:\n  min_sources_for_high_confidence: 10\n",
        encoding="utf-8",
    )
    yaml_report = research(
        subject="NVIDIA", as_of=as_of, providers=providers, config_path=custom_yaml
    )
    assert yaml_report.research_period_days == 7
    assert yaml_report.impact_assessment is not None
    assert yaml_report.impact_assessment.confidence < default_report.impact_assessment.confidence


def test_analyzer_respects_custom_credibility_weights() -> None:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    claims = [
        FactualClaim(
            statement="Primary filing positive.",
            category="company",
            citation=SourceCitation(
                source_id="p1",
                title="10-Q",
                publisher="SEC",
                published_at=now,
                credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
            ),
            relevance_score=1.0,
            polarity=0.5,
        ),
        FactualClaim(
            statement="Wire negative.",
            category="news",
            citation=SourceCitation(
                source_id="w1",
                title="Wire",
                publisher="Reuters",
                published_at=now,
                credibility_tier=CredibilityTier.MAJOR_FINANCIAL_WIRE,
            ),
            relevance_score=1.0,
            polarity=-0.5,
        ),
    ]
    cfg = SkillConfig(
        credibility_tiers=CredibilityTiersConfig(
            primary_filing_or_policy=1.0, major_financial_wire=0.1
        )
    )
    rep = MarketIntelligenceAnalyzer(config=cfg).analyze("NVDA", claims, as_of=now)
    assert rep.assessment.score > 0.3
    assert rep.assessment.stance == SentimentStance.MIXED


def test_cli_invalid_config_returns_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["NVIDIA", "--config", str(tmp_path / "missing.yaml")])
    assert rc == 2
    assert "Error:" in capsys.readouterr().err
