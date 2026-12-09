"""Unit tests for Market Intelligence Analyst evidence, timestamps, and uncertainty."""

from datetime import UTC, datetime, timedelta

import pytest

from market_intelligence_skill import (
    CredibilityTier,
    FactualClaim,
    MarketIntelligenceAnalyzer,
    SentimentStance,
    SourceCitation,
)


def test_empty_evidence_returns_uncertain_and_explicit_limitation() -> None:
    analyzer = MarketIntelligenceAnalyzer()
    report = analyzer.analyze("NVDA", [])
    assert report.assessment.stance == SentimentStance.UNCERTAIN
    assert report.assessment.confidence == 0.0
    assert any("No timestamped evidence" in lim for lim in report.limitations)


def test_naive_timestamp_rejected() -> None:
    with pytest.raises(ValueError, match="UTC"):
        SourceCitation(
            source_id="s1",
            title="Test",
            publisher="Wire",
            published_at=datetime(2026, 1, 1, 12, 0),
        )


def test_future_claims_filtered_and_mixed_evidence_detected() -> None:
    t0 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    c1 = FactualClaim(
        statement="Company announced new AI chip partnership.",
        category="company",
        citation=SourceCitation(
            source_id="c1",
            title="Partnership release",
            publisher="Reuters",
            published_at=t0 - timedelta(hours=2),
            credibility_tier=CredibilityTier.MAJOR_FINANCIAL_WIRE,
        ),
        relevance_score=0.9,
        polarity=0.8,
    )
    c2 = FactualClaim(
        statement="Export restriction review initiated by regulator.",
        category="policy",
        citation=SourceCitation(
            source_id="c2",
            title="Policy notice",
            publisher="GovGazette",
            published_at=t0 - timedelta(hours=1),
            credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
        ),
        relevance_score=0.95,
        polarity=-0.7,
    )
    c_future = FactualClaim(
        statement="Future claim should be excluded",
        category="company",
        citation=SourceCitation(
            source_id="c3",
            title="Future",
            publisher="Wire",
            published_at=t0 + timedelta(hours=1),
        ),
        relevance_score=1.0,
        polarity=1.0,
    )

    report = MarketIntelligenceAnalyzer().analyze("NVDA", [c1, c2, c_future], as_of=t0)
    assert len(report.facts) == 2
    assert report.assessment.stance == SentimentStance.MIXED
    assert any("Conflicting evidence" in lim for lim in report.limitations)
    assert any("not guarantee positive future price" in lim for lim in report.limitations)
