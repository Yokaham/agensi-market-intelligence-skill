"""Example usage of the standalone Market Intelligence Analyst skill."""

from datetime import UTC, datetime, timedelta

from market_intelligence_skill import (
    CredibilityTier,
    FactualClaim,
    MarketIntelligenceAnalyzer,
    SourceCitation,
)

if __name__ == "__main__":
    now = datetime.now(UTC)
    claims = [
        FactualClaim(
            statement="Central bank held policy rate steady while signaling data dependence.",
            category="macro",
            citation=SourceCitation(
                source_id="cb-1",
                title="Monetary Policy Statement",
                publisher="Federal Reserve",
                published_at=now - timedelta(hours=3),
                credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
            ),
            relevance_score=0.9,
            polarity=0.25,
        )
    ]
    report = MarketIntelligenceAnalyzer().analyze("US Equities", claims, as_of=now)
    print(report.model_dump_json(indent=2))
