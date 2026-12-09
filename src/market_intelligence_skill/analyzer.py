"""Evidence-first analyzer enforcing citations, timestamps, and uncertainty."""

from collections.abc import Sequence
from datetime import UTC, datetime

from market_intelligence_skill.models import (
    CredibilityTier,
    FactualClaim,
    ResearchReport,
    SentimentAssessment,
    SentimentStance,
)

_CREDIBILITY_WEIGHTS: dict[CredibilityTier, float] = {
    CredibilityTier.PRIMARY_FILING_OR_POLICY: 1.0,
    CredibilityTier.MAJOR_FINANCIAL_WIRE: 0.85,
    CredibilityTier.INDUSTRY_TRADE_PRESS: 0.70,
    CredibilityTier.AGGREGATOR_OR_DISCOVERY: 0.50,
    CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL: 0.35,
}


class MarketIntelligenceAnalyzer:
    """Synthesizes timestamped, cited claims into an evidence-bounded ResearchReport."""

    def analyze(
        self,
        subject: str,
        claims: Sequence[FactualClaim],
        *,
        as_of: datetime | None = None,
    ) -> ResearchReport:
        now = as_of or datetime.now(UTC)
        causal_claims = tuple(
            sorted(
                (c for c in claims if c.citation.published_at <= now),
                key=lambda c: c.citation.published_at,
                reverse=True,
            )
        )

        limitations: list[str] = [
            "Positive news or favorable fundamentals do not guarantee positive future price movement."
        ]
        if not causal_claims:
            limitations.append(
                f"No timestamped evidence available for '{subject}' as of {now.isoformat()}."
            )
            return ResearchReport(
                subject=subject,
                generated_at=now,
                facts=(),
                assessment=SentimentAssessment(
                    stance=SentimentStance.UNCERTAIN,
                    score=0.0,
                    confidence=0.0,
                    rationale="Insufficient cited evidence to form a directional assessment.",
                ),
                interpretations=(),
                key_risks=("Insufficient source coverage prevents reliable risk estimation.",),
                limitations=tuple(limitations),
            )

        weighted_sum = 0.0
        total_weight = 0.0
        for claim in causal_claims:
            w = _CREDIBILITY_WEIGHTS[claim.citation.credibility_tier] * max(
                0.1, claim.relevance_score
            )
            weighted_sum += claim.polarity * w
            total_weight += w

        score = max(-1.0, min(1.0, weighted_sum / total_weight)) if total_weight > 0 else 0.0
        coverage_factor = min(1.0, len(causal_claims) / 3.0)
        confidence = round(min(1.0, abs(score) * 0.6 + coverage_factor * 0.4), 4)

        if len(causal_claims) < 2:
            limitations.append("Sparse source coverage (< 2 independent claims); low certainty.")

        pos_count = sum(1 for c in causal_claims if c.polarity > 0.1)
        neg_count = sum(1 for c in causal_claims if c.polarity < -0.1)
        if pos_count > 0 and neg_count > 0:
            stance = SentimentStance.MIXED
            limitations.append("Conflicting evidence present across cited sources.")
        elif score >= 0.15:
            stance = SentimentStance.FAVORABLE
        elif score <= -0.15:
            stance = SentimentStance.UNFAVORABLE
        else:
            stance = SentimentStance.UNCERTAIN

        interpretations = (
            (
                f"Weighted evidence across {len(causal_claims)} cited claim(s) indicates "
                f"{stance.value} conditions (score={score:+.2f}, confidence={confidence:.2f})."
            ),
        )
        risks = tuple(c.statement for c in causal_claims if c.polarity < 0.0) or (
            "No adverse catalysts identified in current sample; coverage may be incomplete.",
        )

        return ResearchReport(
            subject=subject,
            generated_at=now,
            facts=causal_claims,
            assessment=SentimentAssessment(
                stance=stance,
                score=score,
                confidence=confidence,
                rationale=f"Derived from {len(causal_claims)} timestamp-verified factual claims.",
            ),
            interpretations=interpretations,
            key_risks=risks,
            limitations=tuple(limitations),
        )
