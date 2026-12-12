"""Evidence-first analyzer enforcing citations, timestamps, and uncertainty."""

from collections.abc import Sequence
from datetime import UTC, datetime

from market_intelligence_skill.config import SkillConfig
from market_intelligence_skill.models import (
    CredibilityTier,
    FactualClaim,
    ResearchReport,
    SentimentAssessment,
    SentimentStance,
    SourceCitation,
)


def _is_eligible_as_of(citation: SourceCitation, as_of: datetime) -> bool:
    if citation.published_at is None and citation.observed_at is None:
        return False
    if citation.published_at is not None and citation.published_at > as_of:
        return False
    return not (citation.observed_at is not None and citation.observed_at > as_of)


class MarketIntelligenceAnalyzer:
    """Synthesizes timestamped, cited claims into an evidence-bounded ResearchReport."""

    def __init__(self, *, config: SkillConfig | None = None) -> None:
        self._config = config or SkillConfig()
        self._weights: dict[CredibilityTier, float] = (
            self._config.credibility_tiers.to_tier_weights()
        )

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
                (c for c in claims if _is_eligible_as_of(c.citation, now)),
                key=lambda c: c.citation.published_at or c.citation.observed_at or now,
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
            w = self._weights[claim.citation.credibility_tier] * max(0.1, claim.relevance_score)
            weighted_sum += claim.polarity * w
            total_weight += w

        score = max(-1.0, min(1.0, weighted_sum / total_weight)) if total_weight > 0 else 0.0
        min_high = self._config.confidence_bounds.min_sources_for_high_confidence
        sparse_thresh = self._config.confidence_bounds.sparse_coverage_threshold
        dir_thresh = self._config.evaluation.directional_score_threshold
        coverage_factor = min(1.0, len(causal_claims) / float(min_high))
        confidence = round(min(1.0, abs(score) * 0.6 + coverage_factor * 0.4), 4)

        if len(causal_claims) <= sparse_thresh:
            limitations.append(
                f"Sparse source coverage (<= {sparse_thresh} independent claim(s)); low certainty."
            )

        pos_count = sum(1 for c in causal_claims if c.polarity > 0.1)
        neg_count = sum(1 for c in causal_claims if c.polarity < -0.1)
        if pos_count > 0 and neg_count > 0:
            stance = SentimentStance.MIXED
            limitations.append("Conflicting evidence present across cited sources.")
        elif score >= dir_thresh:
            stance = SentimentStance.FAVORABLE
        elif score <= -dir_thresh:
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
