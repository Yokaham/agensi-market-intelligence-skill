"""Evidence-weighted impact and sentiment assessment."""

from collections.abc import Sequence

from market_intelligence_skill.models import (
    ContentScope,
    EvaluatedEvidence,
    EvidenceStrength,
    ImpactAssessment,
    ImpactDirection,
    ImpactDuration,
    ImpactMagnitude,
    IndependenceStatus,
    RelevanceLevel,
    SentimentAssessment,
    SentimentStance,
)


class ImpactAssessor:
    """Assesses directional impact, magnitude, duration, and counterevidence."""

    def __init__(
        self,
        *,
        min_sources_for_high_confidence: int = 3,
        sparse_coverage_threshold: int = 1,
        directional_score_threshold: float = 0.15,
    ) -> None:
        self._min_sources_for_high_confidence = max(1, min_sources_for_high_confidence)
        self._sparse_coverage_threshold = max(0, sparse_coverage_threshold)
        self._directional_score_threshold = max(0.0, min(1.0, directional_score_threshold))

    def assess(
        self,
        evidence: Sequence[EvaluatedEvidence],
        *,
        is_ambiguous: bool = False,
    ) -> tuple[ImpactAssessment, SentimentAssessment]:
        relevant = [e for e in evidence if e.relevance_level != RelevanceLevel.UNRELATED]
        independent_relevant = [
            e for e in relevant if e.independence_status == IndependenceStatus.ORIGINAL
        ]

        limitations: list[str] = [
            "Positive news or favorable fundamentals do not guarantee positive future price movement.",
            "Qualitative sentiment and impact assessments reflect available cited evidence, not objective certainty.",
        ]
        if is_ambiguous:
            limitations.append(
                "Subject identification is ambiguous; impact assessment may span distinct entities."
            )

        if not relevant:
            limitations.append("No relevant cited evidence available to assess impact.")
            return (
                ImpactAssessment(
                    direction=ImpactDirection.UNKNOWN,
                    magnitude=ImpactMagnitude.INDETERMINATE,
                    relevance=RelevanceLevel.UNRELATED,
                    duration=ImpactDuration.UNKNOWN,
                    confidence=0.0,
                    supporting_evidence=(),
                    counterevidence=(),
                    limitations=tuple(limitations),
                ),
                SentimentAssessment(
                    stance=SentimentStance.UNCERTAIN,
                    score=0.0,
                    confidence=0.0,
                    rationale="Insufficient relevant cited evidence to form a directional assessment.",
                ),
            )

        # If all relevant evidence is pure speculation, do not form a confident directional call
        non_speculative = [
            e for e in relevant if e.evidence_strength != EvidenceStrength.SPECULATION
        ]
        if not non_speculative:
            limitations.append(
                "Available evidence consists solely of unverified speculation; directional impact is unknown."
            )
            return (
                ImpactAssessment(
                    direction=ImpactDirection.UNKNOWN,
                    magnitude=ImpactMagnitude.INDETERMINATE,
                    relevance=self._highest_relevance(relevant),
                    duration=ImpactDuration.UNKNOWN,
                    confidence=0.1,
                    supporting_evidence=tuple(e.title for e in relevant[:3]),
                    counterevidence=(),
                    limitations=tuple(limitations),
                ),
                SentimentAssessment(
                    stance=SentimentStance.UNCERTAIN,
                    score=0.0,
                    confidence=0.1,
                    rationale="Only unverified or speculative sources were found.",
                ),
            )

        weighted_sum = sum(e.polarity * e.effective_weight for e in relevant)
        total_weight = sum(e.effective_weight for e in relevant)
        score = max(-1.0, min(1.0, weighted_sum / total_weight)) if total_weight > 0 else 0.0

        pos_items = [e for e in independent_relevant if e.polarity > 0.1]
        neg_items = [e for e in independent_relevant if e.polarity < -0.1]
        credible_pos = [e for e in pos_items if e.evidence_strength != EvidenceStrength.SPECULATION]
        credible_neg = [e for e in neg_items if e.evidence_strength != EvidenceStrength.SPECULATION]
        spec_items = [
            e for e in independent_relevant if e.evidence_strength == EvidenceStrength.SPECULATION
        ]
        neutral_items = [e for e in independent_relevant if -0.1 <= e.polarity <= 0.1]

        if credible_pos and credible_neg:
            direction = ImpactDirection.MIXED
            stance = SentimentStance.MIXED
            limitations.append(
                "Conflicting positive and negative evidence exists across cited sources."
            )
        elif score >= self._directional_score_threshold and credible_pos:
            direction = ImpactDirection.POSITIVE
            stance = SentimentStance.FAVORABLE
        elif score <= -self._directional_score_threshold and credible_neg:
            direction = ImpactDirection.NEGATIVE
            stance = SentimentStance.UNFAVORABLE
        elif neutral_items or abs(score) < self._directional_score_threshold:
            direction = ImpactDirection.NEUTRAL
            stance = SentimentStance.UNCERTAIN
        else:
            direction = ImpactDirection.UNKNOWN
            stance = SentimentStance.UNCERTAIN

        if spec_items and (credible_pos or credible_neg):
            limitations.append(
                f"{len(spec_items)} unverified/speculative claim(s) were down-weighted "
                "and not allowed to override credible evidence."
            )

        if len(independent_relevant) <= self._sparse_coverage_threshold:
            limitations.append(
                f"Sparse independent evidence (<= {self._sparse_coverage_threshold} independent source(s)); "
                "confidence is reduced."
            )
        if len(relevant) > len(independent_relevant):
            limitations.append(
                f"{len(relevant) - len(independent_relevant)} syndicated/duplicate item(s) "
                "were down-weighted to prevent double-counting."
            )

        coverage_factor = min(
            1.0, len(independent_relevant) / float(self._min_sources_for_high_confidence)
        )
        strength_avg = sum(e.effective_weight for e in independent_relevant) / max(
            1, len(independent_relevant)
        )
        confidence = round(
            min(0.95, abs(score) * 0.45 + coverage_factor * 0.35 + strength_avg * 0.20),
            3,
        )
        if is_ambiguous:
            confidence = round(min(confidence, 0.45), 3)

        magnitude = self._assess_magnitude(
            relevant,
            score,
            len(independent_relevant),
            directional_threshold=self._directional_score_threshold,
        )
        duration = self._assess_duration(relevant)
        highest_rel = self._highest_relevance(relevant)

        if direction == ImpactDirection.POSITIVE:
            supporting = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in credible_pos[:5]
            )
            counter = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in neg_items[:4]
            )
        elif direction == ImpactDirection.NEGATIVE:
            supporting = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in credible_neg[:5]
            )
            counter = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in pos_items[:4]
            )
        elif direction == ImpactDirection.MIXED:
            supporting = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in credible_pos[:5]
            )
            counter = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in credible_neg[:4]
            )
        else:
            supporting = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in relevant[:5]
            )
            counter = tuple(
                f"{e.title} ({e.original_publisher}, {e.evidence_strength.value})"
                for e in neg_items[:4]
            )

        impact = ImpactAssessment(
            direction=direction,
            magnitude=magnitude,
            relevance=highest_rel,
            duration=duration,
            confidence=confidence,
            supporting_evidence=supporting,
            counterevidence=counter,
            limitations=tuple(limitations),
        )
        sentiment = SentimentAssessment(
            stance=stance,
            score=round(score, 4),
            confidence=confidence,
            rationale=(
                f"Weighted across {len(independent_relevant)} independent relevant item(s) "
                f"({len(relevant)} total relevant); no numerical return forecast implied."
            ),
        )
        return impact, sentiment

    @staticmethod
    def _highest_relevance(items: Sequence[EvaluatedEvidence]) -> RelevanceLevel:
        order = (
            RelevanceLevel.DIRECT,
            RelevanceLevel.INDUSTRY,
            RelevanceLevel.INDIRECT,
            RelevanceLevel.UNRELATED,
        )
        present = {e.relevance_level for e in items}
        for level in order:
            if level in present:
                return level
        return RelevanceLevel.UNRELATED

    @staticmethod
    def _assess_magnitude(
        items: Sequence[EvaluatedEvidence],
        score: float,
        independent_count: int,
        *,
        directional_threshold: float = 0.15,
    ) -> ImpactMagnitude:
        if independent_count == 0:
            return ImpactMagnitude.INDETERMINATE
        has_primary_direct = any(
            e.relevance_level == RelevanceLevel.DIRECT
            and e.evidence_strength == EvidenceStrength.DIRECT_FACT
            and e.content_scope != ContentScope.METADATA_ONLY
            for e in items
        )
        if (
            has_primary_direct
            and abs(score) >= max(0.35, directional_threshold)
            and independent_count >= 2
        ):
            return ImpactMagnitude.HIGH
        if abs(score) >= directional_threshold or independent_count >= 2:
            return ImpactMagnitude.MEDIUM
        return ImpactMagnitude.LOW

    @staticmethod
    def _assess_duration(items: Sequence[EvaluatedEvidence]) -> ImpactDuration:
        text = " ".join(f"{e.title} {e.summary}" for e in items).casefold()
        if any(
            w in text
            for w in (
                "10-k",
                "10-q",
                "regulation",
                "export control",
                "tariff",
                "structural",
                "capacity",
                "multi-year",
                "policy rate",
            )
        ):
            return ImpactDuration.LONG_TERM
        if any(w in text for w in ("quarter", "guidance", "outlook", "expansion", "partnership")):
            return ImpactDuration.MEDIUM_TERM
        if items:
            return ImpactDuration.SHORT_TERM
        return ImpactDuration.UNKNOWN
