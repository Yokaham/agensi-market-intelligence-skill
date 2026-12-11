"""Tests for RelationshipAnalyzer and ImpactAssessor."""

from datetime import UTC, datetime, timedelta

from market_intelligence_skill import (
    CredibilityTier,
    EntityResolver,
    EvaluatedEvidence,
    EvidenceStrength,
    ImpactAssessor,
    ImpactDirection,
    ImpactMagnitude,
    IndependenceStatus,
    RelationshipAnalyzer,
    RelationshipStatus,
    RelationshipType,
    RelevanceLevel,
)


def _make_ev(
    item_id: str,
    title: str,
    *,
    summary: str = "",
    polarity: float = 0.0,
    tier: CredibilityTier = CredibilityTier.MAJOR_FINANCIAL_WIRE,
    strength: EvidenceStrength = EvidenceStrength.REPORTED_CLAIM,
    relevance: RelevanceLevel = RelevanceLevel.DIRECT,
    hours_ago: int = 2,
) -> EvaluatedEvidence:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    return EvaluatedEvidence(
        item_id=item_id,
        title=title,
        summary=summary,
        publisher="TestWire",
        original_publisher="TestWire",
        source_provider="test_provider",
        canonical_url=f"https://example.com/{item_id}",
        category="financial_news",
        published_at=now - timedelta(hours=hours_ago),
        retrieved_at=now,
        age_days=hours_ago / 24.0,
        credibility_tier=tier,
        relevance_level=relevance,
        relevance_score=0.9 if relevance == RelevanceLevel.DIRECT else 0.7,
        evidence_strength=strength,
        independence_status=IndependenceStatus.ORIGINAL,
        cluster_id=f"c-{item_id}",
        polarity=polarity,
        entities=("NVIDIA",),
        effective_weight=0.8,
    )


def test_relationship_analysis_supported_unsupported_inferred_and_conflicting() -> None:
    entity = EntityResolver().resolve("NVIDIA")
    ev1 = _make_ev(
        "r1",
        "NVIDIA Form 10-Q cites TSMC as key foundry supplier",
        summary="Official filing confirms TSMC manufacturing dependency.",
        tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
        strength=EvidenceStrength.DIRECT_FACT,
    )
    ev2 = _make_ev(
        "r2",
        "NVIDIA competes with AMD in data center GPUs",
        summary="Rival AMD launched competing accelerator.",
        tier=CredibilityTier.MAJOR_FINANCIAL_WIRE,
        strength=EvidenceStrength.REPORTED_CLAIM,
    )
    ev3 = _make_ev(
        "r3",
        "Analysts cite strong AI demand and data center demand",
        summary="Industry trend outlook remains elevated.",
        tier=CredibilityTier.INDUSTRY_TRADE_PRESS,
        strength=EvidenceStrength.SECONDARY_INTERPRETATION,
    )
    ev4 = _make_ev(
        "r4",
        "Samsung denied reports it is a supplier for flagship chips",
        summary="Samsung is not a supplier for the new line.",
        tier=CredibilityTier.MAJOR_FINANCIAL_WIRE,
        strength=EvidenceStrength.REPORTED_CLAIM,
    )

    rels = RelationshipAnalyzer().analyze(
        entity,
        [ev1, ev2, ev3, ev4],
        known_competitors=("AMD", "Intel"),
        known_regulators=("SEC",),
    )

    # Supported CONFIRMED supplier
    tsmc_sup = [
        r
        for r in rels
        if r.relationship_type == RelationshipType.SUPPLIER and r.target_entity == "TSMC"
    ]
    assert len(tsmc_sup) == 1
    assert tsmc_sup[0].status == RelationshipStatus.CONFIRMED

    # Supported REPORTED competitor (AMD), while Intel was NOT mentioned -> must NOT be invented
    amd_comp = [
        r
        for r in rels
        if r.relationship_type == RelationshipType.COMPETITOR and r.target_entity == "AMD"
    ]
    intel_comp = [r for r in rels if r.target_entity == "Intel"]
    assert len(amd_comp) == 1
    assert amd_comp[0].status == RelationshipStatus.REPORTED
    assert len(intel_comp) == 0

    # Inferred industry trend
    trends = [r for r in rels if r.relationship_type == RelationshipType.INDUSTRY_TREND]
    assert len(trends) == 1
    assert trends[0].status == RelationshipStatus.INFERRED

    # Conflicting evidence flagged
    samsung_sup = [
        r
        for r in rels
        if r.relationship_type == RelationshipType.SUPPLIER and r.target_entity == "Samsung"
    ]
    assert len(samsung_sup) == 1
    assert len(samsung_sup[0].conflicting_evidence) == 1


def test_impact_assessment_all_directions_and_insufficient_evidence() -> None:
    assessor = ImpactAssessor()

    # Positive
    pos_imp, _ = assessor.assess(
        [
            _make_ev(
                "p1", "Revenue beats guidance", polarity=0.8, strength=EvidenceStrength.DIRECT_FACT
            ),
            _make_ev(
                "p2", "Strong demand expansion", polarity=0.7, strength=EvidenceStrength.DIRECT_FACT
            ),
        ]
    )
    assert pos_imp.direction == ImpactDirection.POSITIVE
    assert pos_imp.magnitude == ImpactMagnitude.HIGH

    # Negative
    neg_imp, _ = assessor.assess(
        [
            _make_ev(
                "n1", "Export ban imposed", polarity=-0.8, strength=EvidenceStrength.DIRECT_FACT
            ),
            _make_ev(
                "n2",
                "Antitrust investigation",
                polarity=-0.6,
                strength=EvidenceStrength.DIRECT_FACT,
            ),
        ]
    )
    assert neg_imp.direction == ImpactDirection.NEGATIVE

    # Mixed
    mix_imp, _ = assessor.assess(
        [
            _make_ev("m1", "Strong earnings growth", polarity=0.8),
            _make_ev("m2", "New tariff warning", polarity=-0.7),
        ]
    )
    assert mix_imp.direction == ImpactDirection.MIXED
    assert len(mix_imp.counterevidence) >= 1

    # Neutral
    neu_imp, _ = assessor.assess([_make_ev("u1", "Routine board meeting", polarity=0.0)])
    assert neu_imp.direction == ImpactDirection.NEUTRAL

    # Insufficient / Empty
    empty_imp, empty_sent = assessor.assess([])
    assert empty_imp.direction == ImpactDirection.UNKNOWN
    assert empty_imp.magnitude == ImpactMagnitude.INDETERMINATE
    assert empty_sent.confidence == 0.0

    # Speculation-only
    spec_imp, _ = assessor.assess(
        [
            _make_ev(
                "s1",
                "Unconfirmed social rumor",
                polarity=0.9,
                tier=CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL,
                strength=EvidenceStrength.SPECULATION,
            )
        ]
    )
    assert spec_imp.direction == ImpactDirection.UNKNOWN
