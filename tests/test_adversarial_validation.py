"""Adversarial validation tests for Phase 3 Research Intelligence Engine."""

from datetime import UTC, datetime, timedelta

import pytest

from market_intelligence_skill import (
    CredibilityTier,
    EntityResolver,
    FindingClassification,
    ImpactDirection,
    ImpactMagnitude,
    RelationshipType,
    ResearchFinding,
    ResearchPlanner,
    ResearchReport,
    ResearchRequest,
    SentimentAssessment,
    SentimentStance,
    SourceCitation,
    research,
)
from market_intelligence_skill.cli import main as cli_main
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
    RateLimiter,
)


class _StubProvider(EvidenceProvider):
    def __init__(
        self, name: str, items: list[EvidenceItem] | None = None, *, fail: bool = False
    ) -> None:
        super().__init__(rate_limiter=RateLimiter(0.0))
        self._name = name
        self._items = items or []
        self._fail = fail

    @property
    def provider_name(self) -> str:
        return self._name

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        _ = query, retrieved_at
        if self._fail:
            raise EvidenceProviderError(f"{self._name} failed")
        return list(self._items)


def test_adversarial_a_ambiguous_entity_delta() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    entity = EntityResolver().resolve("Delta")
    assert entity.is_ambiguous is True
    assert len(entity.candidates) >= 2

    plan = ResearchPlanner().plan(ResearchRequest(subject="Delta", as_of=as_of), entity)
    scheduled_providers = {t.provider_name for t in plan.tasks}
    assert "sec_edgar_submissions" not in scheduled_providers
    assert "yahoo_finance_rss" not in scheduled_providers

    report = research(
        subject="Delta",
        as_of=as_of,
        providers=(_StubProvider("gdelt_doc_2", []), _StubProvider("federal_reserve_rss", [])),
    )
    assert report.entity is not None and report.entity.is_ambiguous is True
    assert report.impact_assessment is not None
    assert report.impact_assessment.direction == ImpactDirection.UNKNOWN


def test_adversarial_b_contradictory_credible_evidence() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    providers = (
        _StubProvider(
            "sec_edgar_submissions",
            [
                EvidenceItem(
                    canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/1/10q.htm",
                    title="NVIDIA CORP SEC Form 10-Q reports record revenue growth",
                    summary="Strong demand expansion in data center.",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=as_of - timedelta(days=3),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                )
            ],
        ),
        _StubProvider(
            "gdelt_doc_2",
            [
                EvidenceItem(
                    canonical_url="https://reuters.com/nvda-export-ban",
                    title="US Department of Commerce announces new export restriction on NVIDIA chips",
                    summary="New export control ban creates revenue headwind.",
                    publisher="reuters.com",
                    category="policy_and_macro",
                    published_at=as_of - timedelta(days=1),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                )
            ],
        ),
    )
    report = research(subject="NVIDIA", as_of=as_of, providers=providers)
    assert len(report.facts) == 2
    assert report.assessment.stance == SentimentStance.MIXED
    assert report.impact_assessment is not None
    assert report.impact_assessment.direction == ImpactDirection.MIXED
    assert len(report.impact_assessment.supporting_evidence) >= 1
    assert len(report.impact_assessment.counterevidence) >= 1
    assert any("Conflicting" in lim for lim in report.limitations)


def test_adversarial_c_syndicated_reporting_not_overcounted() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    syndicated_items = [
        EvidenceItem(
            canonical_url=f"https://mirror-{i}.example.com/nvda-news",
            title="NVIDIA announces new data center partnership",
            summary="Partnership expansion announced.",
            publisher=f"MirrorSite{i}",
            category="policy_and_macro",
            published_at=as_of - timedelta(hours=i + 1),
            retrieved_at=as_of,
            credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
        )
        for i in range(6)
    ]
    report = research(
        subject="NVIDIA",
        as_of=as_of,
        providers=(_StubProvider("gdelt_doc_2", syndicated_items),),
    )
    assert any("syndicated/duplicate" in lim for lim in report.limitations)
    # 1 independent item -> sparse coverage limitation must still trigger!
    assert any("Sparse independent evidence" in lim for lim in report.limitations)


def test_adversarial_d_weak_speculation_cannot_dominate_official_filing() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    providers = (
        _StubProvider(
            "sec_edgar_submissions",
            [
                EvidenceItem(
                    canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/1/10q.htm",
                    title="NVIDIA CORP SEC Form 10-Q reports strong revenue growth and profit",
                    summary="Official filing confirms strong demand and expansion.",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=as_of - timedelta(days=2),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                )
            ],
        ),
        _StubProvider(
            "gdelt_doc_2",
            [
                EvidenceItem(
                    canonical_url="https://social-blog.example.com/nvda-rumor",
                    title="Unconfirmed rumor: social media speculation of NVIDIA slowdown and recall",
                    summary="Anonymous blog rumor claims losses.",
                    publisher="RandomBlog",
                    category="policy_and_macro",
                    published_at=as_of - timedelta(hours=4),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL,
                )
            ],
        ),
    )
    report = research(subject="NVIDIA", as_of=as_of, providers=providers)
    assert report.impact_assessment is not None
    # Official filing wins over unverified speculation
    assert report.impact_assessment.direction == ImpactDirection.POSITIVE
    assert report.assessment.stance == SentimentStance.FAVORABLE
    assert any("speculative" in lim.lower() for lim in report.limitations)


def test_adversarial_e_insufficient_evidence() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    report = research(
        subject="NVIDIA",
        as_of=as_of,
        providers=(_StubProvider("sec_edgar_submissions", []), _StubProvider("gdelt_doc_2", [])),
    )
    assert report.impact_assessment is not None
    assert report.impact_assessment.direction == ImpactDirection.UNKNOWN
    assert report.impact_assessment.magnitude == ImpactMagnitude.INDETERMINATE
    assert report.assessment.stance == SentimentStance.UNCERTAIN
    assert report.assessment.confidence == 0.0
    assert report.findings == ()


def test_adversarial_f_provider_failure_disclosed_and_evidence_retained() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    report = research(
        subject="NVIDIA",
        as_of=as_of,
        providers=(
            _StubProvider(
                "sec_edgar_submissions",
                [
                    EvidenceItem(
                        canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/1/10q.htm",
                        title="NVIDIA CORP SEC Form 10-Q",
                        summary="Quarterly report.",
                        publisher="SEC EDGAR",
                        category="company_filing",
                        published_at=as_of - timedelta(days=5),
                        retrieved_at=as_of,
                        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                    )
                ],
            ),
            _StubProvider("yahoo_finance_rss", fail=True),
            _StubProvider("gdelt_doc_2", fail=True),
        ),
    )
    assert len(report.facts) == 1
    assert any("yahoo_finance_rss" in g for g in report.information_gaps)
    assert any("gdelt_doc_2" in g for g in report.information_gaps)


def test_adversarial_g_citation_integrity_rejects_uncollected_source() -> None:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    fabricated_cite = SourceCitation(
        source_id="fabricated-999",
        title="Invented Article",
        publisher="FakeWire",
        url="https://fake.example.com/invented",
        published_at=now,
    )
    with pytest.raises(ValueError, match="Citation integrity violation"):
        ResearchReport(
            subject="NVIDIA Corporation",
            generated_at=now,
            facts=(),
            assessment=SentimentAssessment(
                stance=SentimentStance.UNCERTAIN,
                score=0.0,
                confidence=0.0,
                rationale="Test",
            ),
            interpretations=(),
            key_risks=(),
            limitations=(),
            findings=(
                ResearchFinding(
                    description="Unsupported claim",
                    classification=FindingClassification.FACT,
                    citations=(fabricated_cite,),
                    impact_direction=ImpactDirection.NEUTRAL,
                    impact_magnitude=ImpactMagnitude.LOW,
                    confidence=0.5,
                ),
            ),
            sources=(),
        )


def test_indirect_macro_release_does_not_create_false_regulator_link() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    report = research(
        subject="NVIDIA",
        as_of=as_of,
        providers=(
            _StubProvider(
                "federal_reserve_rss",
                [
                    EvidenceItem(
                        canonical_url="https://www.federalreserve.gov/monetary20261209a.htm",
                        title="Federal Reserve issues FOMC statement on interest rate policy",
                        summary="FOMC held the policy rate steady.",
                        publisher="Federal Reserve",
                        category="macroeconomic",
                        published_at=as_of - timedelta(days=2),
                        retrieved_at=as_of,
                        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                    )
                ],
            ),
        ),
    )
    reg_targets = {
        r.target_entity
        for r in report.relationships
        if r.relationship_type == RelationshipType.REGULATOR
    }
    assert "Federal Reserve" not in reg_targets
    assert "FOMC" not in reg_targets


def test_cli_invalid_as_of_returns_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["NVIDIA", "--as-of", "not-a-timestamp"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Error:" in err
