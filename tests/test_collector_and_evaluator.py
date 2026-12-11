"""Tests for EvidenceCollector, EvidenceNormalizer, and EvidenceEvaluator."""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from market_intelligence_skill import (
    CredibilityTier,
    EntityResolver,
    EvidenceCollector,
    EvidenceEvaluator,
    EvidenceNormalizer,
    EvidenceStrength,
    IndependenceStatus,
    RelevanceLevel,
    ResearchPlanner,
    ResearchRequest,
)
from market_intelligence_skill.evaluator import is_sufficient_evidence
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
    FederalReserveRSSProvider,
    GDELTDocProvider,
    RateLimiter,
    YahooFinanceRSSProvider,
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
            raise EvidenceProviderError(f"{self._name} upstream failure")
        return list(self._items)


def test_collector_isolates_provider_failures_dedups_and_filters_as_of() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    retrieved = datetime(2026, 12, 11, 0, 1, tzinfo=UTC)

    dup_url = "https://example.com/news/nvda-chip?utm_source=test"
    sec_item = EvidenceItem(
        canonical_url=dup_url,
        title="NVIDIA files Form 10-Q",
        summary="Quarterly filing.",
        publisher="SEC EDGAR",
        category="company_filing",
        published_at=as_of - timedelta(days=5),
        retrieved_at=retrieved,
        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
    )
    yahoo_dup = EvidenceItem(
        canonical_url="https://example.com/news/nvda-chip",
        title="NVIDIA files Form 10-Q",
        summary="Syndicated.",
        publisher="Reuters",
        category="financial_news",
        published_at=as_of - timedelta(days=5),
        retrieved_at=retrieved,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    future_item = EvidenceItem(
        canonical_url="https://example.com/news/future",
        title="Future NVIDIA news",
        summary="Should be excluded.",
        publisher="Reuters",
        category="financial_news",
        published_at=as_of + timedelta(hours=2),
        retrieved_at=retrieved,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )

    providers = (
        _StubProvider("sec_edgar_submissions", [sec_item]),
        _StubProvider("yahoo_finance_rss", [yahoo_dup, future_item]),
        _StubProvider("gdelt_doc_2", fail=True),
        _StubProvider("federal_reserve_rss", fail=True),
    )

    req = ResearchRequest(subject="NVIDIA", as_of=as_of)
    entity = EntityResolver().resolve(req.subject)
    plan = ResearchPlanner().plan(req, entity)
    result = EvidenceCollector(providers).collect(plan)

    assert len(result.items) == 1
    assert result.items[0].item.credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
    assert result.items[0].item.retrieved_at == retrieved
    assert result.items[0].item.published_at <= as_of
    assert result.duplicates_removed == 1

    status_map = {s.provider_name: s for s in result.provider_statuses}
    assert status_map["sec_edgar_submissions"].succeeded is True
    assert status_map["yahoo_finance_rss"].succeeded is True
    assert status_map["gdelt_doc_2"].succeeded is False
    assert "upstream failure" in (status_map["gdelt_doc_2"].error_message or "")


def test_collector_handles_invalid_xml_and_missing_dates_via_adapters() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    yahoo = YahooFinanceRSSProvider(rate_limiter=RateLimiter(0.0))
    fed = FederalReserveRSSProvider(rate_limiter=RateLimiter(0.0))

    rss_missing_date = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>No date item</title><link>https://example.com/1</link></item>
      <item><title>Valid NVIDIA item</title><link>https://example.com/2</link>
            <pubDate>Thu, 10 Dec 2026 10:00:00 +0000</pubDate></item>
    </channel></rss>"""

    def _mock_http(url: str, **kwargs: object) -> str:
        _ = kwargs
        if "yahoo.com" in url:
            return rss_missing_date
        if "federalreserve.gov" in url:
            return "<broken-xml"
        return '{"articles": []}'

    req = ResearchRequest(subject="NVIDIA", as_of=as_of)
    entity = EntityResolver().resolve(req.subject)
    plan = ResearchPlanner().plan(req, entity)

    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_http
    ):
        result = EvidenceCollector(
            (yahoo, fed, GDELTDocProvider(rate_limiter=RateLimiter(0.0)))
        ).collect(plan)

    assert len(result.items) == 1
    assert result.items[0].item.title == "Valid NVIDIA item"
    status_map = {s.provider_name: s for s in result.provider_statuses}
    assert status_map["federal_reserve_rss"].succeeded is False
    assert status_map["yahoo_finance_rss"].succeeded is True


def test_evaluator_syndication_credibility_and_weak_evidence() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    req = ResearchRequest(subject="NVIDIA", as_of=as_of)
    entity = EntityResolver().resolve(req.subject)
    plan = ResearchPlanner().plan(req, entity)

    # 1 primary source + 3 syndicated aggregator copies of the same headline + 1 speculative blog
    from market_intelligence_skill.collector import CollectedEvidence

    collected = [
        CollectedEvidence(
            item=EvidenceItem(
                canonical_url=f"https://syndicate-{i}.example.com/nvda",
                title="NVIDIA announces next-generation AI platform",
                summary="New platform launched.",
                publisher="Reuters" if i == 0 else f"Site{i}",
                category="financial_news",
                published_at=as_of - timedelta(hours=5 + i),
                retrieved_at=as_of,
                credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
            ),
            source_provider="yahoo_finance_rss" if i == 0 else "gdelt_doc_2",
        )
        for i in range(4)
    ]
    collected.append(
        CollectedEvidence(
            item=EvidenceItem(
                canonical_url="https://blog.example.com/rumor",
                title="Rumor: NVIDIA unconfirmed supply rumor",
                summary="Speculation on forums.",
                publisher="UnknownBlog",
                category="financial_news",
                published_at=as_of - timedelta(hours=2),
                retrieved_at=as_of,
                credibility_tier=CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL,
            ),
            source_provider="gdelt_doc_2",
        )
    )

    normalized = EvidenceNormalizer().normalize(collected)
    evaluated = EvidenceEvaluator().evaluate(normalized, plan)

    # Aggregator credibility must never be upgraded even when original publisher is Reuters
    agg_items = [e for e in evaluated if e.source_provider in ("yahoo_finance_rss", "gdelt_doc_2")]
    assert any(
        e.original_publisher == "Reuters"
        and e.credibility_tier == CredibilityTier.AGGREGATOR_OR_DISCOVERY
        for e in agg_items
    )

    # Only 1 item in the syndicated cluster is ORIGINAL; the other 3 are SYNDICATED
    originals = [
        e
        for e in evaluated
        if "next-generation" in e.title and e.independence_status == IndependenceStatus.ORIGINAL
    ]
    syndicated = [
        e
        for e in evaluated
        if "next-generation" in e.title and e.independence_status == IndependenceStatus.SYNDICATED
    ]
    assert len(originals) == 1
    assert len(syndicated) == 3
    assert syndicated[0].effective_weight < originals[0].effective_weight

    # Weak speculation classified properly
    spec = next(e for e in evaluated if "Rumor" in e.title)
    assert spec.evidence_strength == EvidenceStrength.SPECULATION
    assert spec.relevance_level == RelevanceLevel.DIRECT

    # With only 1 non-speculative independent item + 1 speculation item, check sufficiency
    assert is_sufficient_evidence([originals[0]], min_independent=2) is False
