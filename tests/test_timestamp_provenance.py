"""Deterministic offline tests for Phase 3.1B timestamp provenance."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from market_intelligence_skill import (
    CredibilityTier,
    EntityResolver,
    EvidenceCollector,
    EvidenceEvaluator,
    ResearchPlanner,
    ResearchReport,
    ResearchRequest,
    SourceCitation,
    render_markdown,
    research,
)
from market_intelligence_skill.collector import CollectedEvidence
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceQuery,
    FederalReserveRSSProvider,
    GDELTDocProvider,
    RateLimiter,
    SECEdgarSubmissionsProvider,
    YahooFinanceRSSProvider,
)


def test_1_2_3_4_gdelt_seendate_populates_observed_at_not_published_at() -> None:
    retrieved = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
    payload = {
        "articles": [
            {
                "title": "NVIDIA semiconductor policy coverage",
                "url": "https://example.com/gdelt-1",
                "seendate": "20261209T080000Z",
                "domain": "reuters.com",
            }
        ]
    }
    gdelt = GDELTDocProvider(rate_limiter=RateLimiter(0.0))
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(payload),
    ):
        items = gdelt.fetch(EvidenceQuery(subject="NVIDIA"))

    assert len(items) == 1
    item = items[0]
    assert item.observed_at == datetime(2026, 12, 9, 8, 0, 0, tzinfo=UTC)
    assert item.published_at is None
    assert item.retrieved_at != item.observed_at
    assert item.retrieved_at.tzinfo == UTC
    _ = retrieved


def test_5_genuine_publication_timestamp_preserved_when_available() -> None:
    retrieved = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
    payload = {
        "articles": [
            {
                "title": "NVIDIA genuine pubdate article",
                "url": "https://example.com/gdelt-pub",
                "seendate": "20261210T100000Z",
                "pubdate": "2026-12-08T14:30:00Z",
                "domain": "ft.com",
            }
        ]
    }
    items = GDELTDocProvider.parse_gdelt_json(payload, "NVIDIA", retrieved)
    assert len(items) == 1
    assert items[0].published_at == datetime(2026, 12, 8, 14, 30, 0, tzinfo=UTC)
    assert items[0].observed_at == datetime(2026, 12, 10, 10, 0, 0, tzinfo=UTC)
    assert items[0].retrieved_at == retrieved


def test_6_naive_observed_or_published_timestamps_rejected() -> None:
    naive = datetime(2026, 12, 9, 8, 0)
    utc_now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="UTC"):
        SourceCitation(
            source_id="s1",
            title="Test",
            publisher="Wire",
            published_at=None,
            observed_at=naive,
        )

    with pytest.raises(ValueError, match="UTC"):
        EvidenceItem(
            canonical_url="https://example.com/1",
            title="Test",
            summary="",
            publisher="GDELT",
            category="policy_and_macro",
            published_at=None,
            observed_at=naive,
            retrieved_at=utc_now,
            credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
        )


def test_7_recency_scoring_when_publication_time_is_unknown() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    req = ResearchRequest(subject="NVIDIA", as_of=as_of)
    plan = ResearchPlanner().plan(req, EntityResolver().resolve("NVIDIA"))

    # Item A: verified published_at just 1 hour ago
    verified_item = EvidenceItem(
        canonical_url="https://example.com/verified",
        title="NVIDIA announces data center expansion",
        summary="Expansion.",
        publisher="Reuters",
        category="financial_news",
        published_at=as_of - timedelta(hours=1),
        observed_at=None,
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    # Item B: GDELT-style item with observed_at 1 hour ago, published_at=None
    observed_only_item = EvidenceItem(
        canonical_url="https://example.com/observed-only",
        title="NVIDIA semiconductor export update",
        summary="Export.",
        publisher="ft.com",
        category="policy_and_macro",
        published_at=None,
        observed_at=as_of - timedelta(hours=1),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )

    evaluated = EvidenceEvaluator().evaluate(
        [
            CollectedEvidence(item=verified_item, source_provider="yahoo_finance_rss"),
            CollectedEvidence(item=observed_only_item, source_provider="gdelt_doc_2"),
        ],
        plan,
    )
    by_id = {e.canonical_url: e for e in evaluated}
    ev_ver = by_id["https://example.com/verified"]
    ev_obs = by_id["https://example.com/observed-only"]

    assert ev_ver.age_days is not None and ev_ver.age_days < 0.1
    assert ev_obs.age_days is None
    assert ev_obs.published_at is None
    assert ev_obs.observed_at == as_of - timedelta(hours=1)
    # Unverified publication date cannot receive full breaking-news recency boost
    assert ev_obs.effective_weight < ev_ver.effective_weight


def test_8_9_11_end_to_end_json_and_markdown_preserve_provenance_adversarial() -> None:
    """Adversarial test: fails immediately if GDELT seendate is ever assigned to published_at."""
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    gdelt_payload = {
        "articles": [
            {
                "title": "NVIDIA chip export restriction review",
                "url": "https://example.com/nvda-export",
                "seendate": "20261210T093000Z",
                "domain": "ft.com",
            }
        ]
    }
    gdelt = GDELTDocProvider(rate_limiter=RateLimiter(0.0))

    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(gdelt_payload),
    ):
        report = research(
            subject="NVIDIA",
            as_of=as_of,
            providers=(gdelt,),
        )

    assert len(report.sources) == 1
    src = report.sources[0]
    assert src.published_at is None
    assert src.observed_at == datetime(2026, 12, 10, 9, 30, 0, tzinfo=UTC)
    assert src.retrieved_at.tzinfo == UTC

    # JSON serialization preserves null published_at and non-null observed_at + retrieved_at
    parsed = json.loads(report.model_dump_json())
    rep_roundtrip = ResearchReport.model_validate(parsed)
    assert rep_roundtrip.sources[0].published_at is None
    assert rep_roundtrip.sources[0].observed_at == src.observed_at
    assert rep_roundtrip.sources[0].retrieved_at == src.retrieved_at

    # Markdown must NOT label seendate as Published:
    md = render_markdown(report)
    assert "Observed (publication date unknown): `2026-12-10T09:30:00+00:00`" in md
    assert "Published: `Unknown` | Observed: `2026-12-10T09:30:00+00:00`" in md
    assert "Published: `2026-12-10T09:30:00+00:00`" not in md
    assert any(
        "lacked a verified publisher publication timestamp" in g for g in report.information_gaps
    )


def test_10_existing_non_gdelt_providers_work_without_observed_at() -> None:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    yahoo_rss = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>NVDA news</title><link>https://example.com/y1</link>
      <pubDate>Thu, 10 Dec 2026 10:00:00 +0000</pubDate></item></channel></rss>"""
    fed_rss = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>FOMC statement</title><link>https://example.com/f1</link>
      <pubDate>Wed, 09 Dec 2026 14:00:00 +0000</pubDate></item></channel></rss>"""
    sec_json = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-Q"],
                "filingDate": ["2026-11-20"],
                "accessionNumber": ["0001045810-26-000100"],
                "primaryDocument": ["nvda-10q.htm"],
            }
        },
    }

    y_items = YahooFinanceRSSProvider.parse_rss(yahoo_rss, "NVDA", now)
    f_items = FederalReserveRSSProvider.parse_rss(fed_rss, "USD", now)
    s_items = SECEdgarSubmissionsProvider.parse_submissions_json(
        sec_json, "0001045810", "NVDA", now
    )

    for items in (y_items, f_items, s_items):
        assert len(items) == 1
        assert items[0].published_at is not None
        assert items[0].observed_at is None
        assert items[0].retrieved_at == now
    _ = EvidenceCollector  # keeps import clean


def test_finding_1_missing_both_timestamps_rejected_with_as_of_allowed_without() -> None:
    from market_intelligence_skill.providers import EvidenceProvider

    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    future_ret = as_of + timedelta(days=1)

    class _Stub(EvidenceProvider):
        def __init__(self, items: list[EvidenceItem]) -> None:
            super().__init__(rate_limiter=RateLimiter(0.0))
            self._items = items

        @property
        def provider_name(self) -> str:
            return "gdelt_doc_2"

        def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
            _ = query, retrieved_at
            return list(self._items)

    no_ts_item = EvidenceItem(
        canonical_url="https://example.com/no-ts",
        title="NVIDIA item with no timestamps",
        summary="No pub or obs timestamp.",
        publisher="Unknown",
        category="policy_and_macro",
        published_at=None,
        observed_at=None,
        retrieved_at=future_ret,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    valid_item = EvidenceItem(
        canonical_url="https://example.com/valid-obs",
        title="NVIDIA item with valid observation",
        summary="Valid obs.",
        publisher="Wire",
        category="policy_and_macro",
        published_at=None,
        observed_at=as_of - timedelta(hours=2),
        retrieved_at=future_ret,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )

    # Without as_of: both returned by fetch()
    no_cutoff = _Stub([no_ts_item, valid_item]).fetch(EvidenceQuery(subject="NVIDIA", as_of=None))
    assert len(no_cutoff) == 2

    # With as_of: item missing both timestamps is rejected; valid_item retained
    with_cutoff = _Stub([no_ts_item, valid_item]).fetch(
        EvidenceQuery(subject="NVIDIA", as_of=as_of)
    )
    assert len(with_cutoff) == 1
    assert with_cutoff[0].canonical_url == "https://example.com/valid-obs"

    # Collector also rejects item missing both timestamps (even if a provider bypassed fetch())
    class _BypassStub(_Stub):
        def fetch(self, query: EvidenceQuery) -> list[EvidenceItem]:
            _ = query
            return [no_ts_item, valid_item]

    plan = ResearchPlanner().plan(
        ResearchRequest(subject="NVIDIA", as_of=as_of), EntityResolver().resolve("NVIDIA")
    )
    col = EvidenceCollector((_BypassStub([no_ts_item, valid_item]),)).collect(plan)
    assert len(col.items) == 1
    assert col.items[0].item.canonical_url == "https://example.com/valid-obs"
    assert col.filtered_out_of_window >= 1


def test_finding_2_analyzer_enforces_as_of_on_published_and_observed() -> None:
    from market_intelligence_skill import FactualClaim, MarketIntelligenceAnalyzer

    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)

    def _claim(cid: str, pub: datetime | None, obs: datetime | None) -> FactualClaim:
        return FactualClaim(
            statement=f"Claim {cid}",
            category="news",
            citation=SourceCitation(
                source_id=cid,
                title=f"Title {cid}",
                publisher="Wire",
                published_at=pub,
                observed_at=obs,
            ),
            relevance_score=0.9,
            polarity=0.5,
        )

    claims = [
        # Pub before, obs after -> MUST be excluded
        _claim("pub_ok_obs_future", as_of - timedelta(days=2), as_of + timedelta(days=1)),
        # Pub before, obs before -> included
        _claim("pub_ok_obs_ok", as_of - timedelta(days=2), as_of - timedelta(days=1)),
        # Pub before, obs missing -> included
        _claim("pub_ok_obs_none", as_of - timedelta(days=2), None),
        # Pub missing, obs after -> MUST be excluded
        _claim("pub_none_obs_future", None, as_of + timedelta(days=1)),
        # Both missing -> MUST be excluded
        _claim("both_none", None, None),
    ]

    report = MarketIntelligenceAnalyzer().analyze("NVIDIA", claims, as_of=as_of)
    kept_ids = {f.citation.source_id for f in report.facts}
    assert kept_ids == {"pub_ok_obs_ok", "pub_ok_obs_none"}


def test_finding_3_direct_evaluator_rejects_future_pub_and_future_obs() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = ResearchPlanner().plan(
        ResearchRequest(subject="NVIDIA", as_of=as_of), EntityResolver().resolve("NVIDIA")
    )

    future_pub = EvidenceItem(
        canonical_url="https://example.com/fpub",
        title="NVIDIA future pub",
        summary="Future.",
        publisher="Wire",
        category="financial_news",
        published_at=as_of + timedelta(hours=3),
        observed_at=None,
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.MAJOR_FINANCIAL_WIRE,
    )
    future_obs = EvidenceItem(
        canonical_url="https://example.com/fobs",
        title="NVIDIA future obs",
        summary="Future.",
        publisher="ft.com",
        category="policy_and_macro",
        published_at=as_of - timedelta(days=1),
        observed_at=as_of + timedelta(hours=3),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )

    evaluated = EvidenceEvaluator().evaluate(
        [
            CollectedEvidence(item=future_pub, source_provider="yahoo_finance_rss"),
            CollectedEvidence(item=future_obs, source_provider="gdelt_doc_2"),
        ],
        plan,
    )
    assert evaluated == ()


def test_finding_4_conflicting_obs_before_pub_preserved_and_disclosed_once() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    pub_dt = as_of - timedelta(days=1)
    obs_dt = as_of - timedelta(days=4)

    gdelt_payload = {
        "articles": [
            {
                "title": "NVIDIA supply chain commentary",
                "url": "https://example.com/conflict-ts",
                "seendate": obs_dt.strftime("%Y%m%dT%H%M%SZ"),
                "pubdate": pub_dt.isoformat(),
                "domain": "ft.com",
            }
        ]
    }
    gdelt = GDELTDocProvider(rate_limiter=RateLimiter(0.0))

    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(gdelt_payload),
    ):
        report = research(subject="NVIDIA", as_of=as_of, providers=(gdelt,))

    assert len(report.sources) == 1
    src = report.sources[0]
    # Both original timestamps preserved unchanged (never swapped)
    assert src.published_at == pub_dt
    assert src.observed_at == obs_dt

    anomaly_gaps = [g for g in report.information_gaps if "Provenance anomaly" in g]
    assert len(anomaly_gaps) == 1
    assert obs_dt.isoformat() in anomaly_gaps[0]
    assert pub_dt.isoformat() in anomaly_gaps[0]

    # JSON round-trip and Markdown both preserve anomaly disclosure and timestamps
    rep_json = ResearchReport.model_validate(json.loads(report.model_dump_json()))
    assert rep_json.sources[0].published_at == pub_dt
    assert rep_json.sources[0].observed_at == obs_dt

    md = render_markdown(report)
    assert "Provenance anomaly" in md
    assert f"Published: `{pub_dt.isoformat()}` | Observed: `{obs_dt.isoformat()}`" in md
