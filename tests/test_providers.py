"""Mocked unit tests for EvidenceProvider architecture and all 4 source adapters."""

import json
import time
from datetime import UTC, datetime, timedelta
from typing import Self
from unittest.mock import patch

import pytest

from market_intelligence_skill import MarketIntelligenceAnalyzer
from market_intelligence_skill.providers import (
    EvidenceProviderError,
    EvidenceQuery,
    FederalReserveRSSProvider,
    GDELTDocProvider,
    InMemoryTTLCache,
    RateLimiter,
    SECEdgarSubmissionsProvider,
    YahooFinanceRSSProvider,
)

_SAMPLE_YAHOO_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>NVDA beats quarterly guidance</title>
    <link>https://finance.yahoo.com/news/nvda-1</link>
    <pubDate>Tue, 09 Dec 2026 10:00:00 +0000</pubDate>
    <description>Strong data center demand.</description>
  </item>
  <item>
    <title>NVDA beats quarterly guidance (duplicate URL)</title>
    <link>https://finance.yahoo.com/news/nvda-1</link>
    <pubDate>Tue, 09 Dec 2026 10:00:00 +0000</pubDate>
    <description>Duplicate link should be deduplicated.</description>
  </item>
  <item>
    <title>Missing date article must be skipped</title>
    <link>https://finance.yahoo.com/news/nvda-missing</link>
  </item>
  <item>
    <title>Future article after as_of</title>
    <link>https://finance.yahoo.com/news/nvda-future</link>
    <pubDate>Wed, 10 Dec 2026 12:00:00 +0000</pubDate>
  </item>
</channel></rss>"""

_SAMPLE_FED_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Federal Reserve issues FOMC statement</title>
    <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm</link>
    <pubDate>Tue, 09 Dec 2026 09:00:00 +0000</pubDate>
    <description>Policy rate unchanged.</description>
  </item>
</channel></rss>"""


def test_yahoo_rss_dedup_missing_date_and_anti_lookahead() -> None:
    as_of = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    provider = YahooFinanceRSSProvider(rate_limiter=RateLimiter(0.0))
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=_SAMPLE_YAHOO_RSS,
    ) as mock_get:
        items = provider.fetch(EvidenceQuery(subject="NVDA", as_of=as_of))
        assert len(items) == 1
        assert items[0].canonical_url == "https://finance.yahoo.com/news/nvda-1"
        assert items[0].published_at <= as_of
        assert items[0].retrieved_at.tzinfo == UTC

        # Second call hits TTL cache (no extra HTTP call)
        cached = provider.fetch(EvidenceQuery(subject="NVDA", as_of=as_of))
        assert len(cached) == 1
        assert mock_get.call_count == 1

        # Integrates cleanly with MarketIntelligenceAnalyzer
        report = MarketIntelligenceAnalyzer().analyze(
            "NVDA", [i.to_factual_claim() for i in items], as_of=as_of
        )
        assert len(report.facts) == 1


def test_sec_edgar_gdelt_and_fed_adapters() -> None:
    sec_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-Q", "8-K"],
                "filingDate": ["2026-11-20", ""],
                "accessionNumber": ["0001045810-26-000100", "0001045810-26-000101"],
                "primaryDocument": ["nvda-10q.htm", "nvda-8k.htm"],
            }
        },
    }
    sec = SECEdgarSubmissionsProvider(
        user_agent="MarketIntelSkill/0.1 (contact@example.com)",
        rate_limiter=RateLimiter(0.0),
    )
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(sec_payload),
    ):
        sec_items = sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": "1045810"}))
        assert len(sec_items) == 1  # empty filingDate skipped
        assert sec_items[0].category == "company_filing"

    gdelt_payload = {
        "articles": [
            {
                "title": "Semiconductor export rule update",
                "url": "https://example.com/policy-1",
                "seendate": "20261209T080000Z",
                "domain": "reuters.com",
            }
        ]
    }
    gdelt = GDELTDocProvider(rate_limiter=RateLimiter(0.0))
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(gdelt_payload),
    ):
        g_items = gdelt.fetch(EvidenceQuery(subject="NVDA"))
        assert len(g_items) == 1
        assert g_items[0].category == "policy_and_macro"

    fed = FederalReserveRSSProvider(rate_limiter=RateLimiter(0.0))
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=_SAMPLE_FED_RSS,
    ):
        f_items = fed.fetch(EvidenceQuery(subject="USD"))
        assert len(f_items) == 1
        assert f_items[0].publisher == "Federal Reserve"


def test_rate_limiter_cache_and_error_handling() -> None:
    limiter = RateLimiter(min_interval_seconds=0.05)
    t0 = time.monotonic()
    limiter.acquire()
    limiter.acquire()
    assert time.monotonic() - t0 >= 0.04

    cache = InMemoryTTLCache(ttl_seconds=0.01)
    q = EvidenceQuery(subject="AAPL")
    p = YahooFinanceRSSProvider(rate_limiter=RateLimiter(0.0), cache=cache)
    with (
        patch(
            "market_intelligence_skill.providers.adapters._http_get_text",
            side_effect=EvidenceProviderError("network down"),
        ),
        pytest.raises(EvidenceProviderError, match="network down"),
    ):
        p.fetch(q)

    with pytest.raises(ValueError, match="User-Agent"):
        SECEdgarSubmissionsProvider(user_agent="invalid-no-email")

    with pytest.raises(EvidenceProviderError, match="Invalid Yahoo RSS XML"):
        YahooFinanceRSSProvider.parse_rss("<not-valid-xml", "AAPL", datetime.now(UTC))

    # Ensure cache expiry works
    cache.set("k", [])
    time.sleep(0.02)
    assert cache.get("k") is None
    _ = timedelta(seconds=1)


def test_credibility_tiers_url_dedup_and_http_guards() -> None:
    from market_intelligence_skill.models import CredibilityTier
    from market_intelligence_skill.providers.adapters import _http_get_text
    from market_intelligence_skill.providers.base import EvidenceItem

    now = datetime.now(UTC)
    rss_with_source = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Apple supply update</title>
        <link>https://Example.COM/news/apple/?utm_source=yahoo&amp;id=1#top</link>
        <pubDate>Tue, 09 Dec 2026 08:00:00 GMT</pubDate>
        <source>Reuters</source>
      </item>
    </channel></rss>"""
    y_items = YahooFinanceRSSProvider.parse_rss(rss_with_source, "AAPL", now)
    assert len(y_items) == 1
    assert y_items[0].credibility_tier == CredibilityTier.AGGREGATOR_OR_DISCOVERY
    assert y_items[0].publisher == "Reuters"

    g_items = GDELTDocProvider.parse_gdelt_json(
        {
            "articles": [
                {
                    "title": "Policy note",
                    "url": "https://example.com/policy-1/",
                    "seendate": "20261209T080000Z",
                    "domain": "ft.com",
                }
            ]
        },
        "NVDA",
        now,
    )
    assert len(g_items) == 1
    assert g_items[0].credibility_tier == CredibilityTier.AGGREGATOR_OR_DISCOVERY
    assert g_items[0].publisher == "ft.com"

    # Canonical URL dedup strips utm_*, trailing slash, and #fragment
    item_a = EvidenceItem(
        canonical_url="https://Example.COM/news/apple/?utm_source=yahoo&id=1#top",
        title="Apple supply update",
        summary="",
        publisher="Reuters",
        category="financial_news",
        published_at=now,
        retrieved_at=now,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    item_b = EvidenceItem(
        canonical_url="https://example.com/news/apple?id=1",
        title="Apple supply update",
        summary="",
        publisher="Reuters",
        category="financial_news",
        published_at=now,
        retrieved_at=now,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    assert item_a.dedup_key == item_b.dedup_key

    class _FakeResp:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self._body = body

        def read(self, n: int = -1) -> bytes:
            return self._body if n < 0 else self._body[:n]

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    with (
        patch("urllib.request.urlopen", return_value=_FakeResp(503, b"unavailable")),
        pytest.raises(EvidenceProviderError, match="Unexpected HTTP status 503"),
    ):
        _http_get_text("https://example.com/feed", headers={"User-Agent": "test"})

    with (
        patch("urllib.request.urlopen", return_value=_FakeResp(200, b"x" * 100)),
        pytest.raises(EvidenceProviderError, match="Response exceeded 50 bytes limit"),
    ):
        _http_get_text(
            "https://example.com/feed",
            headers={"User-Agent": "test"},
            max_response_bytes=50,
        )
