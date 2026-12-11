"""Adversarial regression tests for Phase 3.1A provider timeout and isolation."""

import threading
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from market_intelligence_skill import (
    CredibilityTier,
    EntityResolver,
    EvidenceCollector,
    ResearchPlan,
    ResearchPlanner,
    ResearchRequest,
    research,
)
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
    FederalReserveRSSProvider,
    GDELTDocProvider,
    RateLimiter,
    SECEdgarSubmissionsProvider,
    YahooFinanceRSSProvider,
)


class _SleepyProvider(EvidenceProvider):
    def __init__(
        self,
        name: str,
        delay_seconds: float,
        items: list[EvidenceItem] | None = None,
        *,
        fail: bool = False,
        done_event: threading.Event | None = None,
    ) -> None:
        super().__init__(rate_limiter=RateLimiter(0.0))
        self._name = name
        self._delay = delay_seconds
        self._items = items or []
        self._fail = fail
        self._done_event = done_event

    @property
    def provider_name(self) -> str:
        return self._name

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        _ = query, retrieved_at
        if self._delay > 0:
            time.sleep(self._delay)
        if self._done_event is not None:
            self._done_event.set()
        if self._fail:
            raise EvidenceProviderError(f"{self._name} failed")
        return list(self._items)


def _nvda_plan(as_of: datetime) -> tuple[ResearchRequest, ResearchPlan]:
    req = ResearchRequest(subject="NVIDIA", as_of=as_of)
    entity = EntityResolver().resolve(req.subject)
    return req, ResearchPlanner().plan(req, entity)


def test_1_hung_provider_bounded_by_timeout() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    _, plan = _nvda_plan(as_of)

    t0 = time.monotonic()
    result = EvidenceCollector(
        (_SleepyProvider("gdelt_doc_2", 2.0),),
        timeout_seconds=0.5,
    ).collect(plan)
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    gdelt_status = next(s for s in result.provider_statuses if s.provider_name == "gdelt_doc_2")
    assert gdelt_status.succeeded is False
    assert "timed out" in (gdelt_status.error_message or "").lower()


def test_2_fast_and_slow_providers_together() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    _, plan = _nvda_plan(as_of)

    fast_item = EvidenceItem(
        canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/1/10q.htm",
        title="NVIDIA CORP SEC Form 10-Q",
        summary="Quarterly filing.",
        publisher="SEC EDGAR",
        category="company_filing",
        published_at=as_of - timedelta(days=2),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
    )
    t0 = time.monotonic()
    result = EvidenceCollector(
        (
            _SleepyProvider("sec_edgar_submissions", 0.02, [fast_item]),
            _SleepyProvider("gdelt_doc_2", 2.0),
        ),
        timeout_seconds=0.5,
    ).collect(plan)
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert len(result.items) == 1
    assert result.items[0].source_provider == "sec_edgar_submissions"
    status_map = {s.provider_name: s for s in result.provider_statuses}
    assert status_map["sec_edgar_submissions"].succeeded is True
    assert status_map["gdelt_doc_2"].succeeded is False


def test_3_shared_deadline_across_multiple_slow_providers() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    _, plan = _nvda_plan(as_of)

    t0 = time.monotonic()
    result = EvidenceCollector(
        (
            _SleepyProvider("sec_edgar_submissions", 2.0),
            _SleepyProvider("yahoo_finance_rss", 2.0),
            _SleepyProvider("gdelt_doc_2", 2.0),
            _SleepyProvider("federal_reserve_rss", 2.0),
        ),
        timeout_seconds=0.5,
    ).collect(plan)
    elapsed = time.monotonic() - t0

    # Shared 0.5s deadline must NOT multiply to 4 * 0.5s = 2.0s
    assert elapsed < 1.0
    assert all(not s.succeeded for s in result.provider_statuses)


def test_4_provider_exception_isolation() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    _, plan = _nvda_plan(as_of)

    good_item = EvidenceItem(
        canonical_url="https://finance.yahoo.com/news/nvda-1",
        title="NVIDIA quarterly update",
        summary="Update.",
        publisher="Reuters",
        category="financial_news",
        published_at=as_of - timedelta(days=1),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    result = EvidenceCollector(
        (
            _SleepyProvider("sec_edgar_submissions", 0.0, fail=True),
            _SleepyProvider("yahoo_finance_rss", 0.0, [good_item]),
        ),
        timeout_seconds=1.0,
    ).collect(plan)

    assert len(result.items) == 1
    status_map = {s.provider_name: s for s in result.provider_statuses}
    assert status_map["sec_edgar_submissions"].succeeded is False
    assert status_map["yahoo_finance_rss"].succeeded is True


def test_5_late_completion_cannot_mutate_returned_report() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    late_done = threading.Event()
    late_item = EvidenceItem(
        canonical_url="https://example.com/late-nvda",
        title="NVIDIA late item",
        summary="Should never appear in returned report.",
        publisher="LateWire",
        category="policy_and_macro",
        published_at=as_of - timedelta(hours=1),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    report = research(
        subject="NVIDIA",
        as_of=as_of,
        providers=(_SleepyProvider("gdelt_doc_2", 0.7, [late_item], done_event=late_done),),
        timeout_seconds=0.5,
    )
    assert len(report.sources) == 0
    assert any(
        not s.succeeded and s.provider_name == "gdelt_doc_2" for s in report.provider_statuses
    )

    # Wait for background thread to finish; already-returned report must stay immutable/empty
    assert late_done.wait(timeout=2.0)
    assert len(report.sources) == 0


def test_6_accurate_duration_measurement() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    _, plan = _nvda_plan(as_of)

    result = EvidenceCollector(
        (
            _SleepyProvider("sec_edgar_submissions", 0.06),
            _SleepyProvider("gdelt_doc_2", 1.5),
        ),
        timeout_seconds=0.5,
    ).collect(plan)

    status_map = {s.provider_name: s for s in result.provider_statuses}
    assert 40.0 <= status_map["sec_edgar_submissions"].duration_ms < 450.0
    assert 450.0 <= status_map["gdelt_doc_2"].duration_ms < 1000.0


def test_7_http_timeout_propagates_to_adapters() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    _, plan = _nvda_plan(as_of)

    recorded_timeouts: list[float] = []

    def _mock_http(url: str, **kwargs: object) -> str:
        timeout = kwargs.get("timeout")
        assert isinstance(timeout, (int, float))
        recorded_timeouts.append(float(timeout))
        if "yahoo.com" in url:
            return "<rss version='2.0'><channel></channel></rss>"
        if "federalreserve.gov" in url:
            return "<rss version='2.0'><channel></channel></rss>"
        if "sec.gov" in url:
            return '{"name": "NVIDIA CORP", "filings": {"recent": {}}}'
        return '{"articles": []}'

    providers = (
        YahooFinanceRSSProvider(rate_limiter=RateLimiter(0.0)),
        SECEdgarSubmissionsProvider(
            user_agent="TestAgent/0.1 (test@example.com)", rate_limiter=RateLimiter(0.0)
        ),
        GDELTDocProvider(rate_limiter=RateLimiter(0.0)),
        FederalReserveRSSProvider(rate_limiter=RateLimiter(0.0)),
    )
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_http
    ):
        EvidenceCollector(providers, timeout_seconds=1.25).collect(plan)  # type: ignore[arg-type]

    assert len(recorded_timeouts) >= 4
    assert all(0.0 < t <= 1.25 for t in recorded_timeouts)
