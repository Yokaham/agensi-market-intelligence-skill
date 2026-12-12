"""Deterministic adversarial regression tests for Phase 3.1C.4 audit remediations."""

from __future__ import annotations

import json
import urllib.request
from datetime import UTC, datetime
from typing import Self
from unittest.mock import patch

import pytest

from market_intelligence_skill.collector import EvidenceCollector
from market_intelligence_skill.models import (
    ContentScope,
    CredibilityTier,
    FindingClassification,
    ImpactDirection,
    IndependenceStatus,
    ResearchRequest,
    SentimentStance,
)
from market_intelligence_skill.orchestrator import ResearchEngine
from market_intelligence_skill.providers.adapters import (
    SECEdgarSubmissionsProvider,
    _decode_bytes,
    _http_get_text,
    _SafeHostRedirectHandler,
)
from market_intelligence_skill.providers.base import (
    EvidenceItem,
    EvidenceProviderError,
    EvidenceQuery,
    OperationGuard,
    RateLimiter,
)
from market_intelligence_skill.report_builder import render_markdown
from market_intelligence_skill.sec_extractor import extract_sec_excerpts


class _HeaderResp:
    def __init__(self, body: bytes, content_type: str, final_url: str = "") -> None:
        self._body = body
        self._offset = 0
        self.status = 200
        self.headers = {"Content-Type": content_type} if content_type else {}
        self._final_url = final_url

    def geturl(self) -> str:
        return self._final_url

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            chunk = self._body[self._offset :]
            self._offset = len(self._body)
            return chunk
        chunk = self._body[self._offset : self._offset + n]
        self._offset += len(chunk)
        return chunk

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_sec_aud_001_distinct_filings_not_merged_and_contradictions_preserved() -> None:
    sub_json = json.dumps(
        {
            "name": "NVIDIA CORP",
            "filings": {
                "recent": {
                    "form": ["8-K", "10-Q"],
                    "filingDate": ["2026-11-15", "2026-11-01"],
                    "reportDate": ["2026-11-15", "2026-10-25"],
                    "accessionNumber": ["0001045810-26-000201", "0001045810-26-000200"],
                    "primaryDocument": ["nvda-8k.htm", "nvda-10q.htm"],
                    "acceptanceDateTime": ["2026-11-15T16:00:00Z", "2026-11-01T21:05:00Z"],
                    "items": ["2.02", []],
                }
            },
        }
    )

    def fake_get(url: str, **kwargs: object) -> str:
        if url.endswith(".json"):
            return sub_json
        if "nvda-8k.htm" in url:
            return (
                "<html><body><h2>Item 2.02 Results of Operations</h2>"
                "<p>NVIDIA achieved record revenue growth, strong demand, and raised guidance.</p>"
                "</body></html>"
            )
        return (
            "<html><body><h2>Item 1A. Risk Factors</h2>"
            "<p>Export restriction, supply shortage, and antitrust investigation pose major risk of decline.</p>"
            "</body></html>"
        )

    prov = SECEdgarSubmissionsProvider(
        user_agent="AuditBot/1.0 (audit@example.org)",
        rate_limiter=RateLimiter(min_interval_seconds=0.0),
        fetch_documents=True,
        max_documents=10,
    )
    with patch("market_intelligence_skill.providers.adapters._http_get_text", side_effect=fake_get):
        report = ResearchEngine(providers=[prov]).run(
            ResearchRequest(
                subject="NVIDIA",
                question="What are recent developments and risks?",
                as_of=datetime(2026, 12, 1, tzinfo=UTC),
            )
        )

    assert len(report.findings) == 2
    assert report.impact_assessment is not None
    assert report.impact_assessment.direction == ImpactDirection.MIXED
    assert report.assessment.stance == SentimentStance.MIXED
    assert len(report.impact_assessment.counterevidence) >= 1


def test_sec_aud_001_same_accession_not_counted_twice_and_non_sec_dedup_works() -> None:
    from market_intelligence_skill.collector import CollectedEvidence
    from market_intelligence_skill.entity_resolution import EntityResolver
    from market_intelligence_skill.evaluator import EvidenceEvaluator
    from market_intelligence_skill.planner import ResearchPlanner

    as_of = datetime(2026, 12, 1, tzinfo=UTC)
    entity = EntityResolver().resolve("NVIDIA")
    plan = ResearchPlanner().plan(ResearchRequest(subject="NVIDIA", as_of=as_of), entity)
    ev1 = EvidenceItem(
        canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000201/a.htm",
        title="NVIDIA CORP SEC Form 8-K (2026-11-15)",
        summary="Record revenue growth.",
        publisher="SEC EDGAR",
        category="company_filing",
        published_at=datetime(2026, 11, 15, tzinfo=UTC),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
        accession_number="0001045810-26-000201",
    )
    ev1_dup = EvidenceItem(
        canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000201/a.htm?utm_source=x",
        title="NVIDIA CORP SEC Form 8-K (2026-11-15)",
        summary="Record revenue growth.",
        publisher="SEC EDGAR",
        category="company_filing",
        published_at=datetime(2026, 11, 15, tzinfo=UTC),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
        accession_number="0001045810-26-000201",
    )
    news1 = EvidenceItem(
        canonical_url="https://wire.example.com/nvda-story",
        title="NVIDIA announces new data center chip architecture",
        summary="New chip.",
        publisher="Major Wire",
        category="financial_news",
        published_at=datetime(2026, 11, 14, tzinfo=UTC),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.MAJOR_FINANCIAL_WIRE,
    )
    news2 = EvidenceItem(
        canonical_url="https://syndicated.example.com/nvda-story-copy",
        title="NVIDIA announces new data center chip architecture - Aggregator",
        summary="New chip.",
        publisher="Aggregator",
        category="financial_news",
        published_at=datetime(2026, 11, 14, tzinfo=UTC),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )
    evaluated = EvidenceEvaluator().evaluate(
        [
            CollectedEvidence(item=ev1, source_provider="sec_edgar_submissions"),
            CollectedEvidence(item=ev1_dup, source_provider="sec_edgar_submissions"),
            CollectedEvidence(item=news1, source_provider="yahoo_finance_rss"),
            CollectedEvidence(item=news2, source_provider="gdelt_doc_2"),
        ],
        plan,
    )
    sec_eval = [e for e in evaluated if e.category == "company_filing"]
    assert sum(1 for e in sec_eval if e.independence_status == IndependenceStatus.ORIGINAL) == 1
    assert any(
        e.publisher == "Aggregator" and e.independence_status == IndependenceStatus.SYNDICATED
        for e in evaluated
    )


def test_sec_aud_002_table_cell_boundaries_and_financial_figures() -> None:
    html = (
        "<html><body><h2>Item 7. MD&amp;A</h2>"
        "<table>"
        "<tr><th>Metric</th><th>FY2026</th><th>YoY</th></tr>"
        "<tr><td><b>Revenue</b></td><td>$10.4B</td><td>+18%</td></tr>"
        "<tr><td><i>Operating Loss</i></td><td>($120M)</td><td>-5%</td></tr>"
        "</table></body></html>"
    )
    res = extract_sec_excerpts(html, form="10-K", question="revenue")
    assert "Revenue $10.4B +18%" in res.excerpt_text
    assert "Operating Loss ($120M) -5%" in res.excerpt_text
    assert "Revenue$10.4B" not in res.excerpt_text


def test_sec_aud_003_redirect_safety_and_content_type_enforcement() -> None:
    handler = _SafeHostRedirectHandler(frozenset({"www.sec.gov"}))
    req = urllib.request.Request(
        "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/doc.htm",
        headers={"User-Agent": "AuditBot/1.0 (audit@example.org)"},
    )
    # Redirect to external host or arbitrary subdomain must be blocked before creating redirect request
    with pytest.raises(EvidenceProviderError, match="Blocked URL"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/steal")
    with pytest.raises(EvidenceProviderError, match="Blocked URL"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.sec.gov/steal")

    # Missing Content-Type must fail when expected_content_types is set
    missing_ct = _HeaderResp(
        b"<html><body>Hello</body></html>",
        "",
        final_url="https://www.sec.gov/Archives/edgar/data/1/000000000126000001/doc.htm",
    )
    with (
        patch("urllib.request.urlopen", return_value=missing_ct),
        pytest.raises(EvidenceProviderError, match="Missing Content-Type"),
    ):
        _http_get_text(
            "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/doc.htm",
            headers={"User-Agent": "AuditBot/1.0 (audit@example.org)"},
            expected_content_types=("text/html",),
            allowed_hosts=frozenset({"www.sec.gov"}),
        )

    # Disallowed final URL after redirect must also be rejected
    bad_final = _HeaderResp(
        b"<html><body>Hi</body></html>",
        "text/html",
        final_url="https://evil.example.com/phish.htm",
    )
    with (
        patch("urllib.request.urlopen", return_value=bad_final),
        pytest.raises(EvidenceProviderError, match="Blocked URL"),
    ):
        _http_get_text(
            "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/doc.htm",
            headers={"User-Agent": "AuditBot/1.0 (audit@example.org)"},
            expected_content_types=("text/html",),
            allowed_hosts=frozenset({"www.sec.gov"}),
        )


def test_sec_aud_004_as_of_cache_isolation_and_abandonment_mid_loop() -> None:
    sub_json = json.dumps(
        {
            "name": "NVIDIA CORP",
            "filings": {
                "recent": {
                    "form": ["10-K", "10-Q"],
                    "filingDate": ["2026-11-20", "2026-11-01"],
                    "reportDate": ["2026-10-31", "2026-09-30"],
                    "accessionNumber": ["0001045810-26-000301", "0001045810-26-000300"],
                    "primaryDocument": ["nvda-10k.htm", "nvda-10q.htm"],
                    "acceptanceDateTime": ["2026-11-20T16:00:00Z", "2026-11-01T16:00:00Z"],
                    "items": [[], []],
                }
            },
        }
    )
    doc_calls: list[str] = []

    def fake_get(url: str, **kwargs: object) -> str:
        if url.endswith(".json"):
            return sub_json
        doc_calls.append(url)
        return "<html><body><h2>Item 7. MD&amp;A</h2><p>Revenue reached $10 billion in the period.</p></body></html>"

    prov = SECEdgarSubmissionsProvider(
        user_agent="AuditBot/1.0 (audit@example.org)",
        rate_limiter=RateLimiter(min_interval_seconds=0.0),
        fetch_documents=True,
        max_documents=10,
    )
    with patch("market_intelligence_skill.providers.adapters._http_get_text", side_effect=fake_get):
        # First query at earlier as_of only downloads the 10-Q (10-K is after as_of)
        early = prov.fetch(
            EvidenceQuery(
                subject="NVDA",
                category="company_filing",
                as_of=datetime(2026, 11, 10, tzinfo=UTC),
                extra={"cik": "0001045810", "question": "revenue"},
            )
        )
        assert len(early) == 1
        assert early[0].content_scope == ContentScope.EXCERPT
        assert len(doc_calls) == 1

        # Second query at later as_of on SAME provider instance must NOT hit stale cache
        later = prov.fetch(
            EvidenceQuery(
                subject="NVDA",
                category="company_filing",
                as_of=datetime(2026, 12, 1, tzinfo=UTC),
                extra={"cik": "0001045810", "question": "revenue"},
            )
        )
        assert len(later) == 2
        assert all(i.content_scope == ContentScope.EXCERPT for i in later)

    # Test abandonment between two downloads stops the loop immediately
    guard = OperationGuard()
    abandoned_calls: list[str] = []

    def fake_get_abandon(url: str, **kwargs: object) -> str:
        if url.endswith(".json"):
            return sub_json
        abandoned_calls.append(url)
        guard.abandon()
        return "<html><body><h2>Item 7. MD&amp;A</h2><p>Revenue reached $10 billion in the period.</p></body></html>"

    prov2 = SECEdgarSubmissionsProvider(
        user_agent="AuditBot/1.0 (audit@example.org)",
        rate_limiter=RateLimiter(min_interval_seconds=0.0),
        fetch_documents=True,
        max_documents=10,
    )
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        side_effect=fake_get_abandon,
    ):
        collector = EvidenceCollector([prov2], timeout_seconds=5.0)
        res = prov2.fetch(
            EvidenceQuery(
                subject="NVDA",
                category="company_filing",
                as_of=datetime(2026, 12, 1, tzinfo=UTC),
                extra={"cik": "0001045810", "question": "revenue"},
                operation_guard=guard,
            )
        )
    assert len(abandoned_calls) == 1
    assert any(
        i.retrieval_failure_reason
        == "Document retrieval skipped: operation abandoned after timeout."
        for i in res
    )
    assert collector._timeout_seconds == 5.0


def test_sec_aud_005_truncated_excerpt_propagated_and_disclosed() -> None:
    sub_json = json.dumps(
        {
            "name": "NVIDIA CORP",
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "filingDate": ["2026-11-01"],
                    "reportDate": ["2026-10-25"],
                    "accessionNumber": ["0001045810-26-000123"],
                    "primaryDocument": ["nvda-10k.htm"],
                    "acceptanceDateTime": ["2026-11-01T21:05:00Z"],
                    "items": [[]],
                }
            },
        }
    )
    long_html = (
        "<html><body><h2>Item 7. MD&amp;A</h2><p>"
        + ("Revenue grew strongly across data center deployments. " * 30)
        + "</p></body></html>"
    )
    prov = SECEdgarSubmissionsProvider(
        user_agent="AuditBot/1.0 (audit@example.org)",
        rate_limiter=RateLimiter(min_interval_seconds=0.0),
        fetch_documents=True,
        max_documents=10,
        max_excerpt_chars=300,
    )
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        side_effect=lambda u, **kw: sub_json if u.endswith(".json") else long_html,
    ):
        report = ResearchEngine(providers=[prov]).run(
            ResearchRequest(
                subject="NVIDIA",
                question="What was revenue?",
                as_of=datetime(2026, 12, 1, tzinfo=UTC),
            )
        )
    assert report.sources[0].excerpt_truncated is True
    assert any("Truncated excerpt" in g for g in report.information_gaps)
    md = render_markdown(report)
    assert "Scope: `EXCERPT` (truncated)" in md


def test_sec_aud_006_cp1252_decoding_fallback() -> None:
    raw = b"<html><body><p>Revenue \x93strong\x94 \x97 $10B.</p></body></html>"
    decoded = _decode_bytes(raw, None)
    assert "\u201cstrong\u201d \u2014 $10B." in decoded
    assert "\x93" not in decoded


def test_sec_aud_007_contextual_excerpt_vs_direct_answer() -> None:
    sub_json = json.dumps(
        {
            "name": "NVIDIA CORP",
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "filingDate": ["2026-11-01"],
                    "reportDate": ["2026-10-25"],
                    "accessionNumber": ["0001045810-26-000123"],
                    "primaryDocument": ["nvda-10k.htm"],
                    "acceptanceDateTime": ["2026-11-01T21:05:00Z"],
                    "items": [[]],
                }
            },
        }
    )
    business_only_html = (
        "<html><body><h2>Item 1. Business</h2>"
        "<p>NVIDIA designs graphics processing units for gaming and data center platforms.</p>"
        "</body></html>"
    )
    prov = SECEdgarSubmissionsProvider(
        user_agent="AuditBot/1.0 (audit@example.org)",
        rate_limiter=RateLimiter(min_interval_seconds=0.0),
        fetch_documents=True,
        max_documents=10,
    )
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        side_effect=lambda u, **kw: sub_json if u.endswith(".json") else business_only_html,
    ):
        report_rev = ResearchEngine(providers=[prov]).run(
            ResearchRequest(
                subject="NVIDIA",
                question="What was the company revenue?",
                as_of=datetime(2026, 12, 1, tzinfo=UTC),
            )
        )
        assert len(report_rev.sources) == 1
        assert report_rev.findings[0].classification == FindingClassification.INTERPRETATION
        assert report_rev.findings[0].description.startswith(
            "[CONTEXTUAL EXCERPT — does not directly address question]"
        )
        assert any(
            "does not directly address the specific research question" in g
            for g in report_rev.information_gaps
        )

        # General default question treats authentic contextual filing evidence as FACT
        report_gen = ResearchEngine(providers=[prov]).run(
            ResearchRequest(
                subject="NVIDIA",
                as_of=datetime(2026, 12, 1, tzinfo=UTC),
            )
        )
        assert report_gen.findings[0].classification == FindingClassification.FACT
