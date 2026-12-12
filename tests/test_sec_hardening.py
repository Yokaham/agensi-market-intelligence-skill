"""Deterministic offline tests for Phase 3.1C.2 SEC adapter hardening."""

import io
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from typing import Self
from unittest.mock import patch

import pytest

from market_intelligence_skill import (
    ConfigurationError,
    ContentScope,
    CredibilityTier,
    ResearchReport,
    default_providers,
    render_markdown,
    research,
)
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
    RateLimiter,
    SECEdgarSubmissionsProvider,
)
from market_intelligence_skill.providers.adapters import (
    SEC_SUBMISSIONS_MAX_BYTES,
    validate_sec_user_agent,
)


def _sec_provider() -> SECEdgarSubmissionsProvider:
    return SECEdgarSubmissionsProvider(
        user_agent="AnalystOrg/1.0 (analyst@orgdomain.com)",
        rate_limiter=RateLimiter(0.0),
    )


def test_1_2_cik_normalization_and_invalid_cik_rejection() -> None:
    sec = _sec_provider()
    payload = {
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
    captured_urls: list[str] = []

    def _mock_get(url: str, **kwargs: object) -> str:
        _ = kwargs
        captured_urls.append(url)
        return json.dumps(payload)

    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_get
    ):
        items = sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": "1045810"}))
    assert len(items) == 1
    assert captured_urls == ["https://data.sec.gov/submissions/CIK0001045810.json"]

    for bad_cik in ("NVDA", "-1045810", "0", "0000000000", "12345678901", "1045abc"):
        with pytest.raises(EvidenceProviderError, match="Invalid SEC CIK"):
            sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": bad_cik}))


def test_3_4_5_accession_and_primary_document_validation_prevents_traversal() -> None:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-Q", "8-K", "8-K", "8-K", "8-K", "8-K"],
                "filingDate": [
                    "2026-11-20",
                    "2026-11-19",
                    "2026-11-18",
                    "2026-11-17",
                    "2026-11-16",
                    "2026-11-15",
                ],
                "accessionNumber": [
                    "0001045810-26-000100",  # valid
                    "",  # missing
                    "bad-accession",  # malformed
                    "0001045810-26-000103",  # valid acc, traversal doc
                    "0001045810-26-000104",  # valid acc, slash doc
                    "0001045810-26-000105",  # valid acc, empty doc
                ],
                "primaryDocument": [
                    "nvda-10q.htm",
                    "nvda-8k.htm",
                    "nvda-8k.htm",
                    "../../etc/passwd",
                    "subdir/doc.htm",
                    "",
                ],
            }
        },
    }
    items = SECEdgarSubmissionsProvider.parse_submissions_json(payload, "1045810", "NVDA", now)
    assert len(items) == 1
    assert items[0].accession_number == "0001045810-26-000100"
    assert (
        items[0].canonical_url
        == "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000100/nvda-10q.htm"
    )


def test_6_7_8_9_metadata_extraction_and_timestamp_separation() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["8-K", "10-Q"],
                "filingDate": ["2026-12-01", "2026-11-20"],
                # Optional reportDate / acceptanceDateTime omitted on 10-Q
                "reportDate": ["", "2026-10-25"],
                "accessionNumber": ["0001045810-26-000200", "0001045810-26-000100"],
                "primaryDocument": ["nvda-8k.htm", "nvda-10q.htm"],
                "acceptanceDateTime": ["2026-12-01T21:15:00.000Z", ""],
                "items": [["2.02", "9.01"], []],
            }
        },
    }
    sec = _sec_provider()
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(payload),
    ):
        report = research(subject="NVIDIA", as_of=as_of, providers=(sec,))

    assert len(report.sources) == 2
    src_8k = next(s for s in report.sources if "8-K" in s.title)
    src_10q = next(s for s in report.sources if "10-Q" in s.title)

    assert src_8k.report_period is None
    assert src_8k.filing_items == ("2.02", "9.01")
    assert src_8k.accepted_at == datetime(2026, 12, 1, 21, 15, 0, tzinfo=UTC)
    assert src_8k.published_at == datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    assert src_8k.observed_at is None
    assert src_8k.content_scope == ContentScope.METADATA_ONLY

    assert src_10q.report_period == "2026-10-25"
    assert src_10q.filing_items == ()
    assert src_10q.accepted_at is None

    # JSON & Markdown preserve new metadata
    rep_json = ResearchReport.model_validate(json.loads(report.model_dump_json()))
    assert rep_json.sources[0].accepted_at == src_8k.accepted_at
    assert rep_json.sources[0].filing_items == ("2.02", "9.01")
    md = render_markdown(report)
    assert "8-K Items: `2.02, 9.01`" in md
    assert "Accepted: `2026-12-01T21:15:00+00:00`" in md
    assert "Report Period: `2026-10-25`" in md


def test_10_11_malformed_json_and_unexpected_structure() -> None:
    sec = _sec_provider()
    with (
        patch(
            "market_intelligence_skill.providers.adapters._http_get_text", return_value="{not json"
        ),
        pytest.raises(EvidenceProviderError, match="Invalid SEC submissions JSON"),
    ):
        sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": "1045810"}))

    with (
        patch("market_intelligence_skill.providers.adapters._http_get_text", return_value="[1, 2]"),
        pytest.raises(EvidenceProviderError, match="expected JSON object"),
    ):
        sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": "1045810"}))

    with (
        patch(
            "market_intelligence_skill.providers.adapters._http_get_text",
            return_value='{"filings": {"recent": {"form": "not-a-list"}}}',
        ),
        pytest.raises(EvidenceProviderError, match="Unexpected SEC submissions structure"),
    ):
        sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": "1045810"}))


def test_12_13_14_http_status_codes_content_type_and_bounded_chunked_reading() -> None:
    from market_intelligence_skill.providers.adapters import _http_get_text

    assert SEC_SUBMISSIONS_MAX_BYTES == 15_000_000

    for code, expected in (
        (403, "HTTP 403 Forbidden"),
        (404, "HTTP 404 Not Found"),
        (429, "HTTP 429 Rate Limited"),
        (503, "HTTP 503 Server Error"),
    ):
        err = urllib.error.HTTPError(
            "https://data.sec.gov/submissions/CIK0001045810.json",
            code,
            "err",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )
        with (
            patch("urllib.request.urlopen", side_effect=err),
            pytest.raises(EvidenceProviderError, match=expected),
        ):
            _http_get_text(
                "https://data.sec.gov/submissions/CIK0001045810.json",
                headers={"User-Agent": "AnalystOrg/1.0 (analyst@orgdomain.com)"},
            )

    class _ChunkedResp:
        def __init__(self, chunks: list[bytes], content_type: str = "application/json") -> None:
            self.status = 200
            self.headers = {"Content-Type": content_type}
            self._chunks = list(chunks)
            self.read_calls = 0

        def read(self, n: int = -1) -> bytes:
            self.read_calls += 1
            _ = n
            return self._chunks.pop(0) if self._chunks else b""

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    # Rejects wrong Content-Type
    with (
        patch("urllib.request.urlopen", return_value=_ChunkedResp([b"<html/>"], "text/html")),
        pytest.raises(EvidenceProviderError, match="Unexpected Content-Type"),
    ):
        _http_get_text(
            "https://data.sec.gov/submissions/CIK0001045810.json",
            headers={"User-Agent": "A/1 (a@b.com)"},
            expected_content_types=("application/json",),
        )

    # Bounded reading stops as soon as max_response_bytes is exceeded
    oversized = _ChunkedResp([b"a" * 65_536, b"b" * 65_536, b"c" * 65_536])
    with (
        patch("urllib.request.urlopen", return_value=oversized),
        pytest.raises(EvidenceProviderError, match="exceeded 70000 bytes"),
    ):
        _http_get_text(
            "https://data.sec.gov/submissions/CIK0001045810.json",
            headers={"User-Agent": "A/1 (a@b.com)"},
            max_response_bytes=70_000,
        )
    assert oversized.read_calls == 2


def test_15_sec_user_agent_validation_rejects_placeholder_and_missing() -> None:
    with pytest.raises(ValueError, match="Placeholder SEC User-Agent"):
        validate_sec_user_agent("AgensiMarketIntelligenceSkill/0.2 (research@example.com)")

    with pytest.raises(ValueError, match="contact email"):
        validate_sec_user_agent("NoEmailProvided")

    with pytest.raises(ConfigurationError, match="Placeholder SEC User-Agent"):
        research(
            subject="NVIDIA",
            sec_user_agent="AgensiMarketIntelligenceSkill/0.2 (research@example.com)",
        )

    # Omitting sec_user_agent does not fabricate a placeholder SEC provider
    providers = default_providers()
    assert all(p.provider_name != "sec_edgar_submissions" for p in providers)


def test_16_sec_failure_isolated_from_other_providers() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)

    class _YahooStub(EvidenceProvider):
        @property
        def provider_name(self) -> str:
            return "yahoo_finance_rss"

        def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
            _ = query
            return [
                EvidenceItem(
                    canonical_url="https://finance.yahoo.com/news/nvda-1",
                    title="NVIDIA data center demand update",
                    summary="Demand remains strong.",
                    publisher="Reuters",
                    category="financial_news",
                    published_at=as_of - timedelta(days=1),
                    retrieved_at=retrieved_at,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                )
            ]

    sec = _sec_provider()
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        side_effect=EvidenceProviderError("HTTP 503 Server Error"),
    ):
        report = research(subject="NVIDIA", as_of=as_of, providers=(sec, _YahooStub()))

    assert len(report.sources) == 1
    assert report.sources[0].source_provider == "yahoo_finance_rss"
    assert any("sec_edgar_submissions" in g for g in report.information_gaps)
