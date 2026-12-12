"""Deterministic offline tests for Phase 3.1C.3 SEC filing retrieval and excerpt extraction."""

import json
import time
from datetime import UTC, datetime
from unittest.mock import patch

from market_intelligence_skill import (
    ContentScope,
    CredibilityTier,
    ResearchReport,
    render_markdown,
    research,
)
from market_intelligence_skill.providers import (
    EvidenceProviderError,
    EvidenceQuery,
    RateLimiter,
    SECEdgarSubmissionsProvider,
)
from market_intelligence_skill.providers.adapters import SEC_DOCUMENT_MAX_BYTES
from market_intelligence_skill.sec_extractor import extract_sec_excerpts

_SAMPLE_10K_HTML = """<!DOCTYPE html>
<html>
<head><title>NVIDIA 10-K</title><script>var secret = 'ignore';</script></head>
<body>
  <nav>Skip to content | Table of Contents</nav>
  <style>.hidden { display: none; }</style>
  <div style="display:none">Hidden inline XBRL metadata noise</div>
  <h2>Item 1. Business</h2>
  <p>NVIDIA designs accelerated computing platforms for data center and AI workloads.</p>
  <h2>Item 1A. Risk Factors</h2>
  <p>Export controls and supply concentration at third-party foundries could materially harm revenue.</p>
  <h2>Item 7. Management's Discussion and Analysis</h2>
  <p>Data center revenue increased significantly driven by Hopper and Blackwell platform demand.</p>
</body>
</html>"""

_SAMPLE_8K_HTML = """<html><body>
  <h2>Item 2.02 Results of Operations and Financial Condition</h2>
  <p>On December 1, 2026, NVIDIA announced quarterly data center revenue of $35.1 billion.</p>
  <h2>Item 9.01 Financial Statements and Exhibits</h2>
  <p>Exhibit 99.1 Press Release attached.</p>
</body></html>"""


def _sec_provider(
    *, max_documents: int = 10, min_interval: float = 0.0
) -> SECEdgarSubmissionsProvider:
    return SECEdgarSubmissionsProvider(
        user_agent="AnalystOrg/1.0 (analyst@orgdomain.com)",
        fetch_documents=True,
        max_documents=max_documents,
        rate_limiter=RateLimiter(min_interval),
    )


def test_retrieval_10k_10q_8k_and_scope_upgrade_to_excerpt() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    sub_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-K", "10-Q", "8-K", "4"],
                "filingDate": ["2026-11-25", "2026-11-20", "2026-12-01", "2026-12-05"],
                "reportDate": ["2026-10-25", "2026-10-25", "", ""],
                "accessionNumber": [
                    "0001045810-26-000300",
                    "0001045810-26-000100",
                    "0001045810-26-000200",
                    "0001045810-26-000400",
                ],
                "primaryDocument": ["nvda-10k.htm", "nvda-10q.htm", "nvda-8k.htm", "form4.xml"],
                "items": [[], [], ["2.02", "9.01"], []],
            }
        },
    }

    def _mock_http(url: str, **kwargs: object) -> str:
        _ = kwargs
        if "submissions/CIK" in url:
            return json.dumps(sub_payload)
        if "nvda-8k.htm" in url:
            return _SAMPLE_8K_HTML
        return _SAMPLE_10K_HTML

    sec = _sec_provider(max_documents=10)
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_http
    ):
        report = research(
            subject="NVIDIA",
            question="Assess NVIDIA's business risks and revenue.",
            as_of=as_of,
            providers=(sec,),
        )

    # 4 filings total (one evidence item per filing; never inflated by multiple sections)
    assert len(report.sources) == 4
    by_form = {s.title.split("SEC Form ")[1].split(" ")[0]: s for s in report.sources}

    for form in ("10-K", "10-Q", "8-K"):
        src = by_form[form]
        assert src.content_scope == ContentScope.EXCERPT
        assert src.document_retrieved_at is not None
        assert src.document_retrieved_at.tzinfo == UTC
        assert src.credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
        assert len(src.extracted_sections) >= 1

    # Form 4 is not in supported document forms -> stays METADATA_ONLY
    assert by_form["4"].content_scope == ContentScope.METADATA_ONLY
    assert by_form["4"].document_retrieved_at is None

    # JSON & Markdown preserve EXCERPT, sections, and provenance
    rep_json = ResearchReport.model_validate(json.loads(report.model_dump_json()))
    assert any(s.content_scope == ContentScope.EXCERPT for s in rep_json.sources)
    md = render_markdown(report)
    assert "Scope: `EXCERPT`" in md
    assert "Item 1A. Risk Factors" in md
    assert "Item 2.02 Results of Operations" in md
    assert "Document Retrieved:" in md


def test_retrieval_fallbacks_http_error_oversized_empty_and_deadline() -> None:
    assert SEC_DOCUMENT_MAX_BYTES == 512_000
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    sub_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-K", "10-Q", "8-K"],
                "filingDate": ["2026-11-25", "2026-11-20", "2026-12-01"],
                "accessionNumber": [
                    "0001045810-26-000300",
                    "0001045810-26-000100",
                    "0001045810-26-000200",
                ],
                "primaryDocument": ["nvda-10k.htm", "nvda-10q.htm", "nvda-8k.htm"],
            }
        },
    }

    def _mock_errors(url: str, **kwargs: object) -> str:
        _ = kwargs
        if "submissions/CIK" in url:
            return json.dumps(sub_payload)
        if "nvda-10k.htm" in url:
            raise EvidenceProviderError("HTTP 403 Forbidden")
        if "nvda-10q.htm" in url:
            raise EvidenceProviderError("Response exceeded 512000 bytes limit")
        return "<html><body><script>only script</script></body></html>"

    sec = _sec_provider()
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_errors
    ):
        report = research(subject="NVIDIA", as_of=as_of, providers=(sec,))

    assert len(report.sources) == 3
    assert all(s.content_scope == ContentScope.METADATA_ONLY for s in report.sources)
    assert all(s.retrieval_failure_reason for s in report.sources)
    assert any("HTTP 403 Forbidden" in g for g in report.information_gaps)
    assert any("512000 bytes" in g for g in report.information_gaps)
    assert any("No substantive text" in g for g in report.information_gaps)

    # Deadline exhaustion skips document downloads cleanly
    expired_sec = _sec_provider()
    call_urls: list[str] = []

    def _mock_deadline(url: str, **kwargs: object) -> str:
        _ = kwargs
        call_urls.append(url)
        return json.dumps(sub_payload)

    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_deadline
    ):
        items = expired_sec._enrich_with_documents(
            SECEdgarSubmissionsProvider.parse_submissions_json(
                sub_payload, "0001045810", "NVDA", as_of
            ),
            EvidenceQuery(
                subject="NVDA",
                extra={"cik": "1045810"},
                deadline_monotonic=time.monotonic() - 0.1,
            ),
        )
    assert len(items) == 3
    assert all(it.content_scope == ContentScope.METADATA_ONLY for it in items)
    assert all("deadline" in (it.retrieval_failure_reason or "").lower() for it in items)
    assert call_urls == []


def test_max_documents_limit_duplicate_download_prevention_and_rate_limiter() -> None:
    sub_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-K", "10-Q", "8-K", "8-K"],
                "filingDate": ["2026-11-25", "2026-11-20", "2026-12-01", "2026-12-01"],
                "accessionNumber": [
                    "0001045810-26-000300",
                    "0001045810-26-000100",
                    "0001045810-26-000200",
                    "0001045810-26-000200",  # duplicate accession/URL
                ],
                "primaryDocument": ["nvda-10k.htm", "nvda-10q.htm", "nvda-8k.htm", "nvda-8k.htm"],
            }
        },
    }
    downloaded: list[str] = []

    def _mock_http(url: str, **kwargs: object) -> str:
        _ = kwargs
        if "submissions/CIK" in url:
            return json.dumps(sub_payload)
        downloaded.append(url)
        return _SAMPLE_10K_HTML

    sec = _sec_provider(max_documents=2, min_interval=0.02)
    t0 = time.monotonic()
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text", side_effect=_mock_http
    ):
        items = sec.fetch(EvidenceQuery(subject="NVDA", extra={"cik": "1045810"}))
    elapsed = time.monotonic() - t0

    assert len(downloaded) == 2
    assert len(set(downloaded)) == 2
    assert sum(1 for it in items if it.content_scope == ContentScope.EXCERPT) == 2
    assert elapsed >= 0.03


def test_html_extraction_edge_cases_and_no_fabricated_headings() -> None:
    # 1. Malformed HTML
    malformed = "<html><body><h2>Item 1A. Risk Factors<p>Supply chain disruption risk could impact deliveries.<div>"
    res1 = extract_sec_excerpts(malformed, form="10-K", question="risk")
    assert "Supply chain disruption" in res1.excerpt_text
    assert res1.sections[0].heading == "Item 1A. Risk Factors"

    # 2. Empty HTML
    res2 = extract_sec_excerpts("   ", form="10-Q")
    assert res2.excerpt_text == ""
    assert res2.failure_reason is not None

    # 3. No headings present -> must NOT invent Risk Factors / Business headings
    no_heading = "<html><body><p>The company completed a routine credit facility amendment on Tuesday.</p></body></html>"
    res3 = extract_sec_excerpts(no_heading, form="8-K")
    assert len(res3.sections) == 1
    assert res3.sections[0].heading == ""

    # 4. Excerpt size limit strictly enforced and deterministic
    long_body = " ".join(["Revenue increased across all data center segments."] * 100)
    long_html = f"<html><body><h2>Item 7. Management's Discussion and Analysis</h2><p>{long_body}</p></body></html>"
    res4a = extract_sec_excerpts(long_html, form="10-K", max_excerpt_chars=300)
    res4b = extract_sec_excerpts(long_html, form="10-K", max_excerpt_chars=300)
    assert len(res4a.excerpt_text) <= 300
    assert res4a.truncated is True
    assert res4a == res4b
