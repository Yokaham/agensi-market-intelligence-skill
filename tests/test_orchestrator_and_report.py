"""End-to-end tests for ResearchEngine, ResearchReportBuilder, Markdown, CLI, and optional live smoke."""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from market_intelligence_skill import (
    CredibilityTier,
    FindingClassification,
    ImpactDirection,
    SentimentStance,
    render_markdown,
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


class _MockProvider(EvidenceProvider):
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
            raise EvidenceProviderError(f"{self._name} unavailable")
        return list(self._items)


def test_end_to_end_research_report_citations_and_disclosures() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    sec_url = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000100/nvda-10q.htm"
    yahoo_url = "https://finance.yahoo.com/news/nvda-1"

    providers = (
        _MockProvider(
            "sec_edgar_submissions",
            [
                EvidenceItem(
                    canonical_url=sec_url,
                    title="NVIDIA CORP SEC Form 10-Q (2026-11-20)",
                    summary="Official SEC filing 10-Q submitted on 2026-11-20 noting record revenue growth and TSMC supplier dependency.",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=as_of - timedelta(days=20),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                )
            ],
        ),
        _MockProvider(
            "yahoo_finance_rss",
            [
                EvidenceItem(
                    canonical_url=yahoo_url,
                    title="Analysts forecast NVIDIA export restriction risk amid rival AMD launch",
                    summary="Analyst commentary expects potential export control headwinds.",
                    publisher="Reuters",
                    category="financial_news",
                    published_at=as_of - timedelta(days=1),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                )
            ],
        ),
        _MockProvider("gdelt_doc_2", fail=True),
        _MockProvider("federal_reserve_rss", []),
    )

    report = research(
        subject="NVIDIA",
        question="Assess NVIDIA's competitive position and major business risks.",
        as_of=as_of.isoformat(),
        providers=providers,
    )

    assert report.subject == "NVIDIA Corporation"
    assert report.entity is not None
    assert report.entity.cik == "0001045810"

    # Citations must match collected URLs exactly (no fabricated URLs)
    collected_urls = {sec_url, yahoo_url}
    for src in report.sources:
        assert src.canonical_url in collected_urls
    for finding in report.findings:
        for cite in finding.citations:
            assert cite.url in collected_urls

    # Facts vs Interpretations distinguishable
    classifications = {f.classification for f in report.findings}
    assert FindingClassification.FACT in classifications
    assert FindingClassification.INTERPRETATION in classifications

    # Provider failure disclosed in both provider_statuses and information_gaps
    assert any(
        not s.succeeded and s.provider_name == "gdelt_doc_2" for s in report.provider_statuses
    )
    assert any("gdelt_doc_2" in gap for gap in report.information_gaps)

    # Markdown contains all required sections A-K
    md = render_markdown(report)
    for heading in (
        "## A. Research Overview",
        "## B. Executive Summary",
        "## C. Key Findings",
        "## D. Company / Industry Context",
        "## E. Competitor and Relationship Analysis",
        "## F. Recent Developments",
        "## G. Opportunities",
        "## H. Risks and Threats",
        "## I. Sentiment and Impact",
        "## J. Information Gaps",
        "## K. Sources",
    ):
        assert heading in md


def test_ambiguous_subject_blocks_misleading_conclusions() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    report = research(
        subject="Delta",
        question="Assess Delta's risks.",
        as_of=as_of,
        providers=(_MockProvider("gdelt_doc_2", []), _MockProvider("federal_reserve_rss", [])),
    )
    assert report.entity is not None
    assert report.entity.is_ambiguous is True
    assert "ambiguous" in report.executive_summary.lower()
    assert report.assessment.stance == SentimentStance.UNCERTAIN
    assert report.impact_assessment is not None
    assert report.impact_assessment.direction == ImpactDirection.UNKNOWN


def test_cli_outputs_markdown_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    with patch(
        "market_intelligence_skill.cli.research",
        return_value=research(
            subject="NVIDIA",
            as_of="2026-12-11T00:00:00Z",
            providers=(_MockProvider("sec_edgar_submissions", []),),
        ),
    ):
        rc_md = cli_main(["NVIDIA", "--format", "markdown"])
        assert rc_md == 0
        out_md = capsys.readouterr().out
        assert "# Market Intelligence Report: NVIDIA Corporation" in out_md

        rc_json = cli_main(["NVIDIA", "--format", "json"])
        assert rc_json == 0
        out_json = capsys.readouterr().out
        assert '"subject": "NVIDIA Corporation"' in out_json


@pytest.mark.live
def test_live_providers_smoke() -> None:
    report = research(
        subject="NVIDIA",
        question="What are NVIDIA's recent filings and policy developments?",
        limit_per_provider=5,
        timeout_seconds=15.0,
    )
    assert report.entity is not None
    assert report.entity.cik == "0001045810"
    assert any(s.succeeded for s in report.provider_statuses)
