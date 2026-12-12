"""Deterministic offline tests for Phase 3.1C.1 ContentScope foundation."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from market_intelligence_skill import (
    ContentScope,
    CredibilityTier,
    EntityResolver,
    EvidenceEvaluator,
    EvidenceNormalizer,
    EvidenceStrength,
    FindingClassification,
    ImpactMagnitude,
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
    FederalReserveRSSProvider,
    GDELTDocProvider,
    RateLimiter,
    SECEdgarSubmissionsProvider,
    YahooFinanceRSSProvider,
)


def test_1_content_scope_enum_values() -> None:
    assert ContentScope.METADATA_ONLY.value == "METADATA_ONLY"
    assert ContentScope.EXCERPT.value == "EXCERPT"
    assert ContentScope.FULL_TEXT.value == "FULL_TEXT"


def test_2_backward_compatible_defaults_for_existing_providers() -> None:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    yahoo_rss = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>NVDA news</title><link>https://example.com/y1</link>
      <pubDate>Thu, 10 Dec 2026 10:00:00 +0000</pubDate></item></channel></rss>"""
    fed_rss = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>FOMC statement</title><link>https://example.com/f1</link>
      <pubDate>Wed, 09 Dec 2026 14:00:00 +0000</pubDate></item></channel></rss>"""
    gdelt_json = {
        "articles": [
            {
                "title": "Semiconductor policy",
                "url": "https://example.com/g1",
                "seendate": "20261209T080000Z",
                "domain": "ft.com",
            }
        ]
    }

    y_items = YahooFinanceRSSProvider.parse_rss(yahoo_rss, "NVDA", now)
    f_items = FederalReserveRSSProvider.parse_rss(fed_rss, "USD", now)
    g_items = GDELTDocProvider.parse_gdelt_json(gdelt_json, "NVDA", now)

    for items in (y_items, f_items, g_items):
        assert len(items) == 1
        assert items[0].content_scope == ContentScope.EXCERPT
        assert items[0].accession_number is None
        assert items[0].report_period is None

    cite = SourceCitation(source_id="s1", title="T", publisher="P", published_at=now)
    assert cite.content_scope == ContentScope.EXCERPT


def test_3_4_sec_metadata_only_cannot_become_direct_fact_but_keeps_authority() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = ResearchPlanner().plan(
        ResearchRequest(subject="NVIDIA", as_of=as_of), EntityResolver().resolve("NVIDIA")
    )
    sec_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-Q"],
                "filingDate": ["2026-11-20"],
                "reportDate": ["2026-10-25"],
                "accessionNumber": ["0001045810-26-000100"],
                "primaryDocument": ["nvda-10q.htm"],
            }
        },
    }
    items = SECEdgarSubmissionsProvider.parse_submissions_json(
        sec_payload, "0001045810", "NVDA", as_of
    )
    assert len(items) == 1
    assert items[0].credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
    assert items[0].content_scope == ContentScope.METADATA_ONLY

    evaluated = EvidenceEvaluator().evaluate(
        [CollectedEvidence(item=items[0], source_provider="sec_edgar_submissions")], plan
    )
    assert len(evaluated) == 1
    ev = evaluated[0]
    # Credibility preserved, but strength & weight bounded by METADATA_ONLY
    assert ev.credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
    assert ev.content_scope == ContentScope.METADATA_ONLY
    assert ev.evidence_strength != EvidenceStrength.DIRECT_FACT
    assert ev.effective_weight <= 0.25


def test_5_6_excerpt_and_full_text_preserved_and_weighted_higher_than_metadata() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = ResearchPlanner().plan(
        ResearchRequest(subject="NVIDIA", as_of=as_of), EntityResolver().resolve("NVIDIA")
    )

    def _mk(scope: ContentScope, suffix: str) -> CollectedEvidence:
        return CollectedEvidence(
            item=EvidenceItem(
                canonical_url=f"https://www.sec.gov/Archives/edgar/data/1045810/1/{suffix}.htm",
                title=f"NVIDIA CORP SEC Form 10-Q ({suffix})",
                summary="Official SEC filing 10-Q.",
                publisher="SEC EDGAR",
                category="company_filing",
                published_at=as_of - timedelta(days=5),
                retrieved_at=as_of,
                credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                content_scope=scope,
            ),
            source_provider="sec_edgar_submissions",
        )

    evaluated = EvidenceEvaluator().evaluate(
        [
            _mk(ContentScope.FULL_TEXT, "full"),
            _mk(ContentScope.EXCERPT, "excerpt"),
            _mk(ContentScope.METADATA_ONLY, "meta"),
        ],
        plan,
    )
    by_url = {e.canonical_url.rsplit("/", 1)[-1]: e for e in evaluated}
    assert by_url["full.htm"].content_scope == ContentScope.FULL_TEXT
    assert by_url["full.htm"].evidence_strength == EvidenceStrength.DIRECT_FACT
    assert by_url["excerpt.htm"].content_scope == ContentScope.EXCERPT
    assert by_url["excerpt.htm"].evidence_strength == EvidenceStrength.DIRECT_FACT
    assert by_url["meta.htm"].content_scope == ContentScope.METADATA_ONLY
    assert by_url["meta.htm"].evidence_strength != EvidenceStrength.DIRECT_FACT
    assert (
        by_url["full.htm"].effective_weight
        > by_url["excerpt.htm"].effective_weight
        > by_url["meta.htm"].effective_weight
    )


def test_7_accession_number_and_report_period_survive_normalization() -> None:
    now = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    sec_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-Q"],
                "filingDate": ["2026-11-20"],
                "reportDate": ["2026-10-25"],
                "accessionNumber": ["0001045810-26-000100"],
                "primaryDocument": ["nvda-10q.htm"],
            }
        },
    }
    raw_items = SECEdgarSubmissionsProvider.parse_submissions_json(
        sec_payload, "0001045810", "NVDA", now
    )
    normalized = EvidenceNormalizer().normalize(
        [CollectedEvidence(item=raw_items[0], source_provider="sec_edgar_submissions")]
    )
    assert len(normalized) == 1
    assert normalized[0].item.accession_number == "0001045810-26-000100"
    assert normalized[0].item.report_period == "2026-10-25"
    assert normalized[0].item.content_scope == ContentScope.METADATA_ONLY


def test_8_9_10_json_markdown_and_information_gaps_disclose_metadata_only() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    sec_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["10-Q"],
                "filingDate": ["2026-11-20"],
                "reportDate": ["2026-10-25"],
                "accessionNumber": ["0001045810-26-000100"],
                "primaryDocument": ["nvda-10q.htm"],
            }
        },
    }
    sec = SECEdgarSubmissionsProvider(
        user_agent="TestAgent/0.1 (test@example.com)", rate_limiter=RateLimiter(0.0)
    )
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(sec_payload),
    ):
        report = research(subject="NVIDIA", as_of=as_of, providers=(sec,))

    assert len(report.sources) == 1
    src = report.sources[0]
    assert src.content_scope == ContentScope.METADATA_ONLY
    assert src.accession_number == "0001045810-26-000100"
    assert src.report_period == "2026-10-25"

    assert len(report.findings) == 1
    finding = report.findings[0]
    assert finding.classification != FindingClassification.FACT
    assert finding.impact_magnitude == ImpactMagnitude.LOW
    assert finding.confidence <= 0.25
    assert "METADATA ONLY" in finding.description

    meta_gaps = [g for g in report.information_gaps if "Metadata-only evidence" in g]
    assert len(meta_gaps) == 1
    assert "0001045810-26-000100" in meta_gaps[0]

    # JSON round-trip preserves content_scope, accession_number, report_period
    rep_json = ResearchReport.model_validate(json.loads(report.model_dump_json()))
    assert rep_json.sources[0].content_scope == ContentScope.METADATA_ONLY
    assert rep_json.sources[0].accession_number == "0001045810-26-000100"
    assert rep_json.sources[0].report_period == "2026-10-25"

    # Markdown clearly identifies metadata-only evidence
    md = render_markdown(report)
    assert "[METADATA ONLY — filing contents not retrieved]" in md
    assert "Scope: `METADATA_ONLY`" in md
    assert "Accession: `0001045810-26-000100`" in md
    assert "Report Period: `2026-10-25`" in md
    assert "filing contents were not retrieved or analyzed" in md
