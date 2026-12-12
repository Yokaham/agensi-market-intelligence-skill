"""Deterministic tests for Phase 3.1C.2.1 claim-sensitive metadata evaluation."""

import json
from datetime import UTC, datetime
from unittest.mock import patch

from market_intelligence_skill import (
    ContentScope,
    CredibilityTier,
    EvidenceStrength,
    FindingClassification,
    ImpactMagnitude,
    MetadataClaimSupport,
    classify_metadata_claim,
    render_markdown,
    research,
)
from market_intelligence_skill.providers import (
    EvidenceItem,
    RateLimiter,
    SECEdgarSubmissionsProvider,
)


def _sec_item(
    *,
    form: str = "10-Q",
    filing_date: str = "2026-11-20",
    report_period: str | None = "2026-10-25",
    accession_number: str = "0001045810-26-000100",
    filing_items: tuple[str, ...] = (),
    summary: str = "Official SEC filing submitted (metadata only).",
) -> EvidenceItem:
    return EvidenceItem(
        canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000100/doc.htm",
        title=f"NVIDIA CORP SEC Form {form} ({filing_date})",
        summary=summary,
        publisher="SEC EDGAR",
        category="company_filing",
        published_at=datetime.fromisoformat(filing_date).replace(tzinfo=UTC),
        retrieved_at=datetime(2026, 12, 11, 0, 0, tzinfo=UTC),
        credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
        content_scope=ContentScope.METADATA_ONLY,
        accession_number=accession_number,
        report_period=report_period,
        filing_form=form,
        filing_items=filing_items,
    )


def test_1_to_6_metadata_supported_claims() -> None:
    item_10q = _sec_item(form="10-Q")
    item_8k = _sec_item(
        form="8-K",
        filing_date="2026-12-01",
        report_period=None,
        accession_number="0001045810-26-000200",
        filing_items=("2.02", "9.01"),
    )

    assert (
        classify_metadata_claim("Did NVIDIA submit a filing?", item_10q)
        == MetadataClaimSupport.METADATA_FACT_SUPPORTED
    )
    assert (
        classify_metadata_claim("Did NVIDIA file a Form 10-Q?", item_10q)
        == MetadataClaimSupport.METADATA_FACT_SUPPORTED
    )
    assert (
        classify_metadata_claim("What is the filing date 2026-11-20?", item_10q)
        == MetadataClaimSupport.METADATA_FACT_SUPPORTED
    )
    assert (
        classify_metadata_claim("Confirm accession number 0001045810-26-000100.", item_10q)
        == MetadataClaimSupport.METADATA_FACT_SUPPORTED
    )
    assert (
        classify_metadata_claim("Does the filing cover report period 2026-10-25?", item_10q)
        == MetadataClaimSupport.METADATA_FACT_SUPPORTED
    )
    assert (
        classify_metadata_claim("Which 8-K items (2.02) were reported?", item_8k)
        == MetadataClaimSupport.METADATA_FACT_SUPPORTED
    )


def test_7_to_11_substantive_and_synthetic_claims_not_supported_by_metadata() -> None:
    # Even if synthetic summary mentions revenue/risk/material event, metadata cannot support them
    item = _sec_item(
        summary="Synthetic text mentioning revenue growth, risk factors, and material event details."
    )

    assert (
        classify_metadata_claim("What revenue figure did NVIDIA report in its 10-Q?", item)
        == MetadataClaimSupport.REQUIRES_DOCUMENT_CONTENT
    )
    assert (
        classify_metadata_claim("What business risk factors did management identify?", item)
        == MetadataClaimSupport.REQUIRES_DOCUMENT_CONTENT
    )
    assert (
        classify_metadata_claim("Describe the material operational change in the filing.", item)
        == MetadataClaimSupport.REQUIRES_DOCUMENT_CONTENT
    )
    assert (
        classify_metadata_claim("Did the company revise its financial outlook?", item)
        == MetadataClaimSupport.REQUIRES_DOCUMENT_CONTENT
    )
    assert (
        classify_metadata_claim("Assess NVIDIA's competitive position.", item)
        == MetadataClaimSupport.UNMATCHED
    )


def test_12_13_14_end_to_end_metadata_fact_vs_substantive_question() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    sec_payload = {
        "name": "NVIDIA CORP",
        "filings": {
            "recent": {
                "form": ["8-K"],
                "filingDate": ["2026-12-01"],
                "reportDate": [""],
                "accessionNumber": ["0001045810-26-000200"],
                "primaryDocument": ["nvda-8k.htm"],
                "acceptanceDateTime": ["2026-12-01T21:15:00.000Z"],
                "items": [["2.02", "9.01"]],
            }
        },
    }
    sec = SECEdgarSubmissionsProvider(
        user_agent="AnalystOrg/1.0 (analyst@orgdomain.com)", rate_limiter=RateLimiter(0.0)
    )

    # A. Metadata-supported question -> FACT with high metadata confidence, LOW corporate impact,
    # and explicit disclosure that filing contents were not retrieved.
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(sec_payload),
    ):
        meta_report = research(
            subject="NVIDIA",
            question="Confirm NVIDIA's 8-K filing and item codes 2.02.",
            as_of=as_of,
            providers=(sec,),
        )

    assert len(meta_report.findings) == 1
    mf = meta_report.findings[0]
    assert mf.classification == FindingClassification.FACT
    assert mf.confidence >= 0.50
    assert mf.impact_magnitude == ImpactMagnitude.LOW
    assert "[METADATA FACT — filing contents not retrieved]" in mf.description
    assert meta_report.sources[0].credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
    assert meta_report.sources[0].content_scope == ContentScope.METADATA_ONLY
    assert meta_report.sources[0].accepted_at == datetime(2026, 12, 1, 21, 15, 0, tzinfo=UTC)
    assert any("Metadata-only evidence" in g for g in meta_report.information_gaps)
    assert "[METADATA FACT — filing contents not retrieved]" in render_markdown(meta_report)

    # B. Substantive content question -> stays conservative REPORTED_CLAIM with low confidence
    with patch(
        "market_intelligence_skill.providers.adapters._http_get_text",
        return_value=json.dumps(sec_payload),
    ):
        sub_report = research(
            subject="NVIDIA",
            question="What revenue and margin guidance did NVIDIA report in its 8-K?",
            as_of=as_of,
            providers=(sec,),
        )

    assert len(sub_report.findings) == 1
    sf = sub_report.findings[0]
    assert sf.classification == FindingClassification.REPORTED_CLAIM
    assert sf.confidence <= 0.25
    assert sf.impact_magnitude == ImpactMagnitude.LOW
    assert "[METADATA ONLY — filing contents not retrieved]" in sf.description
    _ = EvidenceStrength.DIRECT_FACT
