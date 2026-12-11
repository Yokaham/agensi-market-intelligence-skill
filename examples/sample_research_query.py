"""Example usage of the Market Intelligence Analyst research engine."""

import argparse
from datetime import UTC, datetime, timedelta

from market_intelligence_skill import (
    CredibilityTier,
    render_markdown,
    research,
)
from market_intelligence_skill.providers.base import EvidenceItem, EvidenceProvider, EvidenceQuery


class _FixtureProvider(EvidenceProvider):
    """Deterministic fixture provider for offline demonstration."""

    def __init__(self, name: str, items: list[EvidenceItem]) -> None:
        super().__init__()
        self._name = name
        self._items = items

    @property
    def provider_name(self) -> str:
        return self._name

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        _ = query, retrieved_at
        return list(self._items)


def run_fixture_demo() -> str:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    providers = (
        _FixtureProvider(
            "sec_edgar_submissions",
            [
                EvidenceItem(
                    canonical_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000100/nvda-10q.htm",
                    title="NVIDIA CORP SEC Form 10-Q (2026-11-20)",
                    summary="Official SEC filing 10-Q submitted on 2026-11-20 noting record data center revenue growth and supply chain reliance on TSMC.",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=as_of - timedelta(days=21),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                    entities=("NVDA", "NVIDIA CORP"),
                )
            ],
        ),
        _FixtureProvider(
            "yahoo_finance_rss",
            [
                EvidenceItem(
                    canonical_url="https://finance.yahoo.com/news/nvda-ai-demand-1",
                    title="NVIDIA beats quarterly guidance on strong data center demand",
                    summary="Data center expansion continues while competition from AMD intensifies.",
                    publisher="Reuters",
                    category="financial_news",
                    published_at=as_of - timedelta(days=2),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                    entities=("NVDA",),
                )
            ],
        ),
        _FixtureProvider(
            "gdelt_doc_2",
            [
                EvidenceItem(
                    canonical_url="https://example.com/export-controls-nvda",
                    title="US Department of Commerce reviews semiconductor export restriction rules impacting NVIDIA",
                    summary="New export control guidance could restrict advanced AI chip shipments.",
                    publisher="ft.com",
                    category="policy_and_macro",
                    published_at=as_of - timedelta(days=1),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                    entities=("NVDA",),
                )
            ],
        ),
        _FixtureProvider(
            "federal_reserve_rss",
            [
                EvidenceItem(
                    canonical_url="https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm",
                    title="Federal Reserve issues FOMC statement on interest rate policy",
                    summary="FOMC held the policy rate steady amid moderating inflation.",
                    publisher="Federal Reserve",
                    category="macroeconomic",
                    published_at=as_of - timedelta(days=2),
                    retrieved_at=as_of,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                    entities=("Federal Reserve",),
                )
            ],
        ),
    )

    report = research(
        subject="NVIDIA",
        question="Assess NVIDIA's competitive position and major business risks.",
        as_of=as_of,
        providers=providers,
    )
    return render_markdown(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Market Intelligence Analyst sample query.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live public providers instead of deterministic offline fixtures.",
    )
    args = parser.parse_args()
    if args.live:
        live_report = research(
            subject="NVIDIA",
            question="Assess NVIDIA's competitive position and major business risks.",
        )
        print(render_markdown(live_report))
    else:
        print(run_fixture_demo())
