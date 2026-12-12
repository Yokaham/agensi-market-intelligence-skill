"""Research planning: translates ResearchRequest + EntityResolution into provider queries."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from market_intelligence_skill.models import (
    EntityResolution,
    EntityType,
    ResearchRequest,
)
from market_intelligence_skill.providers.base import EvidenceQuery


@dataclass(frozen=True)
class PlannedQuery:
    """A single provider query scheduled by the ResearchPlanner."""

    provider_name: str
    query: EvidenceQuery
    rationale: str


@dataclass(frozen=True)
class ResearchPlan:
    """Structured execution plan for evidence collection."""

    request: ResearchRequest
    entity: EntityResolution
    as_of: datetime
    window_start: datetime
    tasks: tuple[PlannedQuery, ...]
    keywords: tuple[str, ...]
    competitor_names: tuple[str, ...]
    regulator_names: tuple[str, ...]
    planning_notes: tuple[str, ...]


class ResearchPlanner:
    """Builds a multi-provider EvidenceQuery plan from a ResearchRequest."""

    def plan(
        self,
        request: ResearchRequest,
        entity: EntityResolution,
    ) -> ResearchPlan:
        as_of = request.as_of or datetime.now(UTC)
        window_start = as_of - timedelta(days=request.lookback_days)
        tasks: list[PlannedQuery] = []
        notes: list[str] = []

        competitors: tuple[str, ...] = ()
        regulators: tuple[str, ...] = ()
        if not entity.is_ambiguous and entity.candidates:
            cand = entity.candidates[0]
            competitors = cand.competitors
            regulators = cand.regulators

        keywords = self._extract_keywords(request, entity)

        if entity.is_ambiguous:
            notes.append(
                "Entity identification is ambiguous; skipping single-company SEC/ticker feeds "
                "to avoid misattributing filings to the wrong legal entity."
            )
            tasks.append(
                PlannedQuery(
                    provider_name="gdelt_doc_2",
                    query=EvidenceQuery(
                        subject=request.subject,
                        category="disambiguation_news",
                        limit=request.limit_per_provider,
                        as_of=as_of,
                    ),
                    rationale="Broad news search to gather context for ambiguous subject.",
                )
            )
        else:
            # 1. SEC EDGAR for US-listed companies with a resolved CIK
            cik = entity.cik or request.extra.get("cik", "").strip() or None
            if cik:
                tasks.append(
                    PlannedQuery(
                        provider_name="sec_edgar_submissions",
                        query=EvidenceQuery(
                            subject=entity.tickers[0] if entity.tickers else entity.resolved_name,
                            category="company_filing",
                            limit=request.limit_per_provider,
                            as_of=as_of,
                            extra={"cik": cik, "question": request.question},
                        ),
                        rationale=f"Official SEC EDGAR filings for CIK {cik}.",
                    )
                )
            elif entity.entity_type == EntityType.COMPANY:
                notes.append(
                    f"No SEC CIK available for '{entity.resolved_name}'; official US SEC filings skipped."
                )

            # 2. Yahoo Finance RSS for tickered assets
            if entity.tickers:
                primary_ticker = entity.tickers[0]
                tasks.append(
                    PlannedQuery(
                        provider_name="yahoo_finance_rss",
                        query=EvidenceQuery(
                            subject=primary_ticker,
                            category="financial_news",
                            limit=request.limit_per_provider,
                            as_of=as_of,
                        ),
                        rationale=f"Financial news headlines for ticker {primary_ticker}.",
                    )
                )

            # 3. GDELT Doc 2.0 for company/industry/policy news
            gdelt_subject = (
                entity.aliases[0]
                if entity.aliases and entity.entity_type == EntityType.COMPANY
                else entity.resolved_name
            )
            tasks.append(
                PlannedQuery(
                    provider_name="gdelt_doc_2",
                    query=EvidenceQuery(
                        subject=gdelt_subject,
                        category="policy_and_macro",
                        limit=request.limit_per_provider,
                        as_of=as_of,
                    ),
                    rationale=f"Global news and industry coverage for '{gdelt_subject}'.",
                )
            )

            # Optional policy/regulatory query when relevant
            if request.include_policy and (
                regulators or entity.entity_type in (EntityType.INDUSTRY, EntityType.MACRO_POLICY)
            ):
                policy_query = f"{gdelt_subject} regulation OR policy OR tariff"
                tasks.append(
                    PlannedQuery(
                        provider_name="gdelt_doc_2",
                        query=EvidenceQuery(
                            subject=policy_query,
                            category="regulatory_policy",
                            limit=max(5, request.limit_per_provider // 2),
                            as_of=as_of,
                        ),
                        rationale="Targeted regulatory and government policy coverage.",
                    )
                )

            # Optional competitor context query
            if request.include_competitors and competitors:
                comp_terms = " OR ".join(competitors[:3])
                tasks.append(
                    PlannedQuery(
                        provider_name="gdelt_doc_2",
                        query=EvidenceQuery(
                            subject=f"{gdelt_subject} ({comp_terms})",
                            category="competitive_landscape",
                            limit=max(5, request.limit_per_provider // 2),
                            as_of=as_of,
                        ),
                        rationale="Competitive landscape coverage against known peers.",
                    )
                )

        # 4. Federal Reserve RSS for macro/policy context
        q_lower = request.question.casefold()
        if entity.entity_type in (
            EntityType.MACRO_POLICY,
            EntityType.REGULATOR,
            EntityType.COMPANY,
            EntityType.INDUSTRY,
            EntityType.CRYPTOCURRENCY,
        ) or any(w in q_lower for w in ("rate", "inflation", "fed", "macro", "policy")):
            tasks.append(
                PlannedQuery(
                    provider_name="federal_reserve_rss",
                    query=EvidenceQuery(
                        subject=entity.resolved_name,
                        category="macroeconomic",
                        limit=request.limit_per_provider,
                        as_of=as_of,
                    ),
                    rationale="Official Federal Reserve policy and macroeconomic releases.",
                )
            )

        return ResearchPlan(
            request=request,
            entity=entity,
            as_of=as_of,
            window_start=window_start,
            tasks=tuple(tasks),
            keywords=keywords,
            competitor_names=competitors,
            regulator_names=regulators,
            planning_notes=tuple(notes),
        )

    @staticmethod
    def _extract_keywords(request: ResearchRequest, entity: EntityResolution) -> tuple[str, ...]:
        terms: list[str] = [entity.resolved_name, request.subject]
        terms.extend(entity.tickers)
        terms.extend(entity.aliases[:4])
        if entity.industry:
            terms.append(entity.industry)
        if entity.sector:
            terms.append(entity.sector)
        seen: set[str] = set()
        unique: list[str] = []
        for term in terms:
            cleaned = term.strip()
            if cleaned and cleaned.casefold() not in seen:
                seen.add(cleaned.casefold())
                unique.append(cleaned)
        return tuple(unique)
