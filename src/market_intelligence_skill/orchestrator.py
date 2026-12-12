"""Central research orchestration pipeline and programmatic entry point."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from market_intelligence_skill.collector import EvidenceCollector
from market_intelligence_skill.config import ConfigurationError, SkillConfig, load_config
from market_intelligence_skill.entity_resolution import EntityResolver
from market_intelligence_skill.evaluator import EvidenceEvaluator, EvidenceNormalizer
from market_intelligence_skill.impact import ImpactAssessor
from market_intelligence_skill.models import ResearchReport, ResearchRequest
from market_intelligence_skill.planner import ResearchPlanner
from market_intelligence_skill.providers.adapters import (
    FederalReserveRSSProvider,
    GDELTDocProvider,
    SECEdgarSubmissionsProvider,
    YahooFinanceRSSProvider,
    validate_sec_user_agent,
)
from market_intelligence_skill.providers.base import EvidenceProvider
from market_intelligence_skill.relationships import RelationshipAnalyzer
from market_intelligence_skill.report_builder import ResearchReportBuilder


def default_providers(
    *,
    sec_user_agent: str | None = None,
    sec_fetch_documents: bool = True,
    sec_max_documents: int = 10,
) -> tuple[EvidenceProvider, ...]:
    """Instantiate default public evidence providers.

    SEC EDGAR requires a user-configured User-Agent with real contact info.
    When *sec_user_agent* is omitted, SEC EDGAR is not enabled automatically
    rather than sending a fabricated placeholder identity.
    """
    providers: list[EvidenceProvider] = [
        YahooFinanceRSSProvider(),
        GDELTDocProvider(),
        FederalReserveRSSProvider(),
    ]
    if sec_user_agent is not None:
        try:
            validated = validate_sec_user_agent(sec_user_agent)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        providers.insert(
            1,
            SECEdgarSubmissionsProvider(
                user_agent=validated,
                fetch_documents=sec_fetch_documents,
                max_documents=sec_max_documents,
            ),
        )
    return tuple(providers)


def _parse_as_of(as_of: datetime | str | None) -> datetime | None:
    if as_of is None:
        return None
    if isinstance(as_of, datetime):
        return as_of.replace(tzinfo=UTC) if as_of.tzinfo is None else as_of.astimezone(UTC)
    text = as_of.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class ResearchEngine:
    """Coordinates entity resolution, planning, collection, evaluation, and reporting."""

    def __init__(
        self,
        *,
        config: SkillConfig | None = None,
        providers: Sequence[EvidenceProvider] | None = None,
        resolver: EntityResolver | None = None,
        planner: ResearchPlanner | None = None,
        normalizer: EvidenceNormalizer | None = None,
        evaluator: EvidenceEvaluator | None = None,
        relationship_analyzer: RelationshipAnalyzer | None = None,
        impact_assessor: ImpactAssessor | None = None,
        report_builder: ResearchReportBuilder | None = None,
        timeout_seconds: float | None = None,
        sec_user_agent: str | None = None,
    ) -> None:
        self.config = config or load_config()
        active_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self.config.collection.provider_timeout_seconds
        )
        effective_sec_ua = (
            sec_user_agent if sec_user_agent is not None else self.config.collection.sec_user_agent
        )
        active_providers = (
            tuple(providers)
            if providers is not None
            else default_providers(
                sec_user_agent=effective_sec_ua,
                sec_fetch_documents=self.config.collection.sec_fetch_documents,
                sec_max_documents=self.config.collection.sec_max_documents,
            )
        )
        self.resolver = resolver or EntityResolver()
        self.planner = planner or ResearchPlanner()
        self.collector = EvidenceCollector(active_providers, timeout_seconds=active_timeout)
        self.normalizer = normalizer or EvidenceNormalizer()
        self.evaluator = evaluator or EvidenceEvaluator(
            credibility_weights=self.config.credibility_tiers.to_tier_weights(),
            syndication_weight_factor=self.config.evaluation.syndication_weight_factor,
        )
        self.relationship_analyzer = relationship_analyzer or RelationshipAnalyzer()
        self.impact_assessor = impact_assessor or ImpactAssessor(
            min_sources_for_high_confidence=(
                self.config.confidence_bounds.min_sources_for_high_confidence
            ),
            sparse_coverage_threshold=self.config.confidence_bounds.sparse_coverage_threshold,
            directional_score_threshold=self.config.evaluation.directional_score_threshold,
        )
        self.report_builder = report_builder or ResearchReportBuilder()

    def run(self, request: ResearchRequest) -> ResearchReport:
        """Execute the full evidence-first research pipeline for a ResearchRequest."""
        entity = self.resolver.resolve(request.subject, extra=request.extra)
        plan = self.planner.plan(request, entity)
        collection = self.collector.collect(plan)
        normalized = self.normalizer.normalize(collection.items)
        evaluated = self.evaluator.evaluate(normalized, plan)
        relationships = self.relationship_analyzer.analyze(
            entity,
            evaluated,
            known_competitors=plan.competitor_names,
            known_regulators=plan.regulator_names,
        )
        impact, sentiment = self.impact_assessor.assess(evaluated, is_ambiguous=entity.is_ambiguous)
        return self.report_builder.build(
            plan=plan,
            collection=collection,
            evaluated=evaluated,
            relationships=relationships,
            impact=impact,
            sentiment=sentiment,
        )


def research(
    subject: str,
    question: str = "Provide an evidence-based market intelligence assessment.",
    *,
    as_of: datetime | str | None = None,
    lookback_days: int | None = None,
    limit_per_provider: int | None = None,
    include_competitors: bool = True,
    include_policy: bool = True,
    extra: dict[str, str] | None = None,
    providers: Sequence[EvidenceProvider] | None = None,
    config: SkillConfig | None = None,
    config_path: str | Path | None = None,
    timeout_seconds: float | None = None,
    sec_user_agent: str | None = None,
) -> ResearchReport:
    """Programmatic entry point to investigate a company, industry, or policy topic."""
    if config is not None and config_path is not None:
        raise ConfigurationError("Provide either 'config' or 'config_path', not both.")
    active_config = config if config is not None else load_config(config_path)
    parsed_as_of = _parse_as_of(as_of)
    req = ResearchRequest(
        subject=subject,
        question=question,
        as_of=parsed_as_of,
        lookback_days=(
            lookback_days
            if lookback_days is not None
            else active_config.evidence_policy.max_source_age_days
        ),
        limit_per_provider=(
            limit_per_provider
            if limit_per_provider is not None
            else active_config.collection.limit_per_provider
        ),
        include_competitors=include_competitors,
        include_policy=include_policy,
        extra=extra or {},
    )
    engine = ResearchEngine(
        config=active_config,
        providers=providers,
        timeout_seconds=timeout_seconds,
        sec_user_agent=sec_user_agent,
    )
    return engine.run(req)
