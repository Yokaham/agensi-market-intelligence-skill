"""Structured ResearchReport builder and Markdown renderer."""

from collections.abc import Sequence

from market_intelligence_skill.collector import CollectionResult
from market_intelligence_skill.models import (
    EntityRelationship,
    EvaluatedEvidence,
    EvidenceStrength,
    FactualClaim,
    FindingClassification,
    ImpactAssessment,
    ImpactDirection,
    ImpactMagnitude,
    IndependenceStatus,
    RelevanceLevel,
    ResearchFinding,
    ResearchReport,
    SentimentAssessment,
    SourceCitation,
    SourceRecord,
)
from market_intelligence_skill.planner import ResearchPlan


def _evidence_to_citation(ev: EvaluatedEvidence) -> SourceCitation:
    return SourceCitation(
        source_id=ev.item_id,
        title=ev.title,
        publisher=ev.original_publisher,
        url=ev.canonical_url,
        published_at=ev.published_at,
        observed_at=ev.observed_at,
        credibility_tier=ev.credibility_tier,
    )


def _format_ev_date(ev: EvaluatedEvidence) -> str:
    if ev.published_at is not None:
        return ev.published_at.date().isoformat()
    if ev.observed_at is not None:
        return f"observed {ev.observed_at.date().isoformat()}"
    return "date unknown"


def _evidence_to_claim(ev: EvaluatedEvidence) -> FactualClaim:
    statement = f"{ev.title}. {ev.summary}".strip() if ev.summary else ev.title
    return FactualClaim(
        statement=statement,
        category=ev.category,
        citation=_evidence_to_citation(ev),
        relevance_score=ev.relevance_score,
        polarity=ev.polarity,
    )


class ResearchReportBuilder:
    """Constructs a complete, citation-grounded ResearchReport."""

    def build(
        self,
        *,
        plan: ResearchPlan,
        collection: CollectionResult,
        evaluated: Sequence[EvaluatedEvidence],
        relationships: Sequence[EntityRelationship],
        impact: ImpactAssessment,
        sentiment: SentimentAssessment,
    ) -> ResearchReport:
        relevant = [e for e in evaluated if e.relevance_level != RelevanceLevel.UNRELATED]
        independent = [e for e in relevant if e.independence_status == IndependenceStatus.ORIGINAL]

        facts = tuple(_evidence_to_claim(e) for e in relevant)
        findings = self._build_findings(independent or relevant)
        context = self._build_context(plan, relevant)
        opportunities = self._build_opportunities(independent or relevant)
        risks = self._build_risks(independent or relevant, impact)
        gaps = self._build_information_gaps(plan, collection, evaluated, relevant)
        limitations = tuple(
            dict.fromkeys(
                [*impact.limitations, *plan.entity.ambiguity_warnings, *plan.planning_notes]
            )
        )
        interpretations = self._build_interpretations(plan, independent, impact, sentiment)
        exec_summary = self._build_executive_summary(plan, independent, impact, sentiment, gaps)

        sources = tuple(
            SourceRecord(
                source_id=e.item_id,
                title=e.title,
                publisher=e.original_publisher,
                canonical_url=e.canonical_url,
                published_at=e.published_at,
                observed_at=e.observed_at,
                retrieved_at=e.retrieved_at,
                credibility_tier=e.credibility_tier,
                relevance_level=e.relevance_level,
                source_provider=e.source_provider,
                evidence_strength=e.evidence_strength,
            )
            for e in evaluated
        )

        return ResearchReport(
            subject=plan.entity.resolved_name,
            generated_at=plan.as_of,
            facts=facts,
            assessment=sentiment,
            interpretations=interpretations,
            key_risks=risks,
            limitations=limitations,
            research_question=plan.request.question,
            research_period_days=plan.request.lookback_days,
            entity=plan.entity,
            executive_summary=exec_summary,
            findings=findings,
            context=context,
            relationships=tuple(relationships),
            recent_developments=tuple(relevant[:12]),
            opportunities=opportunities,
            impact_assessment=impact,
            information_gaps=gaps,
            provider_statuses=collection.provider_statuses,
            sources=sources,
        )

    @staticmethod
    def _build_findings(items: Sequence[EvaluatedEvidence]) -> tuple[ResearchFinding, ...]:
        findings: list[ResearchFinding] = []
        for ev in items[:10]:
            if ev.evidence_strength == EvidenceStrength.DIRECT_FACT:
                classification = FindingClassification.FACT
            elif ev.evidence_strength == EvidenceStrength.REPORTED_CLAIM:
                classification = FindingClassification.REPORTED_CLAIM
            else:
                classification = FindingClassification.INTERPRETATION

            if ev.polarity > 0.1:
                direction = ImpactDirection.POSITIVE
            elif ev.polarity < -0.1:
                direction = ImpactDirection.NEGATIVE
            else:
                direction = ImpactDirection.NEUTRAL

            magnitude = (
                ImpactMagnitude.HIGH
                if ev.relevance_level == RelevanceLevel.DIRECT and abs(ev.polarity) >= 0.4
                else ImpactMagnitude.MEDIUM
                if ev.relevance_level in (RelevanceLevel.DIRECT, RelevanceLevel.INDUSTRY)
                else ImpactMagnitude.LOW
            )
            desc = f"{ev.title} — {ev.summary}" if ev.summary else ev.title
            findings.append(
                ResearchFinding(
                    description=desc,
                    classification=classification,
                    citations=(_evidence_to_citation(ev),),
                    impact_direction=direction,
                    impact_magnitude=magnitude,
                    confidence=round(min(0.95, max(0.15, ev.effective_weight)), 3),
                )
            )
        return tuple(findings)

    @staticmethod
    def _build_context(
        plan: ResearchPlan, relevant: Sequence[EvaluatedEvidence]
    ) -> tuple[str, ...]:
        ctx: list[str] = []
        ent = plan.entity
        if ent.canonical_id:
            ctx.append(
                f"Identified as {ent.resolved_name} ({ent.entity_type.value}, ID: {ent.canonical_id})."
            )
        else:
            ctx.append(
                f"Subject '{ent.query_name}' classified as {ent.entity_type.value} "
                f"(identification confidence: {ent.confidence:.2f})."
            )
        if ent.sector or ent.industry:
            ctx.append(
                f"Classification: sector={ent.sector or 'N/A'}, industry={ent.industry or 'N/A'}, "
                f"jurisdiction={ent.country or 'N/A'}."
            )
        if ent.tickers:
            ctx.append(f"Known ticker symbol(s): {', '.join(ent.tickers)}.")
        filings = [e for e in relevant if e.category == "company_filing"]
        if filings:
            ctx.append(
                f"Observed {len(filings)} official regulatory filing(s) in the research window "
                f"(latest: {filings[0].title})."
            )
        return tuple(ctx)

    @staticmethod
    def _build_opportunities(items: Sequence[EvaluatedEvidence]) -> tuple[str, ...]:
        opps = [
            f"{e.title} [{e.original_publisher}, {_format_ev_date(e)}]"
            for e in items
            if e.polarity > 0.1 and e.evidence_strength != EvidenceStrength.SPECULATION
        ]
        if not opps:
            return (
                (
                    "No clearly corroborated positive catalysts or opportunities were established "
                    "in the collected evidence."
                ),
            )
        return tuple(opps[:5])

    @staticmethod
    def _build_risks(
        items: Sequence[EvaluatedEvidence], impact: ImpactAssessment
    ) -> tuple[str, ...]:
        risks = [
            f"{e.title} [{e.original_publisher}, {_format_ev_date(e)}]"
            for e in items
            if e.polarity < -0.1
        ]
        for ce in impact.counterevidence:
            if ce not in risks:
                risks.append(ce)
        if not risks:
            return (
                (
                    "No explicit adverse risk events were identified in the current evidence sample; "
                    "absence of evidence does not imply absence of risk."
                ),
            )
        return tuple(risks[:6])

    @staticmethod
    def _build_information_gaps(
        plan: ResearchPlan,
        collection: CollectionResult,
        evaluated: Sequence[EvaluatedEvidence],
        relevant: Sequence[EvaluatedEvidence],
    ) -> tuple[str, ...]:
        gaps: list[str] = []
        for status in collection.provider_statuses:
            if not status.succeeded:
                gaps.append(
                    f"Provider '{status.provider_name}' failed or was unavailable: "
                    f"{status.error_message or 'unknown error'}."
                )
        if not plan.entity.cik and plan.entity.entity_type.value == "COMPANY":
            gaps.append(
                "No SEC CIK was resolved; official US SEC EDGAR filings were not retrieved."
            )
        if plan.entity.is_ambiguous:
            gaps.extend(plan.entity.ambiguity_warnings)
        if not relevant:
            gaps.append(
                f"No relevant evidence found for '{plan.entity.resolved_name}' within the "
                f"{plan.request.lookback_days}-day window ending {plan.as_of.isoformat()}."
            )
        elif len(relevant) < 2:
            gaps.append(
                "Fewer than 2 relevant sources were available; cross-verification is limited."
            )
        unrelated_count = len(evaluated) - len(relevant)
        if unrelated_count > 0:
            gaps.append(
                f"{unrelated_count} retrieved item(s) were filtered as unrelated to the research subject."
            )
        unverified_pub_count = sum(1 for e in relevant if e.published_at is None)
        if unverified_pub_count > 0:
            gaps.append(
                f"{unverified_pub_count} relevant source(s) lacked a verified publisher "
                "publication timestamp (only aggregator observation time available)."
            )
        seen_anomaly_ids: set[str] = set()
        for ev in relevant:
            if (
                ev.published_at is not None
                and ev.observed_at is not None
                and ev.observed_at < ev.published_at
                and ev.item_id not in seen_anomaly_ids
            ):
                seen_anomaly_ids.add(ev.item_id)
                gaps.append(
                    f"Provenance anomaly for '{ev.title}' ({ev.item_id}): "
                    f"observation timestamp ({ev.observed_at.isoformat()}) precedes "
                    f"reported publication timestamp ({ev.published_at.isoformat()}); "
                    "both timestamps preserved unchanged."
                )
        return tuple(gaps)

    @staticmethod
    def _build_interpretations(
        plan: ResearchPlan,
        independent: Sequence[EvaluatedEvidence],
        impact: ImpactAssessment,
        sentiment: SentimentAssessment,
    ) -> tuple[str, ...]:
        if not independent:
            return (
                (
                    f"Insufficient independent evidence exists for '{plan.entity.resolved_name}' "
                    "to support an analytical interpretation."
                ),
            )
        return (
            (
                f"[INTERPRETATION] Across {len(independent)} independent relevant source(s), "
                f"evidence points to {impact.direction.value} directional conditions "
                f"(magnitude={impact.magnitude.value}, duration={impact.duration.value}, "
                f"sentiment={sentiment.stance.value}, confidence={impact.confidence:.2f})."
            ),
        )

    @staticmethod
    def _build_executive_summary(
        plan: ResearchPlan,
        independent: Sequence[EvaluatedEvidence],
        impact: ImpactAssessment,
        sentiment: SentimentAssessment,
        gaps: Sequence[str],
    ) -> str:
        if plan.entity.is_ambiguous:
            return (
                f"Entity resolution for '{plan.request.subject}' is ambiguous across "
                f"{len(plan.entity.candidates)} candidates. No definitive conclusion is drawn "
                "until the target entity is disambiguated."
            )
        if not independent:
            return (
                f"Insufficient relevant evidence was collected for '{plan.entity.resolved_name}' "
                f"as of {plan.as_of.isoformat()} (confidence: {impact.confidence:.2f}). "
                "See Information Gaps for provider or coverage limitations."
            )
        gap_note = f" {len(gaps)} information gap(s) noted." if gaps else ""
        return (
            f"Based on {len(independent)} independent relevant source(s) as of "
            f"{plan.as_of.isoformat()}, the evidence for {plan.entity.resolved_name} indicates "
            f"{impact.direction.value} impact ({impact.magnitude.value} magnitude, "
            f"{impact.duration.value} horizon) and {sentiment.stance.value} sentiment "
            f"(confidence: {impact.confidence:.2f}).{gap_note}"
        )


def render_markdown(report: ResearchReport) -> str:
    """Render a ResearchReport into a structured Markdown document covering sections A-K."""
    lines: list[str] = [f"# Market Intelligence Report: {report.subject}", ""]

    # A. Research Overview
    lines.extend(["## A. Research Overview", ""])
    lines.append(f"- **Research Subject:** {report.subject}")
    if report.entity:
        lines.append(
            f"- **Entity Identification:** {report.entity.resolved_name} "
            f"({report.entity.entity_type.value}, "
            f"ID: `{report.entity.canonical_id or 'UNRESOLVED'}`, "
            f"confidence: {report.entity.confidence:.2f})"
        )
        if report.entity.is_ambiguous:
            lines.append("- **Ambiguity Warning:** YES — multiple distinct candidates matched.")
    lines.append(
        f"- **Research Question:** {report.research_question or 'General intelligence assessment'}"
    )
    lines.append(f"- **Research Timestamp (UTC):** {report.generated_at.isoformat()}")
    lines.append(
        f"- **Research Period:** {report.research_period_days} day(s) ending {report.generated_at.isoformat()}"
    )
    lines.append(
        f"- **Evidence Coverage:** {len(report.sources)} total item(s), {len(report.facts)} relevant claim(s)"
    )
    lines.append("")

    # B. Executive Summary
    lines.extend(
        ["## B. Executive Summary", "", report.executive_summary or report.assessment.rationale, ""]
    )

    # C. Key Findings
    lines.extend(["## C. Key Findings", ""])
    if report.findings:
        for idx, f in enumerate(report.findings, 1):
            cites = ", ".join(
                f"[{c.publisher}]({c.url})" if c.url else c.publisher for c in f.citations
            )
            lines.append(
                f"{idx}. **[{f.classification.value}]** {f.description} "
                f"(Impact: {f.impact_direction.value}/{f.impact_magnitude.value}, "
                f"Confidence: {f.confidence:.2f}; Sources: {cites})"
            )
    else:
        lines.append("No key findings could be established from the available evidence.")
    lines.append("")

    # D. Company / Industry Context
    lines.extend(["## D. Company / Industry Context", ""])
    for item in report.context or ("No additional context established.",):
        lines.append(f"- {item}")
    lines.append("")

    # E. Competitor and Relationship Analysis
    lines.extend(["## E. Competitor and Relationship Analysis", ""])
    if report.relationships:
        for rel in report.relationships:
            obs = rel.observed_at.date().isoformat() if rel.observed_at else "N/A"
            lines.append(
                f"- **{rel.source_entity} —[{rel.relationship_type.value}, {rel.status.value}]→ "
                f"{rel.target_entity}** (confidence: {rel.confidence:.2f}, observed: {obs})"
            )
            if rel.conflicting_evidence:
                lines.append(f"  - *Conflicting evidence:* {'; '.join(rel.conflicting_evidence)}")
    else:
        lines.append("No evidence-backed relationships were identified in the collected sources.")
    lines.append("")

    # F. Recent Developments
    lines.extend(["## F. Recent Developments", ""])
    if report.recent_developments:
        for dev in report.recent_developments:
            if dev.published_at is not None and dev.observed_at is not None:
                ts_label = (
                    f"Published: `{dev.published_at.isoformat()}` "
                    f"(Observed: `{dev.observed_at.isoformat()}`)"
                )
            elif dev.published_at is not None:
                ts_label = f"Published: `{dev.published_at.isoformat()}`"
            elif dev.observed_at is not None:
                ts_label = f"Observed (publication date unknown): `{dev.observed_at.isoformat()}`"
            else:
                ts_label = f"Date unknown (Retrieved: `{dev.retrieved_at.isoformat()}`)"
            lines.append(
                f"- {ts_label} | **{dev.original_publisher}** "
                f"({dev.credibility_tier.value}): {dev.title}"
            )
    else:
        lines.append("No recent relevant developments found.")
    lines.append("")

    # G. Opportunities
    lines.extend(["## G. Opportunities", ""])
    for opp in report.opportunities or ("None identified.",):
        lines.append(f"- {opp}")
    lines.append("")

    # H. Risks and Threats
    lines.extend(["## H. Risks and Threats", ""])
    for risk in report.key_risks:
        lines.append(f"- {risk}")
    lines.append("")

    # I. Sentiment and Impact
    lines.extend(["## I. Sentiment and Impact", ""])
    if report.impact_assessment:
        imp = report.impact_assessment
        lines.append(f"- **Direction:** {imp.direction.value}")
        lines.append(f"- **Potential Magnitude:** {imp.magnitude.value}")
        lines.append(f"- **Relevance:** {imp.relevance.value}")
        lines.append(f"- **Expected Duration:** {imp.duration.value}")
        lines.append(f"- **Confidence:** {imp.confidence:.2f}")
    lines.append(
        f"- **Sentiment Stance:** {report.assessment.stance.value} (score: {report.assessment.score:+.2f})"
    )
    lines.append(f"- **Limitations:** {'; '.join(report.limitations)}")
    lines.append("")

    # J. Information Gaps
    lines.extend(["## J. Information Gaps", ""])
    if report.information_gaps:
        for gap in report.information_gaps:
            lines.append(f"- {gap}")
    else:
        lines.append("- No major provider or coverage gaps detected.")
    lines.append("")

    # K. Sources
    lines.extend(["## K. Sources", ""])
    if report.sources:
        for src in report.sources:
            url_str = src.canonical_url or "N/A"
            pub_str = src.published_at.isoformat() if src.published_at is not None else "Unknown"
            obs_part = (
                f" | Observed: `{src.observed_at.isoformat()}`"
                if src.observed_at is not None
                else ""
            )
            lines.append(
                f"- **{src.title}** | Publisher: {src.publisher} | URL: {url_str} | "
                f"Published: `{pub_str}`{obs_part} | "
                f"Retrieved: `{src.retrieved_at.isoformat()}` | "
                f"Credibility: `{src.credibility_tier.value}` | "
                f"Relevance: `{src.relevance_level.value}` | "
                f"Strength: `{src.evidence_strength.value}`"
            )
    else:
        lines.append("No sources collected.")
    lines.append("")
    return "\n".join(lines)
