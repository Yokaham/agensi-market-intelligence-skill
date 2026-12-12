"""Evidence-backed relationship extraction and classification."""

import re
from collections import defaultdict
from collections.abc import Sequence

from market_intelligence_skill.models import (
    CredibilityTier,
    EntityRelationship,
    EntityResolution,
    EvaluatedEvidence,
    EvidenceStrength,
    RelationshipStatus,
    RelationshipType,
    RelevanceLevel,
    SourceCitation,
)

_RELATIONSHIP_PATTERNS: tuple[tuple[RelationshipType, re.Pattern[str]], ...] = (
    (
        RelationshipType.COMPETITOR,
        re.compile(
            r"\b(?:competitor|competitors|rival|rivals|competes?\s+with|market\s+share\s+battle)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RelationshipType.SUPPLIER,
        re.compile(
            r"\b(?:supplier|suppliers|supplies|supply\s+chain|foundry\s+partner|sourced\s+from)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RelationshipType.CUSTOMER,
        re.compile(
            r"\b(?:customer|customers|buyer|buyers|procured\s+by|purchased\s+by|client)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RelationshipType.PARENT_COMPANY,
        re.compile(r"\b(?:parent\s+company|owned\s+by|acquired\s+by)\b", re.IGNORECASE),
    ),
    (
        RelationshipType.SUBSIDIARY,
        re.compile(r"\b(?:subsidiary|subsidiaries|unit\s+of|wholly\s+owned)\b", re.IGNORECASE),
    ),
    (
        RelationshipType.REGULATOR,
        re.compile(
            r"\b(?:sec|ftc|doj|fomc|federal\s+reserve|bis|antitrust\s+regulator|regulator|ministry)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RelationshipType.GOVERNMENT_POLICY,
        re.compile(
            r"\b(?:export\s+control|export\s+restriction|tariff|sanction|subsidy|chips\s+act|policy\s+rate)\b",
            re.IGNORECASE,
        ),
    ),
    (
        RelationshipType.INDUSTRY_TREND,
        re.compile(
            r"\b(?:ai\s+demand|data\s+center\s+demand|renewable\s+transition|capacity\s+expansion|semiconductor\s+cycle)\b",
            re.IGNORECASE,
        ),
    ),
)

_CONFLICT_CUE_RE = re.compile(
    r"\b(?:denied|denies|disputed|terminated|ended|dropped|not\s+a\s+supplier|no\s+longer|halted)\b",
    re.IGNORECASE,
)

_REGULATOR_ACTION_RE = re.compile(
    r"\b(?:investigat|review|fined|sued|antitrust|enforcement|export\s+control|export\s+restriction|regulated\s+by|regulator|filing|form\s+10-[kq]|form\s+8-k)\b",
    re.IGNORECASE,
)

_REGULATOR_ENTITIES: frozenset[str] = frozenset(
    {
        "Federal Reserve",
        "SEC",
        "DOJ",
        "FTC",
        "US Department of Commerce",
        "European Commission",
    }
)

_KNOWN_ENTITIES: tuple[str, ...] = (
    "AMD",
    "Intel",
    "TSMC",
    "Samsung",
    "Broadcom",
    "Microsoft",
    "Alphabet",
    "Google",
    "Amazon",
    "Apple",
    "Meta",
    "NVIDIA",
    "Federal Reserve",
    "SEC",
    "DOJ",
    "FTC",
    "US Department of Commerce",
    "European Commission",
)


def _to_citation(ev: EvaluatedEvidence) -> SourceCitation:
    return SourceCitation(
        source_id=ev.item_id,
        title=ev.title,
        publisher=ev.original_publisher,
        url=ev.canonical_url,
        published_at=ev.published_at,
        observed_at=ev.observed_at,
        accepted_at=ev.accepted_at,
        credibility_tier=ev.credibility_tier,
        content_scope=ev.content_scope,
        accession_number=ev.accession_number,
        report_period=ev.report_period,
        filing_items=ev.filing_items,
    )


def _format_ev_date(ev: EvaluatedEvidence) -> str:
    if ev.published_at is not None:
        return ev.published_at.date().isoformat()
    if ev.observed_at is not None:
        return f"observed {ev.observed_at.date().isoformat()}"
    return "date unknown"


class RelationshipAnalyzer:
    """Extracts evidence-backed relationships without inventing unsupported links."""

    def analyze(
        self,
        entity: EntityResolution,
        evidence: Sequence[EvaluatedEvidence],
        *,
        known_competitors: Sequence[str] = (),
        known_regulators: Sequence[str] = (),
    ) -> tuple[EntityRelationship, ...]:
        if not evidence:
            return ()

        source_name = entity.resolved_name if not entity.is_ambiguous else entity.query_name
        candidate_targets = tuple(
            dict.fromkeys([*known_competitors, *known_regulators, *_KNOWN_ENTITIES])
        )

        # Group supporting/conflicting evidence by (rel_type, target)
        grouped: dict[tuple[RelationshipType, str], list[EvaluatedEvidence]] = defaultdict(list)

        for ev in evidence:
            if ev.relevance_level == RelevanceLevel.UNRELATED:
                continue
            text = f"{ev.title}. {ev.summary}".strip()
            text_lower = text.casefold()

            matched_types = [rtype for rtype, pat in _RELATIONSHIP_PATTERNS if pat.search(text)]
            if not matched_types:
                continue

            # Find target entities mentioned in the evidence text
            mentioned_targets: list[str] = []
            for target in candidate_targets:
                if target.casefold() == source_name.casefold():
                    continue
                if target.casefold() in (a.casefold() for a in entity.aliases):
                    continue
                if re.search(rf"\b{re.escape(target.casefold())}\b", text_lower):
                    mentioned_targets.append(target)

            for rtype in matched_types:
                if rtype == RelationshipType.GOVERNMENT_POLICY:
                    target_label = self._extract_policy_target(text)
                    grouped[(rtype, target_label)].append(ev)
                elif rtype == RelationshipType.INDUSTRY_TREND:
                    target_label = self._extract_trend_target(text)
                    grouped[(rtype, target_label)].append(ev)
                elif mentioned_targets:
                    for tgt in mentioned_targets:
                        is_reg_target = tgt in _REGULATOR_ENTITIES or tgt in known_regulators
                        if rtype == RelationshipType.REGULATOR:
                            # Do not classify every government/financial body in an indirect macro
                            # article as a direct regulator of the researched company.
                            if not is_reg_target or ev.relevance_level != RelevanceLevel.DIRECT:
                                continue
                            if tgt not in known_regulators and not _REGULATOR_ACTION_RE.search(
                                text
                            ):
                                continue
                        elif is_reg_target:
                            continue
                        grouped[(rtype, tgt)].append(ev)

        relationships: list[EntityRelationship] = []
        for (rtype, target), ev_list in grouped.items():
            # Deduplicate citations
            citations = tuple({c.source_id: c for c in (_to_citation(e) for e in ev_list)}.values())
            supporting: list[str] = []
            conflicting: list[str] = []

            for e in ev_list:
                snippet = f"{e.title} ({e.original_publisher}, {_format_ev_date(e)})"
                if _CONFLICT_CUE_RE.search(f"{e.title} {e.summary}"):
                    conflicting.append(snippet)
                else:
                    supporting.append(snippet)

            if not supporting and conflicting:
                supporting = list(conflicting)

            status = self._determine_status(ev_list, rtype)
            base_conf = min(0.95, 0.35 + 0.20 * len(citations))
            if status == RelationshipStatus.CONFIRMED:
                base_conf = min(0.95, base_conf + 0.20)
            elif status == RelationshipStatus.INFERRED:
                base_conf = min(0.65, base_conf * 0.75)
            if conflicting:
                base_conf = max(0.20, base_conf - 0.25)

            latest_dt = max((e.published_at or e.observed_at or e.retrieved_at) for e in ev_list)
            relationships.append(
                EntityRelationship(
                    source_entity=source_name,
                    relationship_type=rtype,
                    target_entity=target,
                    status=status,
                    confidence=round(base_conf, 3),
                    supporting_evidence=tuple(supporting[:5]),
                    citations=citations[:5],
                    observed_at=latest_dt,
                    conflicting_evidence=tuple(conflicting[:3]),
                )
            )

        return tuple(sorted(relationships, key=lambda r: r.confidence, reverse=True))

    @staticmethod
    def _determine_status(
        ev_list: Sequence[EvaluatedEvidence], rtype: RelationshipType
    ) -> RelationshipStatus:
        has_primary = any(
            e.credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
            or e.evidence_strength == EvidenceStrength.DIRECT_FACT
            for e in ev_list
        )
        if has_primary and rtype != RelationshipType.INDUSTRY_TREND:
            return RelationshipStatus.CONFIRMED
        if rtype == RelationshipType.INDUSTRY_TREND or all(
            e.evidence_strength
            in (EvidenceStrength.SECONDARY_INTERPRETATION, EvidenceStrength.SPECULATION)
            for e in ev_list
        ):
            return RelationshipStatus.INFERRED
        return RelationshipStatus.REPORTED

    @staticmethod
    def _extract_policy_target(text: str) -> str:
        lower = text.casefold()
        if "export control" in lower or "export restriction" in lower:
            return "Export Controls & Trade Restrictions"
        if "tariff" in lower:
            return "Tariff & Trade Policy"
        if "sanction" in lower:
            return "Economic Sanctions"
        if "policy rate" in lower or "fomc" in lower or "interest rate" in lower:
            return "Monetary Policy & Interest Rates"
        if "subsidy" in lower or "chips act" in lower:
            return "Industrial Subsidies & Legislation"
        return "Government & Regulatory Policy"

    @staticmethod
    def _extract_trend_target(text: str) -> str:
        lower = text.casefold()
        if "ai demand" in lower or "data center demand" in lower:
            return "AI & Data Center Demand"
        if "renewable" in lower:
            return "Renewable Energy Transition"
        if "capacity expansion" in lower:
            return "Manufacturing Capacity Expansion"
        return "Industry Demand & Supply Trend"
