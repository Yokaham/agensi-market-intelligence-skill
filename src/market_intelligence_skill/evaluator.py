"""Evidence normalization and multi-dimensional evaluation."""

import hashlib
import html
import re
from collections.abc import Sequence

from market_intelligence_skill.collector import CollectedEvidence
from market_intelligence_skill.models import (
    CredibilityTier,
    EntityResolution,
    EvaluatedEvidence,
    EvidenceStrength,
    IndependenceStatus,
    RelevanceLevel,
)
from market_intelligence_skill.planner import ResearchPlan

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9]+")

_CREDIBILITY_WEIGHTS: dict[CredibilityTier, float] = {
    CredibilityTier.PRIMARY_FILING_OR_POLICY: 1.0,
    CredibilityTier.MAJOR_FINANCIAL_WIRE: 0.85,
    CredibilityTier.INDUSTRY_TRADE_PRESS: 0.70,
    CredibilityTier.AGGREGATOR_OR_DISCOVERY: 0.50,
    CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL: 0.35,
}

_STRENGTH_WEIGHTS: dict[EvidenceStrength, float] = {
    EvidenceStrength.DIRECT_FACT: 1.0,
    EvidenceStrength.REPORTED_CLAIM: 0.75,
    EvidenceStrength.SECONDARY_INTERPRETATION: 0.55,
    EvidenceStrength.SPECULATION: 0.25,
}

_POSITIVE_TERMS: tuple[str, ...] = (
    "beats",
    "beat",
    "growth",
    "surge",
    "surged",
    "record revenue",
    "strong demand",
    "expansion",
    "partnership",
    "approved",
    "approval",
    "upgrade",
    "profit",
    "outperform",
    "gain",
    "gains",
    "stimulus",
    "subsidy",
    "breakthrough",
    "raised guidance",
)

_NEGATIVE_TERMS: tuple[str, ...] = (
    "decline",
    "declined",
    "drop",
    "dropped",
    "slump",
    "loss",
    "losses",
    "lawsuit",
    "antitrust",
    "ban",
    "export restriction",
    "export control",
    "tariff",
    "sanction",
    "investigation",
    "probe",
    "fine",
    "shortage",
    "delay",
    "downgrade",
    "missed",
    "warning",
    "risk",
    "layoff",
    "layoffs",
    "recall",
    "slowdown",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)


def _clean_text(raw: str) -> str:
    unescaped = html.unescape(raw)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    return " ".join(stripped.split())


def _title_tokens(title: str) -> frozenset[str]:
    # Strip trailing publisher suffixes like " - Reuters" or " | Yahoo Finance"
    base = re.split(r"\s+[-|–—]\s+", title, maxsplit=1)[0]
    tokens = {t for t in _WORD_RE.findall(base.casefold()) if t not in _STOPWORDS and len(t) > 1}
    return frozenset(tokens)


def _estimate_polarity(text: str, existing: float) -> float:
    if existing != 0.0:
        return max(-1.0, min(1.0, existing))
    lower = text.casefold()
    pos = sum(1 for term in _POSITIVE_TERMS if term in lower)
    neg = sum(1 for term in _NEGATIVE_TERMS if term in lower)
    if pos == 0 and neg == 0:
        return 0.0
    raw = (pos - neg) / max(2, pos + neg)
    return round(max(-1.0, min(1.0, raw)), 3)


class EvidenceNormalizer:
    """Cleans raw collected evidence without altering provenance or credibility."""

    def normalize(self, collected: Sequence[CollectedEvidence]) -> list[CollectedEvidence]:
        normalized: list[CollectedEvidence] = []
        for entry in collected:
            item = entry.item
            clean_title = _clean_text(item.title)
            clean_summary = _clean_text(item.summary)
            if not clean_title:
                continue
            pol = _estimate_polarity(f"{clean_title} {clean_summary}", item.polarity)
            updated = type(item)(
                canonical_url=item.canonical_url.strip(),
                title=clean_title,
                summary=clean_summary,
                publisher=item.publisher.strip() or entry.source_provider,
                category=item.category.strip() or "general",
                published_at=item.published_at,
                observed_at=item.observed_at,
                retrieved_at=item.retrieved_at,
                credibility_tier=item.credibility_tier,
                entities=item.entities,
                relevance_score=item.relevance_score,
                polarity=pol,
            )
            normalized.append(
                CollectedEvidence(item=updated, source_provider=entry.source_provider)
            )
        return normalized


class EvidenceEvaluator:
    """Evaluates evidence across credibility, relevance, recency, strength, and independence."""

    def __init__(
        self,
        *,
        credibility_weights: dict[CredibilityTier, float] | None = None,
        syndication_weight_factor: float = 0.15,
    ) -> None:
        self._credibility_weights: dict[CredibilityTier, float] = (
            dict(credibility_weights)
            if credibility_weights is not None
            else dict(_CREDIBILITY_WEIGHTS)
        )
        self._syndication_weight_factor = max(0.0, min(1.0, syndication_weight_factor))

    def evaluate(
        self,
        collected: Sequence[CollectedEvidence],
        plan: ResearchPlan,
    ) -> tuple[EvaluatedEvidence, ...]:
        eligible = [
            e
            for e in collected
            if not (
                (e.item.published_at is not None and e.item.published_at > plan.as_of)
                or (e.item.observed_at is not None and e.item.observed_at > plan.as_of)
            )
        ]
        if not eligible:
            return ()

        # Build title clusters to detect syndicated / duplicated stories
        clusters: list[tuple[str, frozenset[str]]] = []
        item_clusters: list[str] = []

        # Sort oldest-first briefly for cluster anchoring (earliest or highest credibility is original)
        ordered = sorted(
            eligible,
            key=lambda e: (
                -self._credibility_weights[e.item.credibility_tier],
                e.item.timeline_timestamp,
            ),
        )
        cluster_primary_id: dict[str, str] = {}

        for entry in ordered:
            tokens = _title_tokens(entry.item.title)
            matched_cid: str | None = None
            if tokens:
                for cid, ctokens in clusters:
                    union = len(tokens | ctokens)
                    if union > 0 and (len(tokens & ctokens) / union) >= 0.65:
                        matched_cid = cid
                        break
            if matched_cid is None:
                sig = " ".join(sorted(tokens)) or entry.item.title.casefold()
                matched_cid = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
                clusters.append((matched_cid, tokens))
                cluster_primary_id[matched_cid] = entry.item.dedup_key
            item_clusters.append(matched_cid)

        evaluated: list[EvaluatedEvidence] = []
        for entry, cid in zip(ordered, item_clusters, strict=True):
            item = entry.item
            if item.published_at is not None:
                pub_age = round(
                    max(0.0, (plan.as_of - item.published_at).total_seconds() / 86400.0), 2
                )
                age_days: float | None = pub_age
                recency_factor = max(
                    0.35, 1.0 - (pub_age / max(30, plan.request.lookback_days * 2))
                )
            else:
                # Publication time is unknown: do not report observation age as publication age,
                # and cap recency boost so newly indexed old articles are not treated as breaking news.
                age_days = None
                if item.observed_at is not None:
                    obs_age = max(0.0, (plan.as_of - item.observed_at).total_seconds() / 86400.0)
                    recency_factor = min(
                        0.60,
                        max(0.35, 1.0 - (obs_age / max(30, plan.request.lookback_days * 2))),
                    )
                else:
                    recency_factor = 0.50

            rel_level, rel_score = self._assess_relevance(
                title=item.title,
                summary=item.summary,
                category=item.category,
                entity=plan.entity,
                competitors=plan.competitor_names,
                regulators=plan.regulator_names,
            )
            strength = self._assess_strength(
                title=item.title,
                summary=item.summary,
                tier=item.credibility_tier,
                category=item.category,
            )

            is_primary_in_cluster = cluster_primary_id[cid] == item.dedup_key
            if is_primary_in_cluster:
                indep = IndependenceStatus.ORIGINAL
                indep_factor = 1.0
            elif entry.source_provider in ("yahoo_finance_rss", "gdelt_doc_2"):
                indep = IndependenceStatus.SYNDICATED
                indep_factor = self._syndication_weight_factor
            else:
                indep = IndependenceStatus.DUPLICATE_CLUSTER
                indep_factor = self._syndication_weight_factor

            effective_weight = round(
                min(
                    1.0,
                    self._credibility_weights[item.credibility_tier]
                    * _STRENGTH_WEIGHTS[strength]
                    * max(0.05, rel_score)
                    * recency_factor
                    * indep_factor,
                ),
                4,
            )

            evaluated.append(
                EvaluatedEvidence(
                    item_id=item.dedup_key,
                    title=item.title,
                    summary=item.summary,
                    publisher=item.publisher,
                    original_publisher=item.publisher,
                    source_provider=entry.source_provider,
                    canonical_url=item.canonical_url,
                    category=item.category,
                    published_at=item.published_at,
                    observed_at=item.observed_at,
                    retrieved_at=item.retrieved_at,
                    age_days=age_days,
                    credibility_tier=item.credibility_tier,
                    relevance_level=rel_level,
                    relevance_score=round(rel_score, 3),
                    evidence_strength=strength,
                    independence_status=indep,
                    cluster_id=cid,
                    polarity=item.polarity,
                    entities=item.entities,
                    effective_weight=effective_weight,
                )
            )

        return tuple(
            sorted(
                evaluated,
                key=lambda e: e.published_at or e.observed_at or e.retrieved_at,
                reverse=True,
            )
        )

    @staticmethod
    def _assess_relevance(
        *,
        title: str,
        summary: str,
        category: str,
        entity: EntityResolution,
        competitors: Sequence[str],
        regulators: Sequence[str],
    ) -> tuple[RelevanceLevel, float]:
        text = f"{title} {summary}".casefold()

        direct_terms = [entity.query_name, entity.resolved_name, *entity.tickers, *entity.aliases]
        for term in direct_terms:
            t = term.strip().casefold()
            if not t:
                continue
            if len(t) <= 4:
                if re.search(rf"\b{re.escape(t)}\b", text):
                    return RelevanceLevel.DIRECT, 0.95
            elif t in text:
                return RelevanceLevel.DIRECT, 0.95

        industry_terms: list[str] = [*competitors]
        if entity.industry:
            industry_terms.append(entity.industry)
        if entity.sector:
            industry_terms.append(entity.sector)
        for term in industry_terms:
            if term.strip() and term.strip().casefold() in text:
                return RelevanceLevel.INDUSTRY, 0.72

        macro_terms = [
            *regulators,
            "fomc",
            "federal reserve",
            "interest rate",
            "monetary policy",
            "inflation",
            "export control",
            "tariff",
            "regulation",
        ]
        if category in ("macroeconomic", "policy_and_macro", "regulatory_policy") and any(
            m.casefold() in text for m in macro_terms
        ):
            return RelevanceLevel.INDIRECT, 0.48

        return RelevanceLevel.UNRELATED, 0.10

    @staticmethod
    def _assess_strength(
        *,
        title: str,
        summary: str,
        tier: CredibilityTier,
        category: str,
    ) -> EvidenceStrength:
        if tier == CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL:
            return EvidenceStrength.SPECULATION

        text = f"{title} {summary}".casefold()
        if any(w in text for w in ("rumor", "rumour", "speculation", "unconfirmed", "blog")):
            return EvidenceStrength.SPECULATION

        if any(
            w in text
            for w in (
                "analyst",
                "analysts",
                "predicts",
                "forecast",
                "estimates",
                "price target",
                "opinion",
                "commentary",
                "outlook",
            )
        ):
            return EvidenceStrength.SECONDARY_INTERPRETATION

        if tier == CredibilityTier.PRIMARY_FILING_OR_POLICY or category == "company_filing":
            return EvidenceStrength.DIRECT_FACT

        if any(
            w in text for w in ("reportedly", "sources say", "according to", "allegedly", "claims")
        ):
            return EvidenceStrength.REPORTED_CLAIM

        if any(
            w in text for w in ("announced", "filed", "issued", "approved", "enacted", "reported q")
        ):
            return EvidenceStrength.DIRECT_FACT

        return EvidenceStrength.REPORTED_CLAIM


def is_sufficient_evidence(items: Sequence[EvaluatedEvidence], *, min_independent: int = 2) -> bool:
    """Return True if there are enough relevant, independent evidence items."""
    relevant_independent = [
        e
        for e in items
        if e.relevance_level != RelevanceLevel.UNRELATED
        and e.independence_status == IndependenceStatus.ORIGINAL
    ]
    return len(relevant_independent) >= min_independent
