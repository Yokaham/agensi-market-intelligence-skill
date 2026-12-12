"""Evidence-first domain models for Market Intelligence Analyst."""

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


class CredibilityTier(str, Enum):
    """Source reliability classification."""

    PRIMARY_FILING_OR_POLICY = "PRIMARY_FILING_OR_POLICY"
    MAJOR_FINANCIAL_WIRE = "MAJOR_FINANCIAL_WIRE"
    INDUSTRY_TRADE_PRESS = "INDUSTRY_TRADE_PRESS"
    AGGREGATOR_OR_DISCOVERY = "AGGREGATOR_OR_DISCOVERY"
    UNVERIFIED_BLOG_OR_SOCIAL = "UNVERIFIED_BLOG_OR_SOCIAL"


class ContentScope(str, Enum):
    """Scope of substantive content retrieved for an evidence item."""

    METADATA_ONLY = "METADATA_ONLY"
    EXCERPT = "EXCERPT"
    FULL_TEXT = "FULL_TEXT"


class MetadataClaimSupport(str, Enum):
    """Whether a metadata-only record directly supports a specific claim."""

    METADATA_FACT_SUPPORTED = "METADATA_FACT_SUPPORTED"
    REQUIRES_DOCUMENT_CONTENT = "REQUIRES_DOCUMENT_CONTENT"
    UNMATCHED = "UNMATCHED"


class SentimentStance(str, Enum):
    """Qualitative assessment stance."""

    FAVORABLE = "FAVORABLE"
    UNFAVORABLE = "UNFAVORABLE"
    MIXED = "MIXED"
    UNCERTAIN = "UNCERTAIN"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() != UTC.utcoffset(dt):
        raise ValueError("Timestamp must be timezone-aware UTC")
    return dt


class SourceCitation(BaseModel, frozen=True):
    """Immutable citation for a primary or secondary source."""

    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    url: str = ""
    published_at: datetime | None = None
    observed_at: datetime | None = None
    accepted_at: datetime | None = None
    credibility_tier: CredibilityTier = CredibilityTier.MAJOR_FINANCIAL_WIRE
    content_scope: ContentScope = ContentScope.EXCERPT
    accession_number: str | None = None
    report_period: str | None = None
    filing_items: tuple[str, ...] = ()

    @field_validator("published_at", "observed_at", "accepted_at")
    @classmethod
    def validate_utc(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class FactualClaim(BaseModel, frozen=True):
    """Observed factual statement strictly separated from interpretation."""

    statement: str = Field(min_length=1)
    category: str = Field(min_length=1)
    citation: SourceCitation
    relevance_score: float = Field(ge=0.0, le=1.0)
    polarity: float = Field(ge=-1.0, le=1.0)


class SentimentAssessment(BaseModel, frozen=True):
    """Evidence-weighted sentiment & favorability assessment with uncertainty."""

    stance: SentimentStance
    score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class ResearchReport(BaseModel, frozen=True):
    """Structured research deliverable separating facts, risks, and limitations."""

    subject: str = Field(min_length=1)
    generated_at: datetime
    facts: tuple[FactualClaim, ...]
    assessment: SentimentAssessment
    interpretations: tuple[str, ...]
    key_risks: tuple[str, ...]
    limitations: tuple[str, ...]
    research_question: str = ""
    research_period_days: int = 30
    entity: "EntityResolution | None" = None
    executive_summary: str = ""
    findings: "tuple[ResearchFinding, ...]" = ()
    context: tuple[str, ...] = ()
    relationships: "tuple[EntityRelationship, ...]" = ()
    recent_developments: "tuple[EvaluatedEvidence, ...]" = ()
    opportunities: tuple[str, ...] = ()
    impact_assessment: "ImpactAssessment | None" = None
    information_gaps: tuple[str, ...] = ()
    provider_statuses: "tuple[ProviderStatus, ...]" = ()
    sources: "tuple[SourceRecord, ...]" = ()

    @field_validator("generated_at")
    @classmethod
    def validate_utc(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def validate_citation_integrity(self) -> "ResearchReport":
        if not self.findings and not self.relationships:
            return self
        source_by_id = {s.source_id: s for s in self.sources}
        for finding in self.findings:
            if not finding.citations:
                raise ValueError(
                    f"Citation integrity violation: finding '{finding.description[:40]}' has no citations."
                )
            for cite in finding.citations:
                rec = source_by_id.get(cite.source_id)
                if rec is None:
                    raise ValueError(
                        f"Citation integrity violation: finding citation '{cite.source_id}' "
                        "not found in collected sources."
                    )
                if cite.url and rec.canonical_url and cite.url != rec.canonical_url:
                    raise ValueError(
                        f"Citation integrity violation: URL '{cite.url}' does not match "
                        f"collected source '{rec.canonical_url}'."
                    )
        for rel in self.relationships:
            for cite in rel.citations:
                rec = source_by_id.get(cite.source_id)
                if rec is None:
                    raise ValueError(
                        f"Citation integrity violation: relationship citation '{cite.source_id}' "
                        "not found in collected sources."
                    )
        return self


class EntityType(str, Enum):
    """Supported research subject classifications."""

    COMPANY = "COMPANY"
    INDUSTRY = "INDUSTRY"
    SECTOR = "SECTOR"
    CRYPTOCURRENCY = "CRYPTOCURRENCY"
    MACRO_POLICY = "MACRO_POLICY"
    REGULATOR = "REGULATOR"
    COMMODITY = "COMMODITY"
    INDEX = "INDEX"
    UNKNOWN = "UNKNOWN"


class EntityCandidate(BaseModel, frozen=True):
    """Candidate entity metadata from knowledge registry or heuristics."""

    canonical_name: str = Field(min_length=1)
    entity_type: EntityType
    canonical_id: str = ""
    cik: str | None = None
    tickers: tuple[str, ...] = ()
    exchange: str | None = None
    country: str | None = None
    sector: str | None = None
    industry: str | None = None
    aliases: tuple[str, ...] = ()
    competitors: tuple[str, ...] = ()
    regulators: tuple[str, ...] = ()


class EntityResolution(BaseModel, frozen=True):
    """Resolved research subject with confidence and explicit ambiguity warnings."""

    query_name: str = Field(min_length=1)
    resolved_name: str = Field(min_length=1)
    canonical_id: str = ""
    entity_type: EntityType = EntityType.UNKNOWN
    country: str | None = None
    sector: str | None = None
    industry: str | None = None
    aliases: tuple[str, ...] = ()
    tickers: tuple[str, ...] = ()
    cik: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_ambiguous: bool = False
    ambiguity_warnings: tuple[str, ...] = ()
    candidates: tuple[EntityCandidate, ...] = ()


class EvidenceStrength(str, Enum):
    """Evidentiary strength classification."""

    DIRECT_FACT = "DIRECT_FACT"
    REPORTED_CLAIM = "REPORTED_CLAIM"
    SECONDARY_INTERPRETATION = "SECONDARY_INTERPRETATION"
    SPECULATION = "SPECULATION"


class RelevanceLevel(str, Enum):
    """Relevance of an evidence item to the researched subject."""

    DIRECT = "DIRECT"
    INDUSTRY = "INDUSTRY"
    INDIRECT = "INDIRECT"
    UNRELATED = "UNRELATED"


class IndependenceStatus(str, Enum):
    """Whether an evidence item is original or syndicated/duplicated."""

    ORIGINAL = "ORIGINAL"
    SYNDICATED = "SYNDICATED"
    DUPLICATE_CLUSTER = "DUPLICATE_CLUSTER"


class FindingClassification(str, Enum):
    """Classification of a key finding in the research report."""

    FACT = "FACT"
    REPORTED_CLAIM = "REPORTED_CLAIM"
    INTERPRETATION = "INTERPRETATION"


class RelationshipType(str, Enum):
    """Structured relationship types around a research subject."""

    COMPETITOR = "COMPETITOR"
    SUPPLIER = "SUPPLIER"
    CUSTOMER = "CUSTOMER"
    PARENT_COMPANY = "PARENT_COMPANY"
    SUBSIDIARY = "SUBSIDIARY"
    REGULATOR = "REGULATOR"
    GOVERNMENT_POLICY = "GOVERNMENT_POLICY"
    INDUSTRY_TREND = "INDUSTRY_TREND"


class RelationshipStatus(str, Enum):
    """Epistemic status of a relationship."""

    CONFIRMED = "CONFIRMED"
    REPORTED = "REPORTED"
    INFERRED = "INFERRED"


class ImpactDirection(str, Enum):
    """Direction of potential impact."""

    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class ImpactMagnitude(str, Enum):
    """Potential magnitude of impact."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INDETERMINATE = "INDETERMINATE"


class ImpactDuration(str, Enum):
    """Expected duration of impact."""

    SHORT_TERM = "SHORT_TERM"
    MEDIUM_TERM = "MEDIUM_TERM"
    LONG_TERM = "LONG_TERM"
    UNKNOWN = "UNKNOWN"


class EvaluatedEvidence(BaseModel, frozen=True):
    """Evidence item enriched with multi-dimensional evaluation metadata."""

    item_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = ""
    publisher: str = Field(min_length=1)
    original_publisher: str = Field(min_length=1)
    source_provider: str = Field(min_length=1)
    canonical_url: str = ""
    category: str = Field(min_length=1)
    published_at: datetime | None = None
    observed_at: datetime | None = None
    accepted_at: datetime | None = None
    retrieved_at: datetime
    document_retrieved_at: datetime | None = None
    age_days: float | None = Field(default=None, ge=0.0)
    credibility_tier: CredibilityTier
    content_scope: ContentScope = ContentScope.EXCERPT
    accession_number: str | None = None
    report_period: str | None = None
    filing_items: tuple[str, ...] = ()
    extracted_sections: tuple[tuple[str, str], ...] = ()
    excerpt_truncated: bool = False
    retrieval_failure_reason: str | None = None
    metadata_fact_supported: bool = False
    relevance_level: RelevanceLevel
    relevance_score: float = Field(ge=0.0, le=1.0)
    evidence_strength: EvidenceStrength
    independence_status: IndependenceStatus
    cluster_id: str = Field(min_length=1)
    polarity: float = Field(ge=-1.0, le=1.0)
    entities: tuple[str, ...] = ()
    effective_weight: float = Field(ge=0.0, le=1.0)

    @field_validator("retrieved_at")
    @classmethod
    def validate_utc(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @field_validator("published_at", "observed_at", "accepted_at", "document_retrieved_at")
    @classmethod
    def validate_optional_utc(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class EntityRelationship(BaseModel, frozen=True):
    """Evidence-backed relationship between two entities or concepts."""

    source_entity: str = Field(min_length=1)
    relationship_type: RelationshipType
    target_entity: str = Field(min_length=1)
    status: RelationshipStatus
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: tuple[str, ...]
    citations: tuple[SourceCitation, ...]
    observed_at: datetime | None = None
    conflicting_evidence: tuple[str, ...] = ()

    @field_validator("observed_at")
    @classmethod
    def validate_observed_utc(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class ImpactAssessment(BaseModel, frozen=True):
    """Structured impact and sentiment assessment with counterevidence."""

    direction: ImpactDirection
    magnitude: ImpactMagnitude
    relevance: RelevanceLevel
    duration: ImpactDuration
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: tuple[str, ...]
    counterevidence: tuple[str, ...]
    limitations: tuple[str, ...]


class ResearchFinding(BaseModel, frozen=True):
    """Individual report finding with explicit epistemic classification."""

    description: str = Field(min_length=1)
    classification: FindingClassification
    citations: tuple[SourceCitation, ...]
    impact_direction: ImpactDirection
    impact_magnitude: ImpactMagnitude
    confidence: float = Field(ge=0.0, le=1.0)


class ProviderStatus(BaseModel, frozen=True):
    """Execution status of a single evidence provider during collection."""

    provider_name: str = Field(min_length=1)
    succeeded: bool
    item_count: int = Field(ge=0)
    error_message: str | None = None
    duration_ms: float = Field(ge=0.0, default=0.0)
    queries_executed: int = Field(ge=0, default=0)


class SourceRecord(BaseModel, frozen=True):
    """Complete source entry for the report bibliography."""

    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    canonical_url: str = ""
    published_at: datetime | None = None
    observed_at: datetime | None = None
    accepted_at: datetime | None = None
    retrieved_at: datetime
    document_retrieved_at: datetime | None = None
    credibility_tier: CredibilityTier
    content_scope: ContentScope = ContentScope.EXCERPT
    accession_number: str | None = None
    report_period: str | None = None
    filing_items: tuple[str, ...] = ()
    extracted_sections: tuple[tuple[str, str], ...] = ()
    excerpt_truncated: bool = False
    retrieval_failure_reason: str | None = None
    metadata_fact_supported: bool = False
    relevance_level: RelevanceLevel
    source_provider: str = Field(min_length=1)
    evidence_strength: EvidenceStrength

    @field_validator("retrieved_at")
    @classmethod
    def validate_utc(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @field_validator("published_at", "observed_at", "accepted_at", "document_retrieved_at")
    @classmethod
    def validate_optional_utc(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class ResearchRequest(BaseModel, frozen=True):
    """Input specification for a Market Intelligence research investigation."""

    subject: str = Field(min_length=1)
    question: str = "Provide an evidence-based market intelligence assessment."
    as_of: datetime | None = None
    lookback_days: int = Field(default=30, ge=1, le=3650)
    limit_per_provider: int = Field(default=20, ge=1, le=100)
    include_competitors: bool = True
    include_policy: bool = True
    extra: dict[str, str] = Field(default_factory=dict)

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("ResearchRequest.subject cannot be empty")
        return cleaned

    @field_validator("as_of")
    @classmethod
    def validate_as_of_utc(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None
