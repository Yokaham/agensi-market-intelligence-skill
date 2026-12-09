"""Evidence-first domain models for Market Intelligence Analyst."""

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class CredibilityTier(str, Enum):
    """Source reliability classification."""

    PRIMARY_FILING_OR_POLICY = "PRIMARY_FILING_OR_POLICY"
    MAJOR_FINANCIAL_WIRE = "MAJOR_FINANCIAL_WIRE"
    INDUSTRY_TRADE_PRESS = "INDUSTRY_TRADE_PRESS"
    AGGREGATOR_OR_DISCOVERY = "AGGREGATOR_OR_DISCOVERY"
    UNVERIFIED_BLOG_OR_SOCIAL = "UNVERIFIED_BLOG_OR_SOCIAL"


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
    published_at: datetime
    credibility_tier: CredibilityTier = CredibilityTier.MAJOR_FINANCIAL_WIRE

    @field_validator("published_at")
    @classmethod
    def validate_utc(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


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

    @field_validator("generated_at")
    @classmethod
    def validate_utc(cls, v: datetime) -> datetime:
        return _ensure_utc(v)
