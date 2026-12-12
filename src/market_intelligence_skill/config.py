"""Typed runtime configuration loader and validation for Market Intelligence Analyst."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

from market_intelligence_skill.models import CredibilityTier

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configuration" / "default_config.yaml"


class ConfigurationError(ValueError):
    """Raised when configuration cannot be loaded or fails schema validation."""


class EvidencePolicyConfig(BaseModel, frozen=True):
    """Core evidence-first policy settings."""

    require_citations: bool = True
    require_utc_timestamps: bool = True
    separate_facts_from_interpretation: bool = True
    forbid_naive_price_extrapolation: bool = True
    max_source_age_days: int = Field(default=30, ge=1, le=3650)


class CredibilityTiersConfig(BaseModel, frozen=True):
    """Credibility weights per source tier in [0.0, 1.0]."""

    primary_filing_or_policy: float = Field(default=1.0, ge=0.0, le=1.0)
    major_financial_wire: float = Field(default=0.85, ge=0.0, le=1.0)
    industry_trade_press: float = Field(default=0.70, ge=0.0, le=1.0)
    aggregator_or_discovery: float = Field(default=0.50, ge=0.0, le=1.0)
    unverified_blog_or_social: float = Field(default=0.35, ge=0.0, le=1.0)

    def to_tier_weights(self) -> dict[CredibilityTier, float]:
        """Return mapping from CredibilityTier enum to configured float weight."""
        return {
            CredibilityTier.PRIMARY_FILING_OR_POLICY: self.primary_filing_or_policy,
            CredibilityTier.MAJOR_FINANCIAL_WIRE: self.major_financial_wire,
            CredibilityTier.INDUSTRY_TRADE_PRESS: self.industry_trade_press,
            CredibilityTier.AGGREGATOR_OR_DISCOVERY: self.aggregator_or_discovery,
            CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL: self.unverified_blog_or_social,
        }


class ConfidenceBoundsConfig(BaseModel, frozen=True):
    """Source-coverage thresholds for confidence scaling and sparsity warnings."""

    min_sources_for_high_confidence: int = Field(default=3, ge=1, le=50)
    sparse_coverage_threshold: int = Field(default=1, ge=0, le=20)


class EvaluationThresholdsConfig(BaseModel, frozen=True):
    """Thresholds governing syndication down-weighting and directional calls."""

    syndication_weight_factor: float = Field(default=0.15, ge=0.0, le=1.0)
    directional_score_threshold: float = Field(default=0.15, ge=0.0, le=1.0)


class CollectionConfig(BaseModel, frozen=True):
    """Default collection limits and timeouts."""

    provider_timeout_seconds: float = Field(default=20.0, ge=0.5, le=120.0)
    limit_per_provider: int = Field(default=20, ge=1, le=100)
    sec_user_agent: str | None = None
    sec_fetch_documents: bool = True
    sec_max_documents: int = Field(default=10, ge=0, le=20)


class SkillConfig(BaseModel, frozen=True):
    """Immutable runtime configuration for the Market Intelligence Analyst engine."""

    skill_name: str = Field(default="market-intelligence-analyst", min_length=1)
    version: str = Field(default="0.1.0", min_length=1)
    evidence_policy: EvidencePolicyConfig = Field(default_factory=EvidencePolicyConfig)
    credibility_tiers: CredibilityTiersConfig = Field(default_factory=CredibilityTiersConfig)
    confidence_bounds: ConfidenceBoundsConfig = Field(default_factory=ConfidenceBoundsConfig)
    evaluation: EvaluationThresholdsConfig = Field(default_factory=EvaluationThresholdsConfig)
    collection: CollectionConfig = Field(default_factory=CollectionConfig)


def load_config(path: str | Path | None = None) -> SkillConfig:
    """Load and validate SkillConfig from YAML.

    When *path* is ``None``, loads ``configuration/default_config.yaml`` if present,
    otherwise returns ``SkillConfig()`` defaults. When *path* is explicitly provided,
    missing or malformed files raise ``ConfigurationError``.
    """
    if path is None:
        if not _DEFAULT_CONFIG_PATH.exists():
            return SkillConfig()
        target = _DEFAULT_CONFIG_PATH
    else:
        target = Path(path)
        if not target.is_file():
            raise ConfigurationError(f"Configuration file not found: {target}")

    try:
        raw_text = target.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Failed to parse YAML configuration '{target}': {exc}") from exc

    if data is None:
        raise ConfigurationError(f"Configuration file '{target}' is empty.")
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Configuration file '{target}' must contain a YAML mapping at top level."
        )

    try:
        return SkillConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration in '{target}': {exc}") from exc
