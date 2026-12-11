"""Pluggable EvidenceProvider architecture with rate limiting, caching, and deduplication."""

import hashlib
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from market_intelligence_skill.models import (
    CredibilityTier,
    FactualClaim,
    SourceCitation,
    _ensure_utc,
)


class EvidenceProviderError(RuntimeError):
    """Raised when an EvidenceProvider fails to fetch or parse evidence."""


@dataclass(frozen=True)
class EvidenceQuery:
    """Query specification passed to EvidenceProvider implementations."""

    subject: str
    category: str = "general"
    limit: int = 20
    as_of: datetime | None = None
    extra: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.subject or not self.subject.strip():
            raise ValueError("EvidenceQuery.subject cannot be empty")
        if self.as_of is not None:
            _ensure_utc(self.as_of)


@dataclass(frozen=True)
class EvidenceItem:
    """Normalized provider output preserving publication/retrieval timestamps and provenance."""

    canonical_url: str
    title: str
    summary: str
    publisher: str
    category: str
    published_at: datetime
    retrieved_at: datetime
    credibility_tier: CredibilityTier
    entities: tuple[str, ...] = ()
    relevance_score: float = 0.8
    polarity: float = 0.0

    def __post_init__(self) -> None:
        _ensure_utc(self.published_at)
        _ensure_utc(self.retrieved_at)
        if not self.title.strip():
            raise ValueError("EvidenceItem.title cannot be empty")

    @property
    def dedup_key(self) -> str:
        from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

        raw_url = self.canonical_url.strip()
        if raw_url:
            parsed = urlparse(raw_url)
            kept_qs = [
                (k, v) for k, v in parse_qsl(parsed.query) if not k.lower().startswith("utm_")
            ]
            norm_path = parsed.path.rstrip("/") or "/"
            base = urlunparse(
                (
                    parsed.scheme.lower(),
                    parsed.netloc.lower(),
                    norm_path,
                    "",
                    urlencode(kept_qs),
                    "",
                )
            )
        else:
            base = f"{self.publisher}:{self.title}".lower()
        return hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]

    def to_factual_claim(self) -> FactualClaim:
        """Convert normalized EvidenceItem into a FactualClaim for MarketIntelligenceAnalyzer."""
        return FactualClaim(
            statement=f"{self.title}. {self.summary}".strip() if self.summary else self.title,
            category=self.category,
            citation=SourceCitation(
                source_id=self.dedup_key,
                title=self.title,
                publisher=self.publisher,
                url=self.canonical_url,
                published_at=self.published_at,
                credibility_tier=self.credibility_tier,
            ),
            relevance_score=self.relevance_score,
            polarity=self.polarity,
        )


class RateLimiter:
    """Simple token-interval rate limiter."""

    def __init__(self, min_interval_seconds: float = 0.2) -> None:
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._last_call: float | None = None

    def acquire(self) -> None:
        if self.min_interval_seconds <= 0.0:
            return
        now = time.monotonic()
        if self._last_call is not None:
            elapsed = now - self._last_call
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
        self._last_call = time.monotonic()


class InMemoryTTLCache:
    """Thread-safe-friendly in-memory TTL cache for provider responses."""

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._store: dict[str, tuple[float, list[EvidenceItem]]] = {}

    def get(self, key: str) -> list[EvidenceItem] | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        ts, items = entry
        if (time.monotonic() - ts) > self.ttl_seconds:
            self._store.pop(key, None)
            return None
        return list(items)

    def set(self, key: str, items: Sequence[EvidenceItem]) -> None:
        self._store[key] = (time.monotonic(), list(items))


class EvidenceProvider(ABC):
    """Abstract base class for pluggable market intelligence evidence providers."""

    def __init__(
        self,
        *,
        rate_limiter: RateLimiter | None = None,
        cache: InMemoryTTLCache | None = None,
    ) -> None:
        self._rate_limiter = rate_limiter or RateLimiter()
        self._cache = cache or InMemoryTTLCache()

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @abstractmethod
    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]: ...

    def fetch(self, query: EvidenceQuery) -> list[EvidenceItem]:
        """Fetch deduplicated, rate-limited, cached, and anti-lookahead-filtered evidence."""
        extra_key = ",".join(f"{k}={v}" for k, v in sorted(query.extra.items()))
        cache_key = (
            f"{self.provider_name}:{query.subject.strip().upper()}:"
            f"{query.category}:{query.limit}:{extra_key}"
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            items = cached
        else:
            self._rate_limiter.acquire()
            retrieved_at = datetime.now(UTC)
            items = self._fetch_raw(query, retrieved_at)
            self._cache.set(cache_key, items)

        # Deduplicate preserving newest-first order
        seen: set[str] = set()
        deduped: list[EvidenceItem] = []
        for item in sorted(items, key=lambda x: x.published_at, reverse=True):
            if query.as_of is not None and item.published_at > query.as_of:
                continue
            key = item.dedup_key
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= query.limit:
                break
        return deduped
