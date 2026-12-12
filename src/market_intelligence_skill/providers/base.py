"""Pluggable EvidenceProvider architecture with rate limiting, caching, and deduplication."""

from __future__ import annotations

import hashlib
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from market_intelligence_skill.models import (
    ContentScope,
    CredibilityTier,
    FactualClaim,
    SourceCitation,
    _ensure_utc,
)


class EvidenceProviderError(RuntimeError):
    """Raised when an EvidenceProvider fails to fetch or parse evidence."""


class OperationGuard:
    """Thread-safe coordination between operation abandonment and cache publication."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False

    def abandon(self) -> None:
        """Mark the operation abandoned so subsequent cache writes are rejected."""
        with self._lock:
            self._abandoned = True

    @property
    def is_abandoned(self) -> bool:
        with self._lock:
            return self._abandoned

    def publish_if_active(
        self,
        cache: InMemoryTTLCache,
        key: str,
        items: Sequence[EvidenceItem],
        *,
        started_at: float,
        sequence: int,
        deadline_monotonic: float | None,
    ) -> bool:
        """Atomically check abandonment + deadline and publish to cache under the guard lock."""
        with self._lock:
            if self._abandoned:
                return False
            if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
                return False
            return cache.set(key, items, started_at=started_at, sequence=sequence)


@dataclass(frozen=True)
class EvidenceQuery:
    """Query specification passed to EvidenceProvider implementations."""

    subject: str
    category: str = "general"
    limit: int = 20
    as_of: datetime | None = None
    extra: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float | None = None
    deadline_monotonic: float | None = None
    operation_guard: OperationGuard | None = None

    def __post_init__(self) -> None:
        if not self.subject or not self.subject.strip():
            raise ValueError("EvidenceQuery.subject cannot be empty")
        if self.as_of is not None:
            _ensure_utc(self.as_of)


@dataclass(frozen=True)
class EvidenceItem:
    """Normalized provider output preserving publication, observation, and retrieval timestamps."""

    canonical_url: str
    title: str
    summary: str
    publisher: str
    category: str
    published_at: datetime | None
    retrieved_at: datetime
    credibility_tier: CredibilityTier
    observed_at: datetime | None = None
    accepted_at: datetime | None = None
    document_retrieved_at: datetime | None = None
    content_scope: ContentScope = ContentScope.EXCERPT
    accession_number: str | None = None
    report_period: str | None = None
    filing_form: str | None = None
    filing_items: tuple[str, ...] = ()
    extracted_sections: tuple[tuple[str, str], ...] = ()
    excerpt_truncated: bool = False
    retrieval_failure_reason: str | None = None
    entities: tuple[str, ...] = ()
    relevance_score: float = 0.8
    polarity: float = 0.0

    def __post_init__(self) -> None:
        if self.published_at is not None:
            _ensure_utc(self.published_at)
        if self.observed_at is not None:
            _ensure_utc(self.observed_at)
        if self.accepted_at is not None:
            _ensure_utc(self.accepted_at)
        if self.document_retrieved_at is not None:
            _ensure_utc(self.document_retrieved_at)
        _ensure_utc(self.retrieved_at)
        if not self.title.strip():
            raise ValueError("EvidenceItem.title cannot be empty")

    @property
    def timeline_timestamp(self) -> datetime:
        """Best available chronological timestamp for ordering only (never substitutes for published_at)."""
        return self.published_at or self.observed_at or self.retrieved_at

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
                observed_at=self.observed_at,
                accepted_at=self.accepted_at,
                credibility_tier=self.credibility_tier,
                content_scope=self.content_scope,
                accession_number=self.accession_number,
                report_period=self.report_period,
                filing_items=self.filing_items,
            ),
            relevance_score=self.relevance_score,
            polarity=self.polarity,
        )


class RateLimiter:
    """Thread-safe, deadline-aware token-interval rate limiter."""

    def __init__(self, min_interval_seconds: float = 0.2) -> None:
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._lock = threading.Lock()
        self._last_call: float | None = None

    def acquire(self, *, deadline_monotonic: float | None = None) -> bool:
        """Wait for rate-limit interval if within deadline; return False if deadline would expire."""
        with self._lock:
            now = time.monotonic()
            if deadline_monotonic is not None and now >= deadline_monotonic:
                return False
            if self.min_interval_seconds > 0.0 and self._last_call is not None:
                wait_needed = self.min_interval_seconds - (now - self._last_call)
                if wait_needed > 0.0:
                    if deadline_monotonic is not None and wait_needed > (deadline_monotonic - now):
                        # Do not sleep beyond remaining operation budget; abort before _fetch_raw().
                        return False
                    time.sleep(wait_needed)
            self._last_call = time.monotonic()
            return True


class InMemoryTTLCache:
    """Thread-safe in-memory TTL cache with deterministic equal-timestamp ordering."""

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._lock = threading.Lock()
        self._seq_counter = 0
        self._store: dict[str, tuple[float, list[EvidenceItem], float, int]] = {}

    def next_sequence(self) -> int:
        """Return a monotonically increasing sequence number for ordering concurrent operations."""
        with self._lock:
            self._seq_counter += 1
            return self._seq_counter

    def get(self, key: str) -> list[EvidenceItem] | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            ts, items, _started_at, _seq = entry
            if (time.monotonic() - ts) > self.ttl_seconds:
                self._store.pop(key, None)
                return None
            return list(items)

    def set(
        self,
        key: str,
        items: Sequence[EvidenceItem],
        *,
        started_at: float | None = None,
        sequence: int | None = None,
    ) -> bool:
        now = time.monotonic()
        entry_started_at = started_at if started_at is not None else now
        with self._lock:
            if sequence is None:
                self._seq_counter += 1
                entry_seq = self._seq_counter
            else:
                entry_seq = sequence
            existing = self._store.get(key)
            if existing is not None:
                ex_ts, _ex_items, ex_started_at, ex_seq = existing
                if (now - ex_ts) <= self.ttl_seconds and (
                    (ex_started_at, ex_seq) > (entry_started_at, entry_seq)
                ):
                    # Never allow an older/late operation to overwrite a newer cache entry.
                    return False
            self._store[key] = (now, list(items), entry_started_at, entry_seq)
            return True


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
        as_of_key = query.as_of.isoformat() if query.as_of is not None else "none"
        cache_key = (
            f"{self.provider_name}:{query.subject.strip().upper()}:"
            f"{query.category}:{query.limit}:{as_of_key}:{extra_key}"
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            items = cached
        else:
            started_at = time.monotonic()
            seq = self._cache.next_sequence()
            op_deadline = (
                query.deadline_monotonic
                if query.deadline_monotonic is not None
                else (
                    started_at + query.timeout_seconds
                    if query.timeout_seconds is not None
                    else None
                )
            )
            if query.operation_guard is not None and query.operation_guard.is_abandoned:
                raise EvidenceProviderError(
                    f"Provider '{self.provider_name}' operation abandoned before execution."
                )
            if not self._rate_limiter.acquire(deadline_monotonic=op_deadline):
                raise EvidenceProviderError(
                    f"Provider '{self.provider_name}' rate-limit wait exceeded operation deadline."
                )
            if query.operation_guard is not None and query.operation_guard.is_abandoned:
                raise EvidenceProviderError(
                    f"Provider '{self.provider_name}' operation abandoned before fetch."
                )
            retrieved_at = datetime.now(UTC)
            items = self._fetch_raw(query, retrieved_at)
            if query.operation_guard is not None:
                query.operation_guard.publish_if_active(
                    self._cache,
                    cache_key,
                    items,
                    started_at=started_at,
                    sequence=seq,
                    deadline_monotonic=op_deadline,
                )
            elif op_deadline is None or time.monotonic() <= op_deadline:
                self._cache.set(cache_key, items, started_at=started_at, sequence=seq)

        # Deduplicate preserving newest-first order
        seen: set[str] = set()
        deduped: list[EvidenceItem] = []
        for item in sorted(items, key=lambda x: x.timeline_timestamp, reverse=True):
            if query.as_of is not None:
                if item.published_at is None and item.observed_at is None:
                    continue
                if (item.published_at is not None and item.published_at > query.as_of) or (
                    item.observed_at is not None and item.observed_at > query.as_of
                ):
                    continue
            key = item.dedup_key
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= query.limit:
                break
        return deduped
