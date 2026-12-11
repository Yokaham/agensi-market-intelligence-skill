"""Fault-isolated multi-provider evidence collection."""

import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import timedelta

from market_intelligence_skill.models import CredibilityTier, ProviderStatus
from market_intelligence_skill.planner import PlannedQuery, ResearchPlan
from market_intelligence_skill.providers.base import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
)

_TIER_PRIORITY: dict[CredibilityTier, int] = {
    CredibilityTier.PRIMARY_FILING_OR_POLICY: 5,
    CredibilityTier.MAJOR_FINANCIAL_WIRE: 4,
    CredibilityTier.INDUSTRY_TRADE_PRESS: 3,
    CredibilityTier.AGGREGATOR_OR_DISCOVERY: 2,
    CredibilityTier.UNVERIFIED_BLOG_OR_SOCIAL: 1,
}


@dataclass(frozen=True)
class CollectedEvidence:
    """EvidenceItem paired with explicit provider attribution."""

    item: EvidenceItem
    source_provider: str


@dataclass(frozen=True)
class CollectionResult:
    """Aggregated output from EvidenceCollector with per-provider status."""

    items: tuple[CollectedEvidence, ...]
    provider_statuses: tuple[ProviderStatus, ...]
    duplicates_removed: int
    filtered_out_of_window: int


class EvidenceCollector:
    """Coordinates EvidenceProvider instances with error isolation, timeouts, and deduplication."""

    def __init__(
        self,
        providers: Sequence[EvidenceProvider],
        *,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._providers: dict[str, EvidenceProvider] = {p.provider_name: p for p in providers}
        self._timeout_seconds = max(0.5, timeout_seconds)

    def collect(self, plan: ResearchPlan) -> CollectionResult:
        grouped: dict[str, list[PlannedQuery]] = defaultdict(list)
        for task in plan.tasks:
            grouped[task.provider_name].append(task)

        statuses: list[ProviderStatus] = []
        raw_collected: list[CollectedEvidence] = []

        if grouped:
            with ThreadPoolExecutor(max_workers=min(len(grouped), 6)) as pool:
                futures = {
                    pname: pool.submit(self._run_provider_tasks, pname, tasks)
                    for pname, tasks in grouped.items()
                }
                for pname, fut in futures.items():
                    t0 = time.monotonic()
                    try:
                        items, status = fut.result(timeout=self._timeout_seconds)
                        raw_collected.extend(items)
                        statuses.append(status)
                    except FuturesTimeoutError:
                        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                        statuses.append(
                            ProviderStatus(
                                provider_name=pname,
                                succeeded=False,
                                item_count=0,
                                error_message=(
                                    f"Provider '{pname}' timed out after {self._timeout_seconds:.1f}s"
                                ),
                                duration_ms=elapsed_ms,
                                queries_executed=len(grouped[pname]),
                            )
                        )
                    except (
                        EvidenceProviderError,
                        OSError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                    ) as exc:  # pragma: no cover - defensive isolation
                        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                        statuses.append(
                            ProviderStatus(
                                provider_name=pname,
                                succeeded=False,
                                item_count=0,
                                error_message=str(exc),
                                duration_ms=elapsed_ms,
                                queries_executed=len(grouped[pname]),
                            )
                        )

        # Deduplicate across providers and enforce as_of + lookback window
        deduped_map: dict[str, CollectedEvidence] = {}
        duplicates_removed = 0
        filtered_out_of_window = 0
        filing_window_start = plan.as_of - timedelta(days=max(plan.request.lookback_days, 120))

        for entry in raw_collected:
            item = entry.item
            if item.published_at > plan.as_of:
                filtered_out_of_window += 1
                continue
            min_dt = (
                filing_window_start
                if item.credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
                else plan.window_start
            )
            if item.published_at < min_dt:
                filtered_out_of_window += 1
                continue

            key = item.dedup_key
            existing = deduped_map.get(key)
            if existing is None:
                deduped_map[key] = entry
            else:
                duplicates_removed += 1
                if (
                    _TIER_PRIORITY[item.credibility_tier]
                    > _TIER_PRIORITY[existing.item.credibility_tier]
                ):
                    deduped_map[key] = entry

        sorted_items = tuple(
            sorted(deduped_map.values(), key=lambda e: e.item.published_at, reverse=True)
        )
        return CollectionResult(
            items=sorted_items,
            provider_statuses=tuple(sorted(statuses, key=lambda s: s.provider_name)),
            duplicates_removed=duplicates_removed,
            filtered_out_of_window=filtered_out_of_window,
        )

    def _run_provider_tasks(
        self, provider_name: str, tasks: list[PlannedQuery]
    ) -> tuple[list[CollectedEvidence], ProviderStatus]:
        t0 = time.monotonic()
        provider = self._providers.get(provider_name)
        if provider is None:
            return [], ProviderStatus(
                provider_name=provider_name,
                succeeded=False,
                item_count=0,
                error_message=f"Provider '{provider_name}' is not configured.",
                duration_ms=0.0,
                queries_executed=0,
            )

        collected: list[CollectedEvidence] = []
        errors: list[str] = []
        for task in tasks:
            try:
                items = provider.fetch(task.query)
                for item in items:
                    collected.append(CollectedEvidence(item=item, source_provider=provider_name))
            except (EvidenceProviderError, OSError, RuntimeError, ValueError, TypeError) as exc:
                errors.append(str(exc))

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        succeeded = len(errors) < len(tasks)
        status = ProviderStatus(
            provider_name=provider_name,
            succeeded=succeeded,
            item_count=len(collected),
            error_message="; ".join(errors) if errors else None,
            duration_ms=elapsed_ms,
            queries_executed=len(tasks),
        )
        return collected, status
