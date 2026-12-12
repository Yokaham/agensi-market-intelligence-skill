"""Fault-isolated multi-provider evidence collection."""

import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import timedelta

from market_intelligence_skill.models import CredibilityTier, ProviderStatus
from market_intelligence_skill.planner import PlannedQuery, ResearchPlan
from market_intelligence_skill.providers.base import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    OperationGuard,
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


DEFAULT_GLOBAL_MAX_CONCURRENT_PROVIDERS = 16
_GLOBAL_PROVIDER_SEMAPHORE = threading.BoundedSemaphore(DEFAULT_GLOBAL_MAX_CONCURRENT_PROVIDERS)


class _PermitLease:
    """Explicit single-owner, single-release wrapper around an acquired semaphore permit."""

    def __init__(self, semaphore: threading.Semaphore | threading.BoundedSemaphore) -> None:
        self._semaphore = semaphore
        self._lock = threading.Lock()
        self._released = False

    def release_once(self) -> bool:
        """Release the underlying permit at most once."""
        with self._lock:
            if self._released:
                return False
            self._released = True
        self._semaphore.release()
        return True


class EvidenceCollector:
    """Coordinates EvidenceProvider instances with bounded concurrency, timeouts, and dedup."""

    def __init__(
        self,
        providers: Sequence[EvidenceProvider],
        *,
        timeout_seconds: float = 20.0,
        global_semaphore: threading.BoundedSemaphore | None = None,
    ) -> None:
        self._providers: dict[str, EvidenceProvider] = {p.provider_name: p for p in providers}
        self._timeout_seconds = max(0.5, timeout_seconds)
        self._global_semaphore = global_semaphore or _GLOBAL_PROVIDER_SEMAPHORE

    def collect(self, plan: ResearchPlan) -> CollectionResult:
        grouped: dict[str, list[PlannedQuery]] = defaultdict(list)
        for task in plan.tasks:
            grouped[task.provider_name].append(task)

        statuses: list[ProviderStatus] = []
        raw_collected: list[CollectedEvidence] = []

        if grouped:
            collection_t0 = time.monotonic()
            deadline = collection_t0 + self._timeout_seconds
            exec_started_at: dict[str, float] = {}
            exec_lock = threading.Lock()
            futures: dict[str, Future[tuple[list[CollectedEvidence], ProviderStatus]]] = {}
            leases: dict[str, _PermitLease] = {}
            guards: dict[str, OperationGuard] = {}
            admitted_names: list[str] = []

            for pname in grouped:
                if pname not in self._providers:
                    statuses.append(
                        ProviderStatus(
                            provider_name=pname,
                            succeeded=False,
                            item_count=0,
                            error_message=f"Provider '{pname}' is not configured.",
                            duration_ms=0.0,
                            queries_executed=0,
                        )
                    )
                    continue
                if self._global_semaphore.acquire(blocking=False):
                    leases[pname] = _PermitLease(self._global_semaphore)
                    guards[pname] = OperationGuard()
                    admitted_names.append(pname)
                else:
                    statuses.append(
                        ProviderStatus(
                            provider_name=pname,
                            succeeded=False,
                            item_count=0,
                            error_message=(
                                "Global provider concurrency limit reached; "
                                "request rejected before execution."
                            ),
                            duration_ms=0.0,
                            queries_executed=0,
                        )
                    )

            if admitted_names:
                pool: ThreadPoolExecutor | None = None
                try:
                    pool = ThreadPoolExecutor(max_workers=min(len(admitted_names), 6))
                    for pname in admitted_names:
                        try:
                            futures[pname] = pool.submit(
                                self._run_provider_tasks,
                                pname,
                                grouped[pname],
                                deadline,
                                exec_started_at,
                                exec_lock,
                                leases[pname],
                                guards[pname],
                            )
                        except RuntimeError as exc:  # pragma: no cover - defensive
                            guards[pname].abandon()
                            leases[pname].release_once()
                            statuses.append(
                                ProviderStatus(
                                    provider_name=pname,
                                    succeeded=False,
                                    item_count=0,
                                    error_message=str(exc),
                                    duration_ms=0.0,
                                    queries_executed=0,
                                )
                            )

                    remaining = max(0.0, deadline - time.monotonic())
                    done, not_done = wait(futures.values(), timeout=remaining)

                    for pname, fut in futures.items():
                        if fut in done:
                            try:
                                items, status = fut.result(timeout=0)
                                raw_collected.extend(items)
                                statuses.append(status)
                            except (
                                EvidenceProviderError,
                                OSError,
                                RuntimeError,
                                ValueError,
                                TypeError,
                            ) as exc:  # pragma: no cover - defensive isolation
                                guards[pname].abandon()
                                with exec_lock:
                                    started = exec_started_at.get(pname)
                                elapsed_ms = (
                                    round((time.monotonic() - started) * 1000.0, 2)
                                    if started is not None
                                    else 0.0
                                )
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
                        elif fut in not_done:
                            # Mark abandoned before returning so late workers cannot publish to cache.
                            guards[pname].abandon()
                            if fut.cancel():
                                # Task never started; release its permit immediately.
                                leases[pname].release_once()
                            with exec_lock:
                                started = exec_started_at.get(pname)
                            # Execution duration excludes admission/scheduling wait; for running
                            # timed-out tasks this is a lower bound up to the shared deadline.
                            elapsed_ms = (
                                round((time.monotonic() - started) * 1000.0, 2)
                                if started is not None
                                else 0.0
                            )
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
                finally:
                    if pool is not None:
                        pool.shutdown(wait=False, cancel_futures=True)
                    # Guarantee no permit leaks if executor construction, submission, or wait() raised.
                    for pname in admitted_names:
                        fut_opt = futures.get(pname)
                        if fut_opt is None:
                            guards[pname].abandon()
                            leases[pname].release_once()
                        elif not fut_opt.done():
                            guards[pname].abandon()
                            if fut_opt.cancel():
                                leases[pname].release_once()

        # Deduplicate across providers and enforce as_of + lookback window
        deduped_map: dict[str, CollectedEvidence] = {}
        duplicates_removed = 0
        filtered_out_of_window = 0
        filing_window_start = plan.as_of - timedelta(days=max(plan.request.lookback_days, 120))

        for entry in raw_collected:
            item = entry.item
            if (
                (item.published_at is None and item.observed_at is None)
                or (item.published_at is not None and item.published_at > plan.as_of)
                or (item.observed_at is not None and item.observed_at > plan.as_of)
            ):
                filtered_out_of_window += 1
                continue
            min_dt = (
                filing_window_start
                if item.credibility_tier == CredibilityTier.PRIMARY_FILING_OR_POLICY
                else plan.window_start
            )
            ref_dt = item.published_at or item.observed_at
            if ref_dt is not None and ref_dt < min_dt:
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
            sorted(deduped_map.values(), key=lambda e: e.item.timeline_timestamp, reverse=True)
        )
        return CollectionResult(
            items=sorted_items,
            provider_statuses=tuple(sorted(statuses, key=lambda s: s.provider_name)),
            duplicates_removed=duplicates_removed,
            filtered_out_of_window=filtered_out_of_window,
        )

    def _run_provider_tasks(
        self,
        provider_name: str,
        tasks: list[PlannedQuery],
        deadline: float,
        exec_started_at: dict[str, float],
        exec_lock: threading.Lock,
        lease: _PermitLease,
        guard: OperationGuard,
    ) -> tuple[list[CollectedEvidence], ProviderStatus]:
        t0 = time.monotonic()
        with exec_lock:
            exec_started_at[provider_name] = t0
        try:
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
            executed = 0
            hit_deadline = False
            for task in tasks:
                if guard.is_abandoned:
                    hit_deadline = True
                    errors.append(f"Provider '{provider_name}' operation abandoned.")
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    hit_deadline = True
                    errors.append(
                        f"Provider '{provider_name}' reached shared deadline before remaining queries."
                    )
                    break
                executed += 1
                effective_query = replace(
                    task.query,
                    timeout_seconds=max(0.05, remaining),
                    deadline_monotonic=deadline,
                    operation_guard=guard,
                )
                try:
                    items = provider.fetch(effective_query)
                    for item in items:
                        collected.append(
                            CollectedEvidence(item=item, source_provider=provider_name)
                        )
                except (EvidenceProviderError, OSError, RuntimeError, ValueError, TypeError) as exc:
                    errors.append(str(exc))

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            succeeded = not hit_deadline and len(errors) < len(tasks)
            status = ProviderStatus(
                provider_name=provider_name,
                succeeded=succeeded,
                item_count=len(collected),
                error_message="; ".join(errors) if errors else None,
                duration_ms=elapsed_ms,
                queries_executed=executed,
            )
            return collected, status
        finally:
            lease.release_once()
