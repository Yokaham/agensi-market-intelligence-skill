"""Adversarial tests for Phase 3.1A.1 global concurrency bounds and late-result cache isolation."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta

from market_intelligence_skill import (
    CredibilityTier,
    EntityResolver,
    EvidenceCollector,
    ResearchPlan,
    ResearchPlanner,
    ResearchRequest,
)
from market_intelligence_skill.providers import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
    InMemoryTTLCache,
    RateLimiter,
)


class _ControlledProvider(EvidenceProvider):
    def __init__(
        self,
        name: str,
        *,
        gate: threading.Event | None = None,
        started: threading.Event | None = None,
        finished: threading.Event | None = None,
        items: list[EvidenceItem] | None = None,
        fail: bool = False,
        cache: InMemoryTTLCache | None = None,
        tracker_lock: threading.Lock | None = None,
        tracker: dict[str, int] | None = None,
    ) -> None:
        super().__init__(rate_limiter=RateLimiter(0.0), cache=cache)
        self._name = name
        self._gate = gate
        self._started = started
        self._finished = finished
        self._items = items or []
        self._fail = fail
        self._tracker_lock = tracker_lock
        self._tracker = tracker
        self.call_count = 0

    @property
    def provider_name(self) -> str:
        return self._name

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        _ = query, retrieved_at
        self.call_count += 1
        if self._tracker_lock is not None and self._tracker is not None:
            with self._tracker_lock:
                self._tracker["active"] += 1
                self._tracker["max_active"] = max(
                    self._tracker["max_active"], self._tracker["active"]
                )
        try:
            if self._started is not None:
                self._started.set()
            if self._gate is not None:
                self._gate.wait(timeout=5.0)
            if self._fail:
                raise EvidenceProviderError(f"{self._name} boom")
            return list(self._items)
        finally:
            if self._tracker_lock is not None and self._tracker is not None:
                with self._tracker_lock:
                    self._tracker["active"] -= 1
            if self._finished is not None:
                self._finished.set()


def _nvda_plan(as_of: datetime) -> ResearchPlan:
    req = ResearchRequest(subject="NVIDIA", as_of=as_of)
    entity = EntityResolver().resolve(req.subject)
    return ResearchPlanner().plan(req, entity)


def _sample_item(as_of: datetime, title: str, url: str) -> EvidenceItem:
    return EvidenceItem(
        canonical_url=url,
        title=title,
        summary="Test summary.",
        publisher="Reuters",
        category="policy_and_macro",
        published_at=as_of - timedelta(hours=1),
        retrieved_at=as_of,
        credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
    )


def test_1_repeated_timeouts_cannot_exceed_global_concurrency_limit() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(2)
    gate = threading.Event()
    lock = threading.Lock()
    tracker = {"active": 0, "max_active": 0}
    done_events = [threading.Event() for _ in range(4)]

    # Launch 4 timed-out collections; global limit is 2
    for idx in range(4):
        p = _ControlledProvider(
            "gdelt_doc_2",
            gate=gate,
            finished=done_events[idx],
            tracker_lock=lock,
            tracker=tracker,
        )
        EvidenceCollector((p,), timeout_seconds=0.5, global_semaphore=sem).collect(plan)

    assert tracker["max_active"] <= 2

    # Release blocked workers and wait for clean shutdown
    gate.set()
    for ev in done_events:
        ev.wait(timeout=2.0)


def test_2_new_request_rejected_when_capacity_exhausted() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(1)
    gate = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    blocker = _ControlledProvider("gdelt_doc_2", gate=gate, started=started, finished=finished)
    EvidenceCollector((blocker,), timeout_seconds=0.5, global_semaphore=sem).collect(plan)
    assert started.wait(timeout=1.0)

    # Capacity (1) is occupied by the still-running background thread
    rejected_provider = _ControlledProvider("sec_edgar_submissions")
    res = EvidenceCollector(
        (rejected_provider,), timeout_seconds=0.5, global_semaphore=sem
    ).collect(plan)

    sec_status = next(
        s for s in res.provider_statuses if s.provider_name == "sec_edgar_submissions"
    )
    assert sec_status.succeeded is False
    assert sec_status.queries_executed == 0
    assert sec_status.duration_ms == 0.0
    assert "concurrency limit" in (sec_status.error_message or "").lower()
    assert rejected_provider.call_count == 0

    gate.set()
    assert finished.wait(timeout=2.0)


def test_3_capacity_released_after_background_worker_finishes() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(1)
    gate = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    slow = _ControlledProvider("gdelt_doc_2", gate=gate, started=started, finished=finished)
    EvidenceCollector((slow,), timeout_seconds=0.5, global_semaphore=sem).collect(plan)
    assert started.wait(timeout=1.0)

    # Release the background worker and wait for it to finish
    gate.set()
    assert finished.wait(timeout=2.0)

    # Permit must now be available again
    item = _sample_item(as_of, "NVIDIA update", "https://example.com/1")
    fast = _ControlledProvider("gdelt_doc_2", items=[item])
    res = EvidenceCollector((fast,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)
    assert len(res.items) == 1
    assert any(s.succeeded and s.provider_name == "gdelt_doc_2" for s in res.provider_statuses)


def test_4_capacity_released_when_worker_raises_exception() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(1)

    failing = _ControlledProvider("gdelt_doc_2", fail=True)
    res1 = EvidenceCollector((failing,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)
    assert any(not s.succeeded for s in res1.provider_statuses)

    # Permit must have been released despite the exception
    item = _sample_item(as_of, "NVIDIA post-error", "https://example.com/2")
    healthy = _ControlledProvider("gdelt_doc_2", items=[item])
    res2 = EvidenceCollector((healthy,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)
    assert len(res2.items) == 1
    assert any(s.succeeded for s in res2.provider_statuses)


def test_5_late_worker_cannot_populate_reused_provider_cache() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(2)
    cache = InMemoryTTLCache(ttl_seconds=300.0)
    gate = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    stale_item = _sample_item(as_of, "NVIDIA stale timed-out item", "https://example.com/stale")
    reused = _ControlledProvider(
        "sec_edgar_submissions",
        gate=gate,
        started=started,
        finished=finished,
        items=[stale_item],
        cache=cache,
    )

    # First call times out at 0.5s
    res1 = EvidenceCollector((reused,), timeout_seconds=0.5, global_semaphore=sem).collect(plan)
    assert len(res1.items) == 0
    assert started.wait(timeout=1.0)

    # Let the late worker finish in the background
    gate.set()
    assert finished.wait(timeout=2.0)

    # Late worker must NOT have populated the cache; next call executes _fetch_raw fresh
    fresh_item = _sample_item(as_of, "NVIDIA fresh item", "https://example.com/fresh")
    reused._gate = None
    reused._items = [fresh_item]
    res2 = EvidenceCollector((reused,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)
    assert len(res2.items) == 1
    assert res2.items[0].item.title == "NVIDIA fresh item"
    assert reused.call_count == 2


def test_6_late_worker_cannot_overwrite_newer_cache_entry() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    cache = InMemoryTTLCache(ttl_seconds=300.0)
    key = "gdelt_doc_2:NVIDIA:policy_and_macro:20:"

    t_old = time.monotonic() - 1.0
    t_new = time.monotonic()

    newer_item = _sample_item(as_of, "Newer cached item", "https://example.com/new")
    older_item = _sample_item(as_of, "Older late item", "https://example.com/old")

    assert cache.set(key, [newer_item], started_at=t_new) is True
    assert cache.set(key, [older_item], started_at=t_old) is False

    cached = cache.get(key)
    assert cached is not None
    assert len(cached) == 1
    assert cached[0].title == "Newer cached item"


def test_7_normal_successful_operations_populate_cache() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(2)
    cache = InMemoryTTLCache(ttl_seconds=300.0)
    item = _sample_item(as_of, "Cached item", "https://example.com/cached")
    provider = _ControlledProvider("sec_edgar_submissions", items=[item], cache=cache)

    res1 = EvidenceCollector((provider,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)
    res2 = EvidenceCollector((provider,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)

    assert len(res1.items) == 1
    assert len(res2.items) == 1
    assert provider.call_count == 1


def test_8_execution_duration_excludes_admission_or_rejected_wait() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(1)

    # Occupy the only permit
    assert sem.acquire(blocking=False)
    try:
        rejected = _ControlledProvider("sec_edgar_submissions")
        res = EvidenceCollector((rejected,), timeout_seconds=0.5, global_semaphore=sem).collect(
            plan
        )
        sec_status = next(
            s for s in res.provider_statuses if s.provider_name == "sec_edgar_submissions"
        )
        # Rejected before execution: duration must be 0.0, not fabricated
        assert sec_status.duration_ms == 0.0
        assert sec_status.queries_executed == 0
    finally:
        sem.release()

    # Now run a provider that sleeps 0.05s inside execution; duration reflects actual execution
    gate = threading.Event()
    started = threading.Event()
    timed_provider = _ControlledProvider("sec_edgar_submissions", gate=gate, started=started)

    def _release_soon() -> None:
        assert started.wait(timeout=1.0)
        time.sleep(0.05)
        gate.set()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()
    res2 = EvidenceCollector((timed_provider,), timeout_seconds=1.0, global_semaphore=sem).collect(
        plan
    )
    releaser.join(timeout=1.0)
    sec_status2 = next(
        s for s in res2.provider_statuses if s.provider_name == "sec_edgar_submissions"
    )
    assert sec_status2.succeeded is True
    assert sec_status2.duration_ms >= 40.0


def test_9_early_wait_return_before_nominal_deadline_still_blocks_cache() -> None:
    """Even if wait() returns before nominal deadline, OperationGuard blocks cache write."""
    from unittest.mock import patch

    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(2)
    cache = InMemoryTTLCache(ttl_seconds=300.0)
    gate = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    stale_item = _sample_item(as_of, "Stale early-wake item", "https://example.com/early")
    reused = _ControlledProvider(
        "sec_edgar_submissions",
        gate=gate,
        started=started,
        finished=finished,
        items=[stale_item],
        cache=cache,
    )

    def _early_timeout_wait(
        fs: object, *, timeout: float | None = None
    ) -> tuple[set[object], set[object]]:
        _ = timeout
        assert started.wait(timeout=1.0)
        # Simulate Windows timer returning early before nominal deadline while worker is running.
        return set(), set(fs)  # type: ignore[arg-type]

    with patch("market_intelligence_skill.collector.wait", side_effect=_early_timeout_wait):
        res = EvidenceCollector((reused,), timeout_seconds=10.0, global_semaphore=sem).collect(plan)

    assert len(res.items) == 0
    gate.set()
    assert finished.wait(timeout=2.0)

    # Cache must remain empty even though worker finished well before nominal 10.0s deadline.
    cache_key = "sec_edgar_submissions:NVDA:company_filing:20:cik=0001045810"
    assert cache.get(cache_key) is None


def test_10_abandonment_racing_with_cache_publication() -> None:
    from market_intelligence_skill.providers.base import OperationGuard

    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    item = _sample_item(as_of, "Race item", "https://example.com/race")

    def _run_round(seq: int) -> None:
        guard = OperationGuard()
        cache = InMemoryTTLCache(ttl_seconds=300.0)
        barrier = threading.Barrier(2)
        results: list[bool] = []

        def _pub() -> None:
            barrier.wait(timeout=1.0)
            results.append(
                guard.publish_if_active(
                    cache,
                    "k",
                    [item],
                    started_at=100.0,
                    sequence=seq,
                    deadline_monotonic=None,
                )
            )

        def _ab() -> None:
            barrier.wait(timeout=1.0)
            guard.abandon()

        t1 = threading.Thread(target=_pub)
        t2 = threading.Thread(target=_ab)
        t1.start()
        t2.start()
        t1.join(timeout=1.0)
        t2.join(timeout=1.0)

        published = results[0]
        cached = cache.get("k")
        # Either publication won before abandonment, or abandonment won and cache stayed empty.
        assert (published and cached is not None) or (not published and cached is None)

    for i in range(50):
        _run_round(i + 1)


def test_11_executor_construction_and_submission_failures_release_permits() -> None:
    from unittest.mock import MagicMock, patch

    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(2)
    p1 = _ControlledProvider("sec_edgar_submissions")
    p2 = _ControlledProvider("gdelt_doc_2")

    # 1. Executor construction failure
    with (
        patch(
            "market_intelligence_skill.collector.ThreadPoolExecutor",
            side_effect=RuntimeError("pool init failed"),
        ),
        __import__("pytest").raises(RuntimeError, match="pool init failed"),
    ):
        EvidenceCollector((p1, p2), timeout_seconds=1.0, global_semaphore=sem).collect(plan)

    # Both permits must be free
    assert sem.acquire(blocking=False)
    assert sem.acquire(blocking=False)
    sem.release()
    sem.release()

    # 2. Executor submission failure
    mock_pool = MagicMock()
    mock_pool.submit.side_effect = RuntimeError("submit failed")
    with patch("market_intelligence_skill.collector.ThreadPoolExecutor", return_value=mock_pool):
        res = EvidenceCollector((p1, p2), timeout_seconds=1.0, global_semaphore=sem).collect(plan)
    assert all(not s.succeeded for s in res.provider_statuses)
    assert sem.acquire(blocking=False)
    assert sem.acquire(blocking=False)
    sem.release()
    sem.release()


def test_12_unexpected_wait_exception_releases_unstarted_permits() -> None:
    from unittest.mock import patch

    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    plan = _nvda_plan(as_of)
    sem = threading.BoundedSemaphore(1)
    p1 = _ControlledProvider("sec_edgar_submissions")

    with (
        patch("market_intelligence_skill.collector.wait", side_effect=RuntimeError("wait failed")),
        __import__("pytest").raises(RuntimeError, match="wait failed"),
    ):
        EvidenceCollector((p1,), timeout_seconds=1.0, global_semaphore=sem).collect(plan)

    # Give any already-started worker a moment to exit if it began before wait() raised
    deadline = time.monotonic() + 1.0
    acquired = False
    while time.monotonic() < deadline:
        if sem.acquire(blocking=False):
            acquired = True
            sem.release()
            break
        time.sleep(0.01)
    assert acquired is True


def test_13_permit_lease_releases_exactly_once_under_contention() -> None:
    from market_intelligence_skill.collector import _PermitLease

    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)
    lease = _PermitLease(sem)
    barrier = threading.Barrier(4)
    outcomes: list[bool] = []
    lock = threading.Lock()

    def _release() -> None:
        barrier.wait(timeout=1.0)
        res = lease.release_once()
        with lock:
            outcomes.append(res)

    threads = [threading.Thread(target=_release) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=1.0)

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 3
    assert sem.acquire(blocking=False)
    sem.release()


def test_14_rate_limiter_respects_deadline_and_aborts_before_fetch() -> None:
    from market_intelligence_skill.providers import EvidenceProviderError, RateLimiter

    limiter = RateLimiter(min_interval_seconds=2.0)
    # Prime last_call
    assert limiter.acquire() is True

    t0 = time.monotonic()
    short_deadline = t0 + 0.05
    assert limiter.acquire(deadline_monotonic=short_deadline) is False
    # Must NOT have slept 2.0s
    assert (time.monotonic() - t0) < 0.2

    provider = _ControlledProvider("sec_edgar_submissions")
    provider._rate_limiter = limiter
    q = EvidenceQuery(subject="NVDA", deadline_monotonic=time.monotonic() + 0.05)
    try:
        provider.fetch(q)
        raise AssertionError("Expected EvidenceProviderError on rate-limit deadline")
    except EvidenceProviderError as exc:
        assert "rate-limit" in str(exc).lower()
    assert provider.call_count == 0


def test_15_equal_cache_timestamps_ordered_by_sequence() -> None:
    as_of = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    cache = InMemoryTTLCache(ttl_seconds=300.0)
    key = "gdelt_doc_2:NVIDIA:policy_and_macro:20:"

    older_item = _sample_item(as_of, "Older equal-ts item", "https://example.com/1")
    newer_item = _sample_item(as_of, "Newer equal-ts item", "https://example.com/2")

    # Supply identical timestamps explicitly; seq=2 is newer than seq=1
    assert cache.set(key, [newer_item], started_at=500.0, sequence=2) is True
    assert cache.set(key, [older_item], started_at=500.0, sequence=1) is False

    cached = cache.get(key)
    assert cached is not None
    assert len(cached) == 1
    assert cached[0].title == "Newer equal-ts item"
