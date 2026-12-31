"""Thread-safe multi-robot coordination primitives (signal channels, mutexes, barriers)."""

from __future__ import annotations

from collections import defaultdict, deque
import threading
import time
from typing import Any, Mapping


class FleetAbortError(RuntimeError):
    """Raised in waiting robots when another robot in the fleet aborts."""


class FleetCoordinator:
    """Shared in-process coordinator for concurrent multi-robot task execution.

    All blocking operations poll on a short condition-wait interval so that:
    1. A signal / lock release wakes waiting peers immediately.
    2. An abort from any worker cancels all waiting peers without hanging.
    3. Deadlines follow simulation time (``sim_time.now_seconds``) when provided.
    """

    def __init__(self, *, sim_time: Any | None = None) -> None:
        self._sim_time = sim_time
        self._cond = threading.Condition(threading.RLock())
        self._channels: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self._lock_owner: dict[str, str] = {}
        self._lock_depth: dict[tuple[str, str], int] = defaultdict(int)
        self._barriers: dict[str, list[set[str]]] = {}
        self._aborted = False
        self._abort_reason = ""
        self._events: list[dict[str, Any]] = []

    def _now(self, sim_time: Any | None = None) -> float:
        st = sim_time if sim_time is not None else self._sim_time
        now_fn = getattr(st, "now_seconds", None) if st is not None else None
        if callable(now_fn):
            try:
                val = float(now_fn())
                if val > 0.0:
                    return val
            except Exception:
                pass
        return time.monotonic()

    @property
    def is_aborted(self) -> bool:
        with self._cond:
            return self._aborted

    @property
    def abort_reason(self) -> str:
        with self._cond:
            return self._abort_reason

    @property
    def event_log(self) -> list[dict[str, Any]]:
        with self._cond:
            return list(self._events)

    def abort(self, reason: str, *, source: str = "") -> None:
        """Signal fleet-wide abort so all waiting robots stop promptly."""
        with self._cond:
            if not self._aborted:
                self._aborted = True
                prefix = f"[{source}] " if source else ""
                self._abort_reason = f"{prefix}{reason}"
                self._events.append(
                    {"t": self._now(), "op": "abort", "source": source, "reason": reason}
                )
            self._cond.notify_all()

    def signal(
        self,
        channel: str,
        payload: Mapping[str, Any] | None = None,
        *,
        sender: str = "",
    ) -> None:
        """Enqueue a signal message on ``channel`` and wake all waiters."""
        ch = str(channel).strip()
        if not ch:
            raise ValueError("fleet.signal requires non-empty channel")
        msg = dict(payload or {})
        with self._cond:
            self._channels[ch].append(msg)
            self._events.append(
                {
                    "t": self._now(),
                    "op": "signal",
                    "channel": ch,
                    "sender": sender,
                    "payload": msg,
                }
            )
            self._cond.notify_all()

    def wait_signal(
        self,
        channel: str,
        *,
        timeout: float = 300.0,
        sim_time: Any | None = None,
        waiter: str = "",
    ) -> dict[str, Any]:
        """Pop the next message from ``channel`` (blocking until available or timeout)."""
        ch = str(channel).strip()
        if not ch:
            raise ValueError("fleet.wait_signal requires non-empty channel")
        t0 = self._now(sim_time)
        with self._cond:
            while True:
                if self._aborted:
                    raise FleetAbortError(f"Fleet aborted while waiting on {ch!r}: {self._abort_reason}")
                q = self._channels.get(ch)
                if q:
                    msg = q.popleft()
                    self._events.append(
                        {
                            "t": self._now(sim_time),
                            "op": "recv",
                            "channel": ch,
                            "waiter": waiter,
                            "payload": msg,
                        }
                    )
                    return dict(msg)
                if timeout >= 0.0 and (self._now(sim_time) - t0) >= float(timeout):
                    raise TimeoutError(
                        f"fleet.wait_signal({ch!r}) timed out after {timeout:.1f}s (waiter={waiter!r})"
                    )
                self._cond.wait(timeout=0.05)

    def acquire(
        self,
        resource: str,
        *,
        owner: str,
        timeout: float = 300.0,
        sim_time: Any | None = None,
    ) -> None:
        """Acquire a named zone/station mutex (re-entrant for the same ``owner``)."""
        res = str(resource).strip()
        own = str(owner).strip() or "robot"
        if not res:
            raise ValueError("fleet.acquire requires non-empty resource")
        t0 = self._now(sim_time)
        with self._cond:
            while True:
                if self._aborted:
                    raise FleetAbortError(
                        f"Fleet aborted while acquiring {res!r}: {self._abort_reason}"
                    )
                cur = self._lock_owner.get(res)
                if cur is None or cur == own:
                    self._lock_owner[res] = own
                    self._lock_depth[(res, own)] += 1
                    self._events.append(
                        {"t": self._now(sim_time), "op": "acquire", "resource": res, "owner": own}
                    )
                    return
                if timeout >= 0.0 and (self._now(sim_time) - t0) >= float(timeout):
                    raise TimeoutError(
                        f"fleet.acquire({res!r}) timed out after {timeout:.1f}s "
                        f"(owner={own!r}, held_by={cur!r})"
                    )
                self._cond.wait(timeout=0.05)

    def release(self, resource: str, *, owner: str) -> None:
        """Release a named mutex previously acquired by ``owner``."""
        res = str(resource).strip()
        own = str(owner).strip() or "robot"
        if not res:
            raise ValueError("fleet.release requires non-empty resource")
        with self._cond:
            cur = self._lock_owner.get(res)
            if cur != own:
                return
            key = (res, own)
            depth = self._lock_depth.get(key, 1) - 1
            if depth <= 0:
                self._lock_depth.pop(key, None)
                self._lock_owner.pop(res, None)
            else:
                self._lock_depth[key] = depth
            self._events.append(
                {"t": self._now(), "op": "release", "resource": res, "owner": own}
            )
            self._cond.notify_all()

    def release_all_for(self, owner: str) -> list[str]:
        """Release every mutex currently held by ``owner`` (safe worker teardown)."""
        own = str(owner).strip()
        released: list[str] = []
        with self._cond:
            for res, cur in list(self._lock_owner.items()):
                if cur == own:
                    self._lock_owner.pop(res, None)
                    self._lock_depth.pop((res, own), None)
                    released.append(res)
            if released:
                self._cond.notify_all()
        return released

    def wait_barrier(
        self,
        name: str,
        *,
        count: int,
        owner: str,
        timeout: float = 300.0,
        sim_time: Any | None = None,
    ) -> None:
        """Block until ``count`` distinct robots arrive at barrier ``name``."""
        bname = str(name).strip()
        own = str(owner).strip() or f"tid-{threading.get_ident()}"
        n = int(count)
        if not bname or n < 1:
            raise ValueError(f"fleet.barrier requires non-empty name and count>=1, got {name!r}, {count!r}")
        t0 = self._now(sim_time)
        with self._cond:
            generations = self._barriers.setdefault(bname, [set()])
            gen_idx = len(generations) - 1
            arrived = generations[gen_idx]
            arrived.add(own)
            if len(arrived) >= n:
                generations.append(set())
                self._events.append(
                    {"t": self._now(sim_time), "op": "barrier_pass", "name": bname, "gen": gen_idx}
                )
                self._cond.notify_all()
                return
            while len(self._barriers[bname]) <= gen_idx + 1:
                if self._aborted:
                    raise FleetAbortError(
                        f"Fleet aborted at barrier {bname!r}: {self._abort_reason}"
                    )
                if timeout >= 0.0 and (self._now(sim_time) - t0) >= float(timeout):
                    raise TimeoutError(
                        f"fleet.barrier({bname!r}) timed out after {timeout:.1f}s "
                        f"({len(arrived)}/{n} arrived)"
                    )
                self._cond.wait(timeout=0.05)
