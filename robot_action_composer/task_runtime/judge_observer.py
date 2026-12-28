"""Non-blocking observation windows for :class:`TaskQueueJudge`.

The task queue must never wait for the judge.  Rules that need the target object to
come to rest (``place`` / ``rotation`` with ``wait_until_settled``) are expressed as a
bounded-time temporal condition anchored at the block end ``t0`` (STL-like
``F[0,T] G[0,tau] (static)``): an :class:`ObservationWindow` is fed pose samples by a
background :class:`JudgeWorker` and resolves as

* ``settled``   - object static for ``stable_samples`` consecutive samples,
* ``timeout``   - ``timeout_s`` of sim time elapsed without settling,
* ``truncated`` - a later block started manipulating the same object,
* ``drain_cap`` / ``take_end`` - forced resolution (finalize wall cap / end of recording).

The same window state machine is reused offline by ``judge_rejudge`` on Pass-1
recordings, so online and offline verdicts share one definition.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]
Pose = tuple[Vec3, QuatXyzw]

SETTLE_POLICIES = frozenset({"warn", "fail", "ignore"})
NOT_SETTLED_CODE = "OBJECT_NOT_SETTLED"


def quat_geodesic_deg(q1: QuatXyzw, q2: QuatXyzw) -> float:
    n1 = math.sqrt(sum(c * c for c in q1)) or 1.0
    n2 = math.sqrt(sum(c * c for c in q2)) or 1.0
    dot = abs(sum(a * b for a, b in zip(q1, q2)) / (n1 * n2))
    return math.degrees(2.0 * math.acos(max(0.0, min(1.0, dot))))


@dataclass(frozen=True)
class SettleParams:
    """Window parameters parsed from a judge rule (same keys as the legacy blocking settle)."""

    timeout_s: float = 3.0
    poll_s: float = 0.10
    lin_tol_mps: float = 0.02
    ang_tol_dps: float = 4.0
    stable_samples: int = 2
    on_not_settled: str = "warn"

    @classmethod
    def from_rule_params(cls, params: Mapping[str, Any], *, default_poll_s: float = 0.10) -> SettleParams:
        policy = str(params.get("on_not_settled", "warn") or "warn").strip().lower()
        if policy not in SETTLE_POLICIES:
            raise ValueError(f"on_not_settled must be one of {sorted(SETTLE_POLICIES)}, got {policy!r}")
        return cls(
            timeout_s=max(0.0, float(params.get("settle_timeout_s", 3.0))),
            poll_s=max(0.02, float(params.get("settle_poll_s", default_poll_s))),
            lin_tol_mps=float(params.get("settle_obj_lin_vel_tol", 0.02)),
            ang_tol_dps=float(params.get("settle_obj_ang_vel_tol", 4.0)),
            stable_samples=max(1, int(params.get("settle_stable_samples", 2))),
            on_not_settled=policy,
        )


@dataclass
class ObservationWindow:
    """Bounded-time settle observation for one object prim (pure state machine)."""

    key: str
    prim_path: str
    t0: float
    params: SettleParams
    until_block: str | None = None
    payload: Any = None
    prev_t: float | None = None
    prev_pose: Pose | None = None
    last_t: float | None = None
    last_pose: Pose | None = None
    last_lin_mps: float | None = None
    last_ang_dps: float | None = None
    stable: int = 0
    samples: int = 0
    reason: str | None = None
    resolved_t: float | None = None

    @property
    def resolved(self) -> bool:
        return self.reason is not None

    def _resolve(self, reason: str, t: float) -> str:
        self.reason = reason
        self.resolved_t = t
        return reason

    def _ingest(self, t: float, pose: Pose | None) -> None:
        if pose is None:
            return
        if self.prev_pose is not None and self.prev_t is not None and (t - self.prev_t) > 1e-9:
            dt = t - self.prev_t
            (p0, q0), (p1, q1) = self.prev_pose, pose
            lin = math.dist(p0, p1) / dt
            ang = quat_geodesic_deg(q0, q1) / dt
            self.last_lin_mps, self.last_ang_dps = lin, ang
            if lin <= self.params.lin_tol_mps and ang <= self.params.ang_tol_dps:
                self.stable += 1
            else:
                self.stable = 0
        if self.prev_t is None or t > self.prev_t:
            self.prev_t, self.prev_pose = t, pose
        self.last_t, self.last_pose = t, pose
        self.samples += 1

    def update(self, t: float, pose: Pose | None) -> str | None:
        """Feed one ``(sim_time, pose)`` sample; return the resolution reason once resolved."""
        if self.reason is not None:
            return self.reason
        self._ingest(t, pose)
        if self.stable >= self.params.stable_samples:
            return self._resolve("settled", t)
        if (t - self.t0) >= self.params.timeout_s:
            return self._resolve("timeout", t)
        return None

    def truncate(self, t: float, pose: Pose | None) -> str:
        if self.reason is not None:
            return self.reason
        self._ingest(t, pose)
        if self.stable >= self.params.stable_samples:
            return self._resolve("settled", t)
        return self._resolve("truncated", t)

    def force(self, reason: str, t: float | None = None) -> str:
        if self.reason is not None:
            return self.reason
        return self._resolve(reason, t if t is not None else (self.last_t if self.last_t is not None else self.t0))

    def settle_info(self) -> dict[str, Any]:
        end_t = self.resolved_t if self.resolved_t is not None else self.last_t
        return {
            "reason": self.reason,
            "settled": self.reason == "settled",
            "waited_s": round(max(0.0, (end_t if end_t is not None else self.t0) - self.t0), 3),
            "samples": self.samples,
            "last_obj_v_mps": round(self.last_lin_mps, 4) if self.last_lin_mps is not None else None,
            "last_obj_w_dps": round(self.last_ang_dps, 2) if self.last_ang_dps is not None else None,
            "on_not_settled": self.params.on_not_settled,
            "timeout_s": self.params.timeout_s,
        }


def apply_settle_policy(
    status: str,
    failure_code: str | None,
    advice: str | None,
    summary: str,
    settle: Mapping[str, Any] | None,
) -> tuple[str, str | None, str | None, str]:
    """Downgrade/upgrade a verdict according to ``on_not_settled`` when the window did not settle."""
    if not settle or settle.get("settled", True) or settle.get("reason") is None:
        return status, failure_code, advice, summary
    policy = str(settle.get("on_not_settled") or "warn")
    if policy == "ignore" or status == "FAIL":
        return status, failure_code, advice, summary
    v = settle.get("last_obj_v_mps")
    w = settle.get("last_obj_w_dps")
    msg = (
        f"观察窗口 {settle.get('waited_s', 0.0):.2f}s 内物体未停稳 ({settle.get('reason')}; "
        f"v={v if v is not None else 'n/a'}m/s, w={w if w is not None else 'n/a'}deg/s)"
    )
    new_status = "FAIL" if policy == "fail" else ("WARN" if status == "PASS" else status)
    return new_status, NOT_SETTLED_CODE, msg, f"{summary} | {msg}"


ReadPosesFn = Callable[[Sequence[str]], Mapping[str, Pose]]
ResolveFn = Callable[[ObservationWindow], None]


class JudgeWorker:
    """Single background thread that runs deferred judge tasks and samples observation windows.

    Tasks run FIFO (so a block's pre-pose capture always precedes its evaluation).  Windows
    are sampled at the smallest ``poll_s`` of the pending windows using the *sim* clock;
    sampling only happens while windows are pending.
    """

    def __init__(
        self,
        *,
        now_fn: Callable[[], float],
        read_poses: ReadPosesFn,
        on_resolve: ResolveFn,
        on_tick: Callable[[], float | None] | None = None,
        name: str = "rac-judge-worker",
        wall_poll_s: float = 0.01,
    ) -> None:
        self._now = now_fn
        self._read_poses = read_poses
        self._on_resolve = on_resolve
        self._on_tick = on_tick
        self._name = name
        self._wall_poll_s = max(0.002, float(wall_poll_s))
        self._cv = threading.Condition()
        self._tasks: deque[Callable[[], None]] = deque()
        self._windows: list[ObservationWindow] = []
        self._tick_active = False
        self._last_tick_wall = 0.0
        self._tick_period_s = 0.20
        self._busy = False
        self._stop = False
        self._force_reason: str | None = None
        self._last_sample_t: float | None = None
        self._thread: threading.Thread | None = None
        self.rpc_calls = 0
        self.rpc_wall_s = 0.0
        self.max_rpc_wall_s = 0.0

    # ---- producer side (queue threads) -------------------------------------------------
    def start(self) -> None:
        with self._cv:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
            self._thread.start()

    def submit(self, fn: Callable[[], None]) -> None:
        with self._cv:
            self._tasks.append(fn)
            self._cv.notify_all()

    def add_window(self, window: ObservationWindow) -> None:
        with self._cv:
            self._windows.append(window)
            self._cv.notify_all()

    def pending_windows(self) -> list[ObservationWindow]:
        with self._cv:
            return list(self._windows)

    def set_tick_active(self, active: bool, *, period_s: float = 0.20) -> None:
        with self._cv:
            self._tick_active = bool(active)
            self._tick_period_s = max(0.02, float(period_s))
            self._cv.notify_all()

    def is_idle(self) -> bool:
        with self._cv:
            return not self._tasks and not self._windows and not self._busy

    def wait_idle(self, timeout_wall: float | None = None) -> bool:
        deadline = None if timeout_wall is None else time.monotonic() + max(0.0, timeout_wall)
        with self._cv:
            while self._tasks or self._windows or self._busy:
                rem = None if deadline is None else deadline - time.monotonic()
                if rem is not None and rem <= 0.0:
                    return False
                self._cv.wait(timeout=0.05 if rem is None else min(0.05, rem))
            return True

    def wait_tasks(self, timeout_wall: float | None = None) -> bool:
        """Wait until the FIFO task queue is empty (windows may still be pending)."""
        deadline = None if timeout_wall is None else time.monotonic() + max(0.0, timeout_wall)
        with self._cv:
            while self._tasks or self._busy:
                rem = None if deadline is None else deadline - time.monotonic()
                if rem is not None and rem <= 0.0:
                    return False
                self._cv.wait(timeout=0.05 if rem is None else min(0.05, rem))
            return True

    def drain(self, timeout_wall: float) -> bool:
        """Wait for all tasks/windows; force-resolve remaining windows after ``timeout_wall``."""
        if self._thread is None:
            self._run_inline_drain("drain_cap")
            return True
        ok = self.wait_idle(timeout_wall)
        if not ok:
            with self._cv:
                self._force_reason = "drain_cap"
                self._cv.notify_all()
            self.wait_idle(5.0)
        return ok

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=2.0)

    # ---- worker side -------------------------------------------------------------------
    def _run_inline_drain(self, reason: str) -> None:
        while True:
            with self._cv:
                task = self._tasks.popleft() if self._tasks else None
            if task is None:
                break
            self._safe(task)
        with self._cv:
            wins = list(self._windows)
            self._windows.clear()
        for w in wins:
            w.force(reason)
            self._safe(lambda w=w: self._on_resolve(w))

    @staticmethod
    def _safe(fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"[Judge] WARN async task failed: {exc}")

    def _timed_read(self, prims: Sequence[str]) -> Mapping[str, Pose]:
        t0 = time.monotonic()
        try:
            return self._read_poses(prims) or {}
        except Exception:  # noqa: BLE001
            return {}
        finally:
            dt = time.monotonic() - t0
            self.rpc_calls += 1
            self.rpc_wall_s += dt
            self.max_rpc_wall_s = max(self.max_rpc_wall_s, dt)

    def truncate_matching(self, predicate: Callable[[ObservationWindow], bool]) -> None:
        """Worker-thread task: sample & truncate windows matching ``predicate``."""
        with self._cv:
            hits = [w for w in self._windows if predicate(w)]
        if not hits:
            return
        now = float(self._now())
        poses = self._timed_read(list(dict.fromkeys(w.prim_path for w in hits)))
        for w in hits:
            w.truncate(now, poses.get(w.prim_path))
            with self._cv:
                if w in self._windows:
                    self._windows.remove(w)
            self._safe(lambda w=w: self._on_resolve(w))

    def _sample_windows(self, force_reason: str | None) -> None:
        with self._cv:
            wins = list(self._windows)
        if not wins:
            return
        now = float(self._now())
        poll = min(w.params.poll_s for w in wins)
        due = force_reason is not None or self._last_sample_t is None or (now - self._last_sample_t) >= poll - 1e-6
        resolved: list[ObservationWindow] = []
        if due:
            self._last_sample_t = now
            poses = self._timed_read(list(dict.fromkeys(w.prim_path for w in wins if w.prim_path)))
            for w in wins:
                if w.update(now, poses.get(w.prim_path)) is not None:
                    resolved.append(w)
        if force_reason is not None:
            for w in wins:
                if not w.resolved:
                    w.force(force_reason, now)
                    resolved.append(w)
        if resolved:
            with self._cv:
                for w in resolved:
                    if w in self._windows:
                        self._windows.remove(w)
            for w in resolved:
                self._safe(lambda w=w: self._on_resolve(w))

    def _loop(self) -> None:
        while True:
            with self._cv:
                while (
                    not self._tasks
                    and not self._windows
                    and not self._tick_active
                    and not self._stop
                    and self._force_reason is None
                ):
                    self._cv.wait()
                if self._stop and not self._tasks and not self._windows:
                    self._cv.notify_all()
                    return
                task = self._tasks.popleft() if self._tasks else None
                force_reason = self._force_reason if task is None else None
                if force_reason is not None:
                    self._force_reason = None
                tick_active = self._tick_active and (self._on_tick is not None)
                tick_period = self._tick_period_s
                self._busy = True
            try:
                if task is not None:
                    self._safe(task)
                    continue
                self._sample_windows(force_reason)
                if tick_active and self._on_tick is not None:
                    now_wall = time.monotonic()
                    if (now_wall - self._last_tick_wall) >= tick_period - 1e-4:
                        self._last_tick_wall = now_wall
                        next_p = self._on_tick()
                        with self._cv:
                            if next_p is None:
                                self._tick_active = False
                            else:
                                self._tick_period_s = max(0.02, float(next_p))
            finally:
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()
            with self._cv:
                if not self._tasks and (self._windows or self._tick_active) and not self._stop and self._force_reason is None:
                    wait_s = self._wall_poll_s if self._windows else min(0.05, self._tick_period_s)
                    self._cv.wait(timeout=wait_s)
                elif self._stop and self._windows and not self._tasks:
                    # Stop requested with windows still open: resolve them immediately.
                    self._force_reason = self._force_reason or "drain_cap"


__all__ = [
    "NOT_SETTLED_CODE",
    "SETTLE_POLICIES",
    "JudgeWorker",
    "ObservationWindow",
    "SettleParams",
    "apply_settle_policy",
    "quat_geodesic_deg",
]
