"""Multi-robot fleet coordination skills (``fleet.*``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from robot_action_composer.motion_generation.sequence.cartesian_stages import (
    SendMode,
    StageTarget,
)
from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.log_utils import log_detail, log_sub
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.types import ExecutionMeta


def _fleet_meta(ctx: QueueRuntimeContext, name: str) -> ExecutionMeta:
    fid = str(getattr(ctx, "frame_id", "") or "base_footprint").strip()
    return ExecutionMeta(
        send_mode=SendMode.UNSTAMPED,
        frame_id=fid,
        warn_prefix=f"Fleet {name}",
    )


def _require_fleet(ctx: QueueRuntimeContext, skill_name: str) -> Any | None:
    fleet = getattr(ctx, "fleet", None)
    if fleet is None:
        # Standalone single-robot run (outside fleet runner): treat fleet.* as no-op when allowed!
        return None
    return fleet


def _robot_id(ctx: QueueRuntimeContext) -> str:
    return str(getattr(ctx, "robot_id", "") or "robot").strip()


def skill_fleet_signal(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Post a signal (with optional payload dict) to a named fleet channel."""
    channel = str(params.get("channel") or "").strip()
    if not channel:
        raise ValueError("fleet.signal requires non-empty params.channel")
    payload = params.get("payload")
    if payload is not None and not isinstance(payload, Mapping):
        raise TypeError(f"fleet.signal params.payload must be a mapping, got {type(payload).__name__}")
    fleet = _require_fleet(ctx, "fleet.signal")
    if fleet is None:
        log_detail(f"[Fleet:standalone] signal({channel!r}) skipped (no fleet coordinator)")
        return [], _fleet_meta(ctx, "signal")
    rid = _robot_id(ctx)
    fleet.signal(channel, payload=dict(payload or {}), sender=rid)
    log_sub(f"[{rid}] fleet.signal -> {channel!r} payload={dict(payload or {})}")
    return [], _fleet_meta(ctx, "signal")


def skill_fleet_wait_signal(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Wait until a signal arrives on ``channel`` (no-op in standalone mode unless strict=true)."""
    channel = str(params.get("channel") or "").strip()
    if not channel:
        raise ValueError("fleet.wait_signal requires non-empty params.channel")
    timeout = float(params.get("timeout", 300.0))
    fleet = _require_fleet(ctx, "fleet.wait_signal")
    if fleet is None:
        if bool(params.get("strict", False)):
            raise RuntimeError(f"fleet.wait_signal({channel!r}) requires an active FleetCoordinator")
        log_detail(f"[Fleet:standalone] wait_signal({channel!r}) bypassed (no fleet coordinator)")
        return [], _fleet_meta(ctx, "wait_signal")

    rid = _robot_id(ctx)
    log_sub(f"[{rid}] fleet.wait_signal <- waiting on {channel!r} (timeout={timeout:.0f}s)")
    msg = fleet.wait_signal(channel, timeout=timeout, sim_time=ctx.sim_time, waiter=rid)

    bind = params.get("bind")
    if isinstance(bind, Mapping):
        for payload_key, scratch_key in bind.items():
            if payload_key in msg:
                ctx.scratch_put(str(scratch_key), msg[payload_key])
    active_key_field = str(params.get("set_active_object_from") or "").strip()
    if active_key_field and active_key_field in msg:
        ctx.active_object = str(msg[active_key_field])

    log_sub(f"[{rid}] fleet.wait_signal <- received {channel!r} payload={msg}")
    return [], _fleet_meta(ctx, "wait_signal")


def skill_fleet_acquire(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Acquire exclusive ownership of a named spatial zone or station mutex."""
    resource = str(params.get("resource") or "").strip()
    if not resource:
        raise ValueError("fleet.acquire requires non-empty params.resource")
    timeout = float(params.get("timeout", 300.0))
    fleet = _require_fleet(ctx, "fleet.acquire")
    if fleet is None:
        log_detail(f"[Fleet:standalone] acquire({resource!r}) bypassed")
        return [], _fleet_meta(ctx, "acquire")
    rid = _robot_id(ctx)
    log_sub(f"[{rid}] fleet.acquire -> requesting {resource!r}")
    fleet.acquire(resource, owner=rid, timeout=timeout, sim_time=ctx.sim_time)
    log_sub(f"[{rid}] fleet.acquire -> acquired {resource!r}")
    return [], _fleet_meta(ctx, "acquire")


def skill_fleet_release(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Release exclusive ownership of a named spatial zone or station mutex."""
    resource = str(params.get("resource") or "").strip()
    if not resource:
        raise ValueError("fleet.release requires non-empty params.resource")
    fleet = _require_fleet(ctx, "fleet.release")
    if fleet is None:
        return [], _fleet_meta(ctx, "release")
    rid = _robot_id(ctx)
    fleet.release(resource, owner=rid)
    log_sub(f"[{rid}] fleet.release -> released {resource!r}")
    return [], _fleet_meta(ctx, "release")


def skill_fleet_barrier(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[StageTarget], ExecutionMeta]:
    """Synchronize ``count`` robots at a named barrier."""
    name = str(params.get("name") or "").strip()
    count = int(params.get("count", 0))
    timeout = float(params.get("timeout", 300.0))
    if not name or count < 1:
        raise ValueError("fleet.barrier requires non-empty params.name and params.count >= 1")
    fleet = _require_fleet(ctx, "fleet.barrier")
    if fleet is None:
        return [], _fleet_meta(ctx, "barrier")
    rid = _robot_id(ctx)
    log_sub(f"[{rid}] fleet.barrier -> waiting at {name!r} (count={count})")
    fleet.wait_barrier(name, count=count, owner=rid, timeout=timeout, sim_time=ctx.sim_time)
    log_sub(f"[{rid}] fleet.barrier -> passed {name!r}")
    return [], _fleet_meta(ctx, "barrier")


def register_fleet_skills() -> None:
    register_skill("fleet.signal", skill_fleet_signal)
    register_skill("fleet.wait_signal", skill_fleet_wait_signal)
    register_skill("fleet.acquire", skill_fleet_acquire)
    register_skill("fleet.release", skill_fleet_release)
    register_skill("fleet.barrier", skill_fleet_barrier)


register_fleet_skills()
