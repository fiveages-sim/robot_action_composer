"""Dex-hand queue skills: privileged HUG auto-grasp (``dex_hand.auto_grasp``) and
direct joint-space posture presets (``dex_hand.set_pose``).

Reuses motion ``ctx.interface`` (``send_left_hand_joint_positions`` /
``send_right_hand_joint_positions``) and per-robot ``grasp_generation.yaml``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
import time
from typing import Any

from robot_action_composer.motion_generation.sequence.cartesian_stages import (  # pyright: ignore[reportMissingImports]
    SendMode,
)
from robot_action_composer.task_runtime.context import QueueRuntimeContext
from robot_action_composer.task_runtime.registry import register_skill
from robot_action_composer.task_runtime.types import ExecutionMeta

# Default 12-DOF Xhand1 presets in xhand1_description joint order:
# [thumb1, thumb2, thumb3, index1, index2, index3, mid1, mid2, ring1, ring2, pinky1, pinky2]
XHAND1_POSE_PRESETS: dict[str, tuple[float, ...]] = {
    # All-zero open posture keeps thumb straight UP (+Z_tip) with zero inward palm protrusion.
    "open": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    "open_flat": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    # Firm flat-palm finger curl + thumb wrap for bimanual rigid/soft parcel clamping (sustains normal force during flips).
    "palm_clamp": (0.45, 0.30, 0.35, 0.00, 0.35, 0.25, 0.35, 0.25, 0.35, 0.25, 0.35, 0.25),
    "clamp": (0.45, 0.30, 0.35, 0.00, 0.35, 0.25, 0.35, 0.25, 0.35, 0.25, 0.35, 0.25),
    "power_grasp": (1.40, 0.66, 0.85, 0.00, 1.20, 0.80, 1.20, 0.80, 1.20, 0.80, 1.20, 0.80),
    "close": (1.40, 0.66, 0.85, 0.00, 1.20, 0.80, 1.20, 0.80, 1.20, 0.80, 1.20, 0.80),
    "pinch_edge": (1.45, 0.45, 0.55, 0.00, 0.75, 0.55, 0.75, 0.55, 0.20, 0.15, 0.20, 0.15),
    # Arched-claw single-hand presets (22.2 cm level opening -> deep straight-pinch grasp, PhysX-verified for 8.5-15 cm boxes).
    "claw_open": (1.60, -0.68, 0.15, 0.00, 0.55, 0.30, 0.55, 0.30, 0.55, 0.30, 0.55, 0.30),
    "claw_grasp": (1.60, 0.50, 0.45, 0.00, 1.05, 0.50, 1.05, 0.50, 1.05, 0.50, 1.05, 0.50),
    "claw_pinch": (1.60, 0.65, 0.60, 0.00, 1.25, 0.65, 1.25, 0.65, 1.25, 0.65, 1.25, 0.65),
    # Flat rigid 4-finger paddle with thumb tucked cleanly against palm for direct tabletop sweep push.
    "sweep_blade": (1.40, 0.55, 0.55, 0.00, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05),
}


def _default_meta(ctx: QueueRuntimeContext) -> ExecutionMeta:
    return ExecutionMeta(
        send_mode=SendMode.STAMPED if getattr(ctx, "use_stamped", True) else SendMode.UNSTAMPED,
        frame_id=getattr(ctx, "frame_id", "arm_base"),
        warn_prefix="dex_hand",
    )


def _resolve_workspace(params: Mapping[str, Any]) -> Path:
    raw = params.get("workspace")
    if raw:
        return Path(str(raw)).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "robots").is_dir():
        return cwd
    # FaSim USD project workspace (``env/`` + robot.yaml); its robot.yaml points at
    # the shared profiles, so grasp_generation.yaml is still reachable.
    if (cwd / "env").is_dir() and (cwd / "robot.yaml").is_file():
        return cwd
    for parent in cwd.parents:
        robots = parent / "robots"
        if robots.is_dir() and any(robots.glob("**/grasp_generation.yaml")):
            return parent
        if (parent / "env").is_dir() and (parent / "robot.yaml").is_file():
            return parent
    return cwd


def _resolve_robot_key(params: Mapping[str, Any], workspace: Path) -> str:
    key = str(params.get("robot_key") or "").strip()
    if key:
        return key
    from robot_action_composer.grasp_generation.config import discover_grasp_robots

    robots = discover_grasp_robots(workspace)
    if len(robots) == 1:
        return next(iter(robots.keys()))
    if "fiveages_w2" in robots:
        return "fiveages_w2"
    known = ", ".join(sorted(robots)) or "(none)"
    raise ValueError(
        "dex_hand.auto_grasp requires params.robot_key "
        f"(or a single grasp_generation.yaml under workspace/robots/). known={known}"
    )


def _apply_object_params(
    cfg: Any,
    params: Mapping[str, Any],
) -> tuple[Any, str]:
    """Return (cfg, object_key); inline prims patch or create a catalog entry."""
    object_key = str(params.get("object_key") or "").strip()
    pose_prim = str(params.get("pose_prim") or "").strip()
    placement_in = str(params.get("placement_prim") or "").strip()
    click_prim = str(params.get("click_prim") or "").strip()
    click_offset = params.get("click_offset", params.get("click_offset_m"))

    has_inline = bool(pose_prim or placement_in or click_prim or click_offset is not None)
    if object_key and not has_inline:
        return cfg, object_key
    if not object_key and not pose_prim:
        raise ValueError(
            "dex_hand.auto_grasp needs params.object_key "
            "(from grasp_objects) or params.pose_prim"
        )

    key = object_key or "_task_inline"
    base: dict[str, Any] = {}
    prev = (cfg.grasp_objects or {}).get(key)
    if isinstance(prev, Mapping):
        base = dict(prev)
    if pose_prim:
        base["pose_prim"] = pose_prim
    if placement_in:
        base["placement_prim"] = placement_in
    elif pose_prim and "placement_prim" not in base:
        base["placement_prim"] = pose_prim
    if click_prim:
        base["click_prim"] = click_prim
    if click_offset is not None:
        base["click_offset"] = list(click_offset)
    if not str(base.get("pose_prim") or "").strip():
        raise ValueError("dex_hand.auto_grasp: pose_prim missing after merge")
    base.setdefault("placement_prim", base["pose_prim"])

    objs = dict(cfg.grasp_objects or {})
    objs[key] = base
    return replace(cfg, grasp_objects=objs), key


def skill_auto_grasp(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """Privileged HUG grasp: capture → UV → propose → wrist → retarget → close.

    params:
        robot_key (str): ``robots/<key>/grasp_generation.yaml``（可省略若 workspace 仅一台）。
        object_key (str): ``grasp_objects`` 键；或与 ``pose_prim`` 二选一 / 组合覆盖。
        pose_prim / placement_prim / click_prim / click_offset: 任务级物体覆盖。
        arm / close_executor / squeeze_amount: 可选覆盖 yaml。
        workspace (str): 含 ``robots/`` 的根（默认 ``cwd``，通常 ``examples/IsaacSim``）。
        dry_run (bool): 只 propose + dry plan。
        do_close (bool): 默认 True；False 则只跟腕。
    """
    from robot_action_composer.grasp_generation.auto_grasp import run_auto_grasp
    from robot_action_composer.grasp_generation.config import load_grasp_config

    workspace = _resolve_workspace(params)
    robot_key = _resolve_robot_key(params, workspace)

    overrides: dict[str, Any] = {}
    if params.get("arm") is not None:
        overrides["arm"] = str(params["arm"]).lower()
    if params.get("close_executor") is not None:
        overrides["close_executor"] = str(params["close_executor"]).upper()
    if params.get("squeeze_amount") is not None:
        overrides["squeeze_amount"] = float(params["squeeze_amount"])

    cfg = load_grasp_config(
        workspace=workspace,
        robot_key=robot_key,
        overrides=overrides or None,
    )
    cfg, object_key = _apply_object_params(cfg, params)

    dry_run = bool(params.get("dry_run", False))
    do_close = bool(params.get("do_close", True))
    execute = not dry_run

    print(
        f"[dex_hand] auto_grasp robot={robot_key!r} object={object_key!r} "
        f"workspace={workspace} dry_run={dry_run} do_close={do_close}"
    )
    from robot_action_composer.grasp_generation.preflight import warn_grasp_readiness

    warn_grasp_readiness(workspace, cfg, command="auto")

    result = run_auto_grasp(
        cfg=cfg,
        workspace=workspace,
        object_key=object_key,
        interface=ctx.interface,
        execute=execute,
        dry_run=dry_run,
        do_close=do_close and execute,
        status=lambda msg: print(f"[dex_hand] {msg}"),
    )
    if not result.ok:
        raise RuntimeError(f"dex_hand.auto_grasp failed: {result.message}")

    print(
        f"[dex_hand] OK UV=({result.u_norm:.3f},{result.v_norm:.3f}) "
        f"pose={result.pose_method} — {result.message}"
    )
    ctx.scratch_put(
        "dex_hand.last_auto_grasp",
        {
            "object_key": result.object_key,
            "u_norm": result.u_norm,
            "v_norm": result.v_norm,
            "proposal": str(result.proposal_path) if result.proposal_path else None,
            "plan": str(result.plan_path) if result.plan_path else None,
            "message": result.message,
        },
    )
    return [], _default_meta(ctx)


def _coerce_joint_vector(raw: Any, *, label: str) -> list[float]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise ValueError(f"{label} must be a non-empty list of floats, got {raw!r}")
    return [float(v) for v in raw]


def _resolve_named_pose_vector(
    pose_name: str,
    custom_poses: Any,
) -> list[float]:
    key = str(pose_name or "").strip().lower()
    if isinstance(custom_poses, Mapping):
        for k, v in custom_poses.items():
            if str(k).strip().lower() == key:
                return _coerce_joint_vector(v, label=f"dex_hand.set_pose.poses.{k}")
    if key in XHAND1_POSE_PRESETS:
        return list(XHAND1_POSE_PRESETS[key])
    known = ", ".join(sorted(XHAND1_POSE_PRESETS))
    raise ValueError(f"dex_hand.set_pose: unknown pose preset {key!r}; built-ins: {known}")


def _resolve_hand_pose_positions(
    params: Mapping[str, Any],
    *,
    side: str,
) -> list[float]:
    side_key = f"{side}_positions"
    if params.get(side_key) is not None:
        return _coerce_joint_vector(params[side_key], label=f"dex_hand.set_pose.{side_key}")
    if params.get("positions") is not None:
        return _coerce_joint_vector(params["positions"], label="dex_hand.set_pose.positions")

    side_pose_key = f"{side}_pose"
    pose_name = str(params.get(side_pose_key) or params.get("pose") or "").strip().lower()
    if not pose_name:
        raise ValueError(
            "dex_hand.set_pose requires 'pose', 'positions', or per-side "
            f"'{side_pose_key}'/'{side_key}'"
        )

    return _resolve_named_pose_vector(pose_name, params.get("poses"))


def _sleep_ctx(ctx: QueueRuntimeContext, sec: float) -> None:
    if sec <= 0.0:
        return
    sim_time = getattr(ctx, "sim_time", None)
    if sim_time is not None and callable(getattr(sim_time, "sleep", None)):
        sim_time.sleep(sec)
    else:
        time.sleep(sec)


def _read_last_side_positions(ctx: QueueRuntimeContext, side: str) -> list[float] | None:
    getter = getattr(ctx, "scratch_get", None)
    prev = getter("dex_hand.last_set_pose", None) if callable(getter) else None
    if prev is None:
        sc = getattr(ctx, "scratch", None)
        if isinstance(sc, Mapping):
            prev = sc.get("dex_hand.last_set_pose")
    if isinstance(prev, Mapping):
        by_side = prev.get("by_side") or prev.get("positions")
        if isinstance(by_side, Mapping):
            raw = by_side.get(side)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
                return [float(v) for v in raw]
    return None


def skill_set_pose(
    ctx: QueueRuntimeContext, params: Mapping[str, Any]
) -> tuple[list[Any], ExecutionMeta]:
    """Command 12-DOF (or N-DOF) dexterous-hand target joint positions directly.

    params:
        arm (str): ``"left"`` | ``"right"`` | ``"both"`` (default ``"both"``).
        pose (str): Built-in or custom preset name (e.g. ``open_flat``, ``palm_clamp``,
            ``claw_open``, ``claw_grasp``, ``claw_pinch``, ``sweep_blade``).
            Optional per-side ``left_pose`` / ``right_pose``.
        positions (list[float]): Explicit joint vector overriding ``pose``.
            Optional per-side ``left_positions`` / ``right_positions``.
        poses (dict[str, list[float]]): Optional task-level custom preset table.
        ramp_s (float): Optional smooth linear interpolation duration in seconds
            from ``from_pose`` / previous commanded side posture (default ``0.0``).
        ramp_steps (int): Number of interpolation steps when ``ramp_s > 0`` (default ``8``).
        from_pose (str): Optional starting preset name for ramping (per-side ``left_from_pose`` / ``right_from_pose``).
        wait_s (float): Settle wait after publishing final target positions (default ``0.45``).
    """
    arm = str(params.get("arm") or "both").strip().lower()
    if arm not in ("left", "right", "both"):
        raise ValueError(f"dex_hand.set_pose: arm must be 'left', 'right', or 'both', got {arm!r}")

    wait_s = max(0.0, float(params.get("wait_s", 0.45)))
    ramp_s = max(0.0, float(params.get("ramp_s", 0.0)))
    ramp_steps = max(1, int(params.get("ramp_steps", 8)))
    sides = ("left", "right") if arm == "both" else (arm,)
    iface = ctx.interface
    targets: dict[str, list[float]] = {}
    send_fns: dict[str, Any] = {}
    starts: dict[str, list[float] | None] = {}

    for side in sides:
        q = _resolve_hand_pose_positions(params, side=side)
        fn_name = "send_left_hand_joint_positions" if side == "left" else "send_right_hand_joint_positions"
        fn = getattr(iface, fn_name, None)
        if not callable(fn):
            raise TypeError(f"dex_hand.set_pose: interface missing {fn_name}()")
        targets[side] = q
        send_fns[side] = fn
        if ramp_s > 0.0:
            fp = str(params.get(f"{side}_from_pose") or params.get("from_pose") or "").strip()
            q0 = _resolve_named_pose_vector(fp, params.get("poses")) if fp else _read_last_side_positions(ctx, side)
            starts[side] = q0 if (q0 is not None and len(q0) == len(q)) else None
        else:
            starts[side] = None

    if ramp_s > 0.0 and any(starts[s] is not None for s in sides):
        dt = ramp_s / float(ramp_steps)
        for step_idx in range(1, ramp_steps + 1):
            alpha = float(step_idx) / float(ramp_steps)
            for side in sides:
                q1 = targets[side]
                q0 = starts[side]
                if q0 is None:
                    q_cmd = q1
                else:
                    q_cmd = [q0[i] + alpha * (q1[i] - q0[i]) for i in range(len(q1))]
                send_fns[side](q_cmd)
            _sleep_ctx(ctx, dt)
    else:
        for side in sides:
            send_fns[side](targets[side])

    pose_label = str(params.get("pose") or "custom").strip()
    ramp_tag = f" ramp={ramp_s:.2f}s/{ramp_steps}" if ramp_s > 0.0 else ""
    print(f"[dex_hand] set_pose arm={arm} pose={pose_label!r} dof={len(next(iter(targets.values())))}{ramp_tag} wait={wait_s:.2f}s")

    # Preserve per-side history across single-arm calls so subsequent ramps know each hand's previous posture.
    prev_by_side: dict[str, list[float]] = {}
    for s in ("left", "right"):
        prev_q = _read_last_side_positions(ctx, s)
        if prev_q is not None:
            prev_by_side[s] = prev_q
    prev_by_side.update(targets)
    ctx.scratch_put(
        "dex_hand.last_set_pose",
        {"arm": arm, "pose": pose_label, "positions": targets, "by_side": prev_by_side},
    )

    _sleep_ctx(ctx, wait_s)
    return [], _default_meta(ctx)


def _register() -> None:
    register_skill("dex_hand.auto_grasp", skill_auto_grasp)
    register_skill("dex_hand.set_pose", skill_set_pose)


_register()
