"""Prim-based single and dual groove skills."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import robot_action_composer.task_runtime.skills  # noqa: F401
import robot_action_composer.task_runtime.skills.groove as groove
from robot_action_composer.task_runtime.registry import get_skill

class _Clock:
    def __init__(self) -> None:
        self.slept: list[float] = []

    def sleep(self, s: float) -> None:
        self.slept.append(s)

    def now_seconds(self) -> float:
        return sum(self.slept)


def _ctx():
    return SimpleNamespace(
        interface=SimpleNamespace(), sim_time=_Clock(), scratch={},
        use_stamped=True, frame_id="base_footprint",
        gripper_open=1.0, gripper_closed=0.0,
    )


def test_registered_composite_groove_skills() -> None:
    assert get_skill("single_arm.groove.pick") is groove.groove_pick_full
    assert get_skill("single_arm.groove.lift_pull") is groove.lift_pull


def test_groove_pick_opens_then_waits_before_planning(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget, SendMode, StageTarget,
    )
    from robot_action_composer.task_runtime.types import ExecutionMeta, SkillPlan

    ctx = _ctx()
    ctx.objects = {"crate": {"object_prim_path": "/World/crate"}}
    ctx.gripper_open = 1.0
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    open_stage = StageTarget(name="open", right=ArmTarget(pose=None, gripper=1.0))
    pick_stage = StageTarget(name="pick", right=ArmTarget(pose=None, gripper=0.0))
    moves = []
    pick_args = []
    waited = []

    monkeypatch.setattr(groove, "require_tracking_state", lambda *_a: None)
    monkeypatch.setattr(groove, "skill_move_relative", lambda _ctx, args: (moves.append(dict(args)) or [open_stage], meta))
    monkeypatch.setattr(groove, "wait_gripper_state", lambda *_a: (waited.append(_a[1:]) or (True, 0.1)))
    monkeypatch.setattr(groove, "skill_pick", lambda _ctx, args: (pick_args.append(dict(args)) or ([pick_stage], meta)))

    plan = get_skill("single_arm.groove.pick")(
        ctx,
        {
            "arm": "right",
            "object_key": "crate",
            "grasp_prim_path": "/World/crate/groove_g_negx",
            "open_threshold": 0.98,
            "open_timeout": 2.0,
        },
    )
    assert plan.stages == [open_stage]
    assert open_stage.skip_arrival_check is True
    next_plan = plan.replan()
    assert next_plan.stages == [pick_stage]
    assert next_plan.meta.settle_check == (0.25, 0.001)
    assert moves[0]["gripper"] == 1.0
    assert waited == [("gripper_open", ("right",), 0.98, 2.0)]
    assert pick_args[0]["grasp_prim_path"] == "/World/crate/groove_g_negx"


def test_groove_lift_pull_plans_pull_after_lift_and_does_not_compensate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget, SendMode, StageTarget,
    )
    from robot_action_composer.sim_backend import base as sim_base
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.objects = {"crate": {"object_prim_path": "/World/crate"}}
    ctx.scratch["groove_closed"] = "/World/crate"
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    calls = []

    def fake_move(_ctx, args):
        calls.append(dict(args))
        return [StageTarget(name="relative", right=ArmTarget(pose=Pose(), gripper=None))], meta

    class Backend:
        poses = iter([
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.027),
            (0.0, -0.20, 0.027),
        ])

        def get_entity_poses_world(self, paths):
            path, = paths
            position = next(self.poses)
            return {path: (position, (0.0, 0.0, 0.0, 1.0), 0.0)}

    monkeypatch.setattr(groove, "require_tracking_state", lambda *_a: None)
    monkeypatch.setattr(groove, "skill_move_relative", fake_move)
    monkeypatch.setattr(sim_base, "get_sim_backend", lambda: Backend())

    plan = get_skill("single_arm.groove.lift_pull")(
        ctx,
        {
            "arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/G",
            "motion_frame_id": "base_footprint", "min_actual_lift_mm": 15.0,
            "lift_position_delta": [0.0, 0.0, 0.027], "pull_position_delta": [0.0, -0.20, 0.0],
        },
    )
    assert plan.stages[0].name == "Groove-Lift"
    pull_plan = plan.replan()
    assert pull_plan.stages[0].name == "Groove-PullOut"
    assert calls[0]["position_delta"] == [0.0, 0.0, 0.027]
    assert calls[1]["position_delta"] == [0.0, -0.20, 0.0]
    assert pull_plan.replan() == []
    assert "groove_closed" not in ctx.scratch
    assert calls[0]["gripper"] == 0.0


def test_groove_lift_pull_keeps_jaws_open_after_open_pick(monkeypatch: pytest.MonkeyPatch) -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import ArmTarget, SendMode, StageTarget
    from robot_action_composer.sim_backend import base as sim_base
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.objects = {"crate": {"object_prim_path": "/World/crate"}}
    ctx.gripper_open, ctx.gripper_closed = 1.0, 0.0
    ctx.scratch["groove_open"] = "/World/crate"
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    calls = []

    def fake_move(_ctx, args):
        calls.append(dict(args))
        return [StageTarget(name="relative", right=ArmTarget(pose=Pose(), gripper=None))], meta

    class Backend:
        poses = iter([(0.0, 0.0, 0.0), (0.0, 0.0, 0.05), (0.0, -0.2, 0.05)])

        def get_entity_poses_world(self, paths):
            path, = paths
            return {path: (next(self.poses), (0.0, 0.0, 0.0, 1.0), 0.0)}

    monkeypatch.setattr(groove, "require_tracking_state", lambda *_a: None)
    monkeypatch.setattr(groove, "skill_move_relative", fake_move)
    monkeypatch.setattr(sim_base, "get_sim_backend", lambda: Backend())
    plan = groove.lift_pull(ctx, {
        "arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/G",
        "lift_position_delta": [0.0, 0.0, 0.05], "pull_position_delta": [0.0, -0.20, 0.0],
    })
    plan.replan()
    assert [call["gripper"] for call in calls] == [1.0, 1.0]


@pytest.mark.parametrize("rise", [0.0125, 0.0])
def test_groove_lift_pull_default_only_reports_rise(monkeypatch: pytest.MonkeyPatch, rise) -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import ArmTarget, SendMode, StageTarget
    from robot_action_composer.sim_backend import base as sim_base
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.objects = {"crate": {"object_prim_path": "/World/crate"}}
    ctx.scratch["groove_closed"] = "/World/crate"
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    calls = []

    def fake_move(_ctx, args):
        calls.append(dict(args))
        return [StageTarget(name="relative", right=ArmTarget(pose=Pose(), gripper=None))], meta

    class Backend:
        poses = iter([(0.0, 0.0, 0.0), (0.0, 0.0, rise), (0.0, -0.2, rise)])

        def get_entity_poses_world(self, paths):
            path, = paths
            return {path: (next(self.poses), (0.0, 0.0, 0.0, 1.0), 0.0)}

    monkeypatch.setattr(groove, "require_tracking_state", lambda *_a: None)
    monkeypatch.setattr(groove, "skill_move_relative", fake_move)
    monkeypatch.setattr(sim_base, "get_sim_backend", lambda: Backend())
    plan = get_skill("single_arm.groove.lift_pull")(
        ctx, {"arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/G",
              "lift_position_delta": [0.0, 0.0, 0.027], "pull_position_delta": [0.0, -0.20, 0.0]})
    pull_plan = plan.replan()
    assert pull_plan.stages[0].name == "Groove-PullOut"
    assert calls[1]["position_delta"] == [0.0, -0.20, 0.0]
    assert pull_plan.replan() == []


def test_groove_lift_pull_blocks_pull_when_g_point_did_not_rise(monkeypatch: pytest.MonkeyPatch) -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import ArmTarget, SendMode, StageTarget
    from robot_action_composer.sim_backend import base as sim_base
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.objects = {"crate": {"object_prim_path": "/World/crate"}}
    ctx.scratch["groove_closed"] = "/World/crate"
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    calls = []

    def fake_move(_ctx, args):
        calls.append(dict(args))
        return [StageTarget(name="relative", right=ArmTarget(pose=Pose(), gripper=None))], meta

    class Backend:
        poses = iter([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0065)])

        def get_entity_poses_world(self, paths):
            path, = paths
            return {path: (next(self.poses), (0.0, 0.0, 0.0, 1.0), 0.0)}

    monkeypatch.setattr(groove, "require_tracking_state", lambda *_a: None)
    monkeypatch.setattr(groove, "skill_move_relative", fake_move)
    monkeypatch.setattr(sim_base, "get_sim_backend", lambda: Backend())
    plan = get_skill("single_arm.groove.lift_pull")(
        ctx, {
            "arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/G",
            "min_actual_lift_mm": 15.0, "lift_position_delta": [0.0, 0.0, 0.027],
            "pull_position_delta": [0.0, -0.20, 0.0],
        },
    )
    with pytest.raises(RuntimeError, match="rose 6.5 mm.*required 15.0 mm"):
        plan.replan()
    assert len(calls) == 1
    assert calls[0]["position_delta"] == [0.0, 0.0, 0.027]


def test_groove_pick_prim_path_opens_before_planning_and_closes_after(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget, SendMode, StageTarget,
    )
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.active_object = "crate"
    ctx.objects = {"crate": {"object_prim_path": "/World/crate"}}
    ctx.gripper_open = 1.0
    ctx.gripper_closed = 0.0
    ctx.ee_tip_pose_cache = None
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    events: list[str] = []
    open_stage = StageTarget(name="open", right=ArmTarget(pose=None, gripper=1.0))
    pick_stage = StageTarget(name="pick", right=ArmTarget(pose=None, gripper=0.0))

    monkeypatch.setattr(groove, "require_tracking_state", lambda *_a: None)
    monkeypatch.setattr(groove, "skill_move_relative", lambda *_a, **_k: ([open_stage], meta))
    monkeypatch.setattr(groove, "wait_gripper_state", lambda _c, state, *_a: (events.append(state) or (True, 0.1)))
    monkeypatch.setattr(groove, "skill_pick", lambda _c, args: (events.append(args["grasp_prim_path"]) or ([pick_stage], meta)))

    plan = groove.groove_pick_full(ctx, {
        "arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/groove_g_negx",
    })
    assert plan.stages == [open_stage]
    next_plan = plan.replan()
    assert next_plan.stages == [pick_stage]
    assert events == ["gripper_open", "/World/crate/groove_g_negx"]

    monkeypatch.setattr(groove, "wait_gripper_state", lambda _c, state, *_a: (events.append(state) or (True, 0.1)))
    assert next_plan.replan() == []
    assert events[-1] == "gripper_closed"
    assert ctx.scratch["groove_closed"] == "/World/crate"

    ctx.scratch.clear()
    open_plan = groove.groove_pick_full(ctx, {
        "arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/groove_g_negx",
        "close": False,
    })
    assert open_plan.replan().replan() == []
    assert ctx.scratch["groove_open"] == "/World/crate"
    assert "groove_closed" not in ctx.scratch


def test_groove_pick_prim_path_rejects_profile_parameters() -> None:
    with pytest.raises(ValueError, match="no longer accepts groove_profile"):
        groove.groove_pick_full(_ctx(), {
            "arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/groove_g_negx",
            "groove_profile": "/tmp/old-profile.json",
        })


def test_dual_groove_pick_pairs_prim_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget, SendMode, StageTarget,
    )
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.use_stamped = True
    ctx.gripper_open = 1.0
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    calls = []

    def fake_pick(_ctx, args):
        arm = args["arm"]
        calls.append((args["grasp_prim_path"], args["pose_tol_pos"]))
        stage = StageTarget(
            name=f"{arm}-pick",
            left=ArmTarget(pose=None, gripper=1.0) if arm == "left" else None,
            right=ArmTarget(pose=None, gripper=1.0) if arm == "right" else None,
        )
        return [stage], meta

    monkeypatch.setattr(groove, "skill_pick", fake_pick)
    stages, paired_meta = get_skill("dual_arm.groove_pick")(
        ctx,
        {
            "pose_tol_pos": 0.004,
            "left": {"arm": "left", "object_key": "crate", "grasp_prim_path": "/World/crate/groove_g_posx", "close": False},
            "right": {"arm": "right", "object_key": "crate", "grasp_prim_path": "/World/crate/groove_g_negx", "close": False},
        },
    )
    assert calls == [("/World/crate/groove_g_posx", 0.004), ("/World/crate/groove_g_negx", 0.004)]
    assert len(stages) == 1 and stages[0].left is not None and stages[0].right is not None
    assert paired_meta.send_mode is SendMode.DUAL_ARM_STAMPED
    assert paired_meta.settle_check == (0.25, 0.001)


@pytest.mark.parametrize("close", [True, False])
def test_dual_groove_pick_close_in_grasp_stage(monkeypatch: pytest.MonkeyPatch, close: bool) -> None:
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget, SendMode, StageTarget,
    )
    from robot_action_composer.task_runtime.types import ExecutionMeta

    ctx = _ctx()
    ctx.gripper_open, ctx.gripper_closed = 1.0, 0.0
    meta = ExecutionMeta(send_mode=SendMode.STAMPED, frame_id="base_footprint")
    seen = {}

    def fake_pick(_ctx, args):
        arm = args["arm"]
        grip = float(args.get("gripper_closed", _ctx.gripper_closed))
        seen[arm] = grip
        target = ArmTarget(pose=None, gripper=grip)
        stage = StageTarget(
            name=f"{arm}-grasp", left=target if arm == "left" else None,
            right=target if arm == "right" else None, hold_current_pose=True,
        )
        return [stage], meta

    monkeypatch.setattr(groove, "skill_pick", fake_pick)
    sides = {
        side: {"arm": side, "object_key": "crate", "grasp_prim_path": f"/World/crate/groove_g_{g}", "close": close}
        for side, g in (("left", "posx"), ("right", "negx"))
    }
    stages, _ = groove.dual_groove_pick(ctx, sides)
    expect = 0.0 if close else 1.0
    assert seen == {"left": expect, "right": expect}
    grasp = stages[-1]
    assert grasp.hold_current_pose and grasp.left.gripper == expect and grasp.right.gripper == expect

    with pytest.raises(ValueError, match="same close setting"):
        groove.dual_groove_pick(ctx, {**sides, "right": {**sides["right"], "close": not close}})


def test_wait_arm_arrive_and_settle_waits_for_motion_to_stop() -> None:
    import math
    from types import SimpleNamespace
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        _wait_arm_arrive_and_settle,
    )

    sim_t = [0.0]
    # Arm enters 12 mm tolerance at t=0.5s (x=-0.008), keeps moving inward until t=1.0s (x=-0.001),
    # then stays within 0.3 mm (< 1.0 mm settle_pos_tol) for >= 0.25s.
    trajectory = [
        (0.50, -0.0080),
        (0.60, -0.0055),
        (0.70, -0.0030),
        (0.80, -0.0012),
        (0.90, -0.0010),
        (1.00, -0.0009),
        (1.10, -0.0009),
        (1.20, -0.0008),
    ]

    def current_x() -> float:
        t = sim_t[0]
        val = trajectory[0][1]
        for ts, x in trajectory:
            if t >= ts - 1e-9:
                val = x
        return val

    class FakeHandler:
        def get_pose(self):
            return SimpleNamespace(position=SimpleNamespace(x=current_x(), y=0.0, z=-0.006))

    class FakeInterface:
        right_arm_handler = FakeHandler()

        def wait_until_arrive(self, **_kw):
            sim_t[0] = 0.50
            return {"arrived": True, "elapsed": 0.50, "result": self.check_arrive()}

        def check_arrive(self, **_kw):
            pos_d = math.hypot(current_x(), -0.006)
            return {"arrived": pos_d <= 0.012, "position_distance": pos_d, "orientation_angle_deg": 0.5}

    out = _wait_arm_arrive_and_settle(
        interface=FakeInterface(),  # type: ignore[arg-type]
        part="right_arm",
        timeout=5.0,
        poll_period=0.05,
        time_now_fn=lambda: sim_t[0],
        sleep_fn=lambda dt: sim_t.__setitem__(0, sim_t[0] + dt),
        arm_pose_threshold=0.012,
        arm_orient_threshold=2.0,
        settle_window=0.25,
        settle_pos_tol=0.001,
    )
    assert out["arrived"] is True
    assert out.get("settled") is True
    # Must NOT return at 0.50s while still sliding inward; settles after 0.80s + 0.25s = 1.05s.
    assert sim_t[0] >= 1.04


def test_dual_prim_confirm_reports_live_grasp_errors(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from robot_action_composer.sim_backend import base as sim_base

    ctx = _ctx()
    ctx.frame_id = "base_footprint"
    ctx.interface.get_fsm_state = lambda: 3
    class Backend:
        def get_entity_poses_world(self, paths):
            return {path: (((0.01, 0.0, 1.0) if path.startswith("/right") else (0.0, 0.0, 1.0)),
                           (0.0, 0.0, 0.0, 1.0), 0.0) for path in paths}
    monkeypatch.setattr(sim_base, "get_sim_backend", lambda: Backend())
    monkeypatch.setattr(
        "robot_action_composer.task_runtime.placement.frames.resolve_ee_tip_pair",
        lambda _ctx, side: SimpleNamespace(tip_prim=f"/{side}/grasp_center"),
    )
    monkeypatch.setattr(
        "robot_action_composer.task_runtime.skills.wait._live_gripper_open_fractions",
        lambda _iface: (0.38, 0.11),
    )
    paths = {"left_grasp_prim_path": "/crate/left_G", "right_grasp_prim_path": "/crate/right_G"}
    plan = groove.dual_confirm_closed(ctx, paths)
    assert plan[0] == []
    output = capsys.readouterr().out
    assert "left G-point to grasp_center error=0.0 mm" in output
    assert "right G-point to grasp_center error=10.0 mm local=(+10.0, +0.0, +0.0) mm" in output
    assert "closed jaw open fraction: left=0.380, right=0.110" in output

    with pytest.raises(RuntimeError, match=r"left jaw not closed in the groove \(open fraction > 0.20\)"):
        groove.dual_confirm_closed(ctx, {**paths, "close_threshold": 0.20})
    # Diagnostics are printed before the threshold check fails.
    assert "closed jaw open fraction: left=0.380" in capsys.readouterr().out


@pytest.mark.parametrize(("crate_z", "expect_z"), [(0.60, 0.96), (0.30, 0.80)])
def test_pick_prepare_above_crate_clearance_uses_crate_top(monkeypatch: pytest.MonkeyPatch, crate_z, expect_z) -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import ArmStage, ArmTarget
    import robot_action_composer.task_runtime.skills.single_arm as single_arm

    def pose(x, y, z):
        p = Pose()
        p.position.x, p.position.y, p.position.z = x, y, z
        p.orientation.w = 1.0
        return p

    arm_seq = [
        ArmStage("TaskQ-Pick-1-Approach", ArmTarget(pose=pose(0.5, 0.3, 0.80), gripper=1.0)),
        ArmStage("TaskQ-Pick-2-CloseIn", ArmTarget(pose=pose(0.45, 0.3, 0.80), gripper=1.0)),
        ArmStage("TaskQ-Pick-3-Grasp", ArmTarget(pose=pose(0.45, 0.3, 0.80), gripper=0.0)),
    ]
    ctx = _ctx()
    ctx.objects = {"crate": {"object_prim_path": "/World/crates/crate", "height": 0.23}}
    ctx.active_object = None
    ctx.base_world_pos, ctx.base_world_quat = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    monkeypatch.setattr(single_arm, "get_object_pose_from_service", lambda *_a, **_k: pose(0.4, 0.2, crate_z))
    monkeypatch.setattr(
        single_arm, "_transform_pose_to_exec_frame", lambda _ctx, p, **_k: (p, "base_footprint"),
    )
    out = single_arm._prepend_crate_clearance_stage(
        ctx, arm_seq, params={"object_key": "crate"}, clearance=0.13,
        motion_frame_id="base_footprint", tf_lookup_timeout=None, arm_label="left",
    )
    assert [s.name for s in out] == [
        "TaskQ-Pick-1-Approach-Above", "TaskQ-Pick-1-Approach", "TaskQ-Pick-2-CloseIn", "TaskQ-Pick-3-Grasp",
    ]
    above = out[0].target.pose
    # crate top = origin (bottom face) + height; never below the approach point.
    assert (above.position.x, above.position.y) == (0.5, 0.3)
    assert above.position.z == pytest.approx(expect_z)
    assert out[1] is arm_seq[0] and arm_seq[0].target.pose.position.z == 0.80
