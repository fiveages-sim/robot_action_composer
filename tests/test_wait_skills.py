"""Unit tests for ``robot.wait`` / ``gripper.set`` and groove shared-defaults merge."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import robot_action_composer.task_runtime.skills  # noqa: F401
from robot_action_composer.task_runtime.merge.block_params import merge_task_queue_skill_params
from robot_action_composer.task_runtime.registry import get_skill


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def now_seconds(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class _Grip:
    def __init__(self) -> None:
        self.commands: list[int] = []
        self.positions: list[float] = []
        self.config = SimpleNamespace(gripper_min_position=0.0, gripper_max_position=0.0384)

    def send_target_command(self, v: int) -> None:
        self.commands.append(v)

    def send_joint_positions(self, position: float) -> None:
        self.positions.append(position)


def _ctx(interface=None, clock=None):
    return SimpleNamespace(
        interface=interface or SimpleNamespace(),
        sim_time=clock or _Clock(),
        use_stamped=True,
        frame_id="base_footprint",
    )


def test_wait_seconds_sleeps_in_sim_time() -> None:
    clock = _Clock()
    stages, _ = get_skill("robot.wait")(_ctx(clock=clock), {"seconds": 1.5})
    assert stages == []
    assert clock.slept == [1.5]


@pytest.mark.parametrize("params", [{}, {"seconds": 1, "until": "gripper_open", "arm": "left", "timeout": 1}])
def test_wait_requires_exactly_one_mode(params) -> None:
    with pytest.raises(ValueError):
        get_skill("robot.wait")(_ctx(), params)


def test_wait_until_requires_timeout() -> None:
    with pytest.raises(ValueError, match="timeout"):
        get_skill("robot.wait")(_ctx(), {"until": "gripper_open", "arm": "left"})


def test_wait_until_gripper_open_timeout_warns_or_raises(monkeypatch) -> None:
    import robot_action_composer.task_runtime.skills.wait as wait_mod

    monkeypatch.setattr(wait_mod, "_live_gripper_open_fractions", lambda _i: (0.1, 0.1))
    params = {"until": "gripper_open", "arm": "left", "timeout": 0.2}
    get_skill("robot.wait")(_ctx(), params)  # warn only
    with pytest.raises(RuntimeError, match="not reached"):
        get_skill("robot.wait")(_ctx(), {**params, "require_confirmed": True})


def test_wait_until_gripper_closed_returns_early(monkeypatch) -> None:
    import robot_action_composer.task_runtime.skills.wait as wait_mod

    clock = _Clock()
    samples = iter([(0.9, 0.9), (0.5, 0.5), (0.0, 0.0)])
    monkeypatch.setattr(wait_mod, "_live_gripper_open_fractions", lambda _i: next(samples))
    get_skill("robot.wait")(
        _ctx(clock=clock), {"until": "gripper_closed", "arm": "right", "timeout": 5.0}
    )
    assert clock.t < 1.0


def test_gripper_set_sends_command_without_waiting() -> None:
    left, right = _Grip(), _Grip()
    clock = _Clock()
    iface = SimpleNamespace(left_gripper_handler=left, right_gripper_handler=right)
    ctx = _ctx(iface, clock)
    get_skill("gripper.set")(ctx, {"arm": "right", "command": "close"})
    get_skill("gripper.set")(ctx, {"arm": "both", "command": 1})
    assert right.commands == [0, 1]
    assert left.commands == [1]
    assert clock.slept == []


def test_gripper_set_direct_position_skips_force_feedback_command() -> None:
    left, right = _Grip(), _Grip()
    iface = SimpleNamespace(left_gripper_handler=left, right_gripper_handler=right)
    get_skill("gripper.set")(
        _ctx(iface),
        {"arm": "both", "command": "close", "force_feedback": False},
    )
    assert left.commands == []
    assert right.commands == []
    assert left.positions == [0.0]
    assert right.positions == [0.0]


def test_gripper_set_rejects_bad_command() -> None:
    with pytest.raises(ValueError):
        get_skill("gripper.set")(_ctx(SimpleNamespace(right_gripper_handler=_Grip())), {"arm": "right", "command": 0.5})


_GROVE_TEST = Path(
    "/home/fiveages/FaSim-Isaac/environment/fa-project-usd/Fiveages/"
    "2026-11 Standard Moving Boxes/grasp_center_test"
)


def _flat_queue(cfg: dict) -> list[dict]:
    flat: list[dict] = []
    for b in cfg["task_queue"]:
        flat.extend(b["parallel"] if "parallel" in b else [b])
    return flat


def test_carry_two_is_chain_of_gray_then_yellow() -> None:
    """两箱任务 = chain（gray_04 → yellow_04）；不再复制一份队列。"""
    from robot_action_composer.task_chain import is_chain_task, resolve_chain_segments
    from robot_action_composer.task_config_io import discover_task_configs

    cfg_dir = _GROVE_TEST / "task_configs"
    if not (cfg_dir / "grasp_center_carry_two.yaml").exists():
        pytest.skip("grasp_center_carry_two.yaml not available")
    tasks = discover_task_configs(cfg_dir, robot_dir_name="W2").tasks
    two = tasks["grasp_center_carry_two"]
    assert is_chain_task(two) and "task_queue" not in two
    segments = resolve_chain_segments(two, scene=None, tasks=tasks)
    assert [seg["task_key"] for seg in segments] == [
        "grasp_center_carry_gray_04", "grasp_center_carry_yellow_04",
    ]
    gray, yellow = tasks[segments[0]["task_key"]], tasks[segments[1]["task_key"]]
    assert two["env_scene"] == gray["env_scene"]  # chain 只在第 1 段重置场景
    assert segments[1]["scene"] in yellow["scene_presets"]
    # 第 1 箱放 [1,0]；第 2 箱放 [0,0] 并走推入（邻格已有箱子）
    assert list(gray["skill_defaults"]["place_on_pallet_01"]["slot"]) == [1, 0]
    assert list(yellow["skill_defaults"]["place_on_pallet_01"]["slot"]) == [0, 0]
    # 第 1 段以倒车离开托盘收尾，第 2 段以 retract_for_nav + 导航开头
    assert _flat_queue(gray)[-1]["id"] == "post_place_back_out"
    assert [b["id"] for b in yellow["task_queue"][0]["parallel"]] == ["retract_for_nav", "nav_to_pallet"]


def _check_task_structure(name: str) -> dict:

    import yaml

    from robot_action_composer.task_config_io import load_task_dict_from_yaml
    import robot_action_composer.task_runtime.skills  # noqa: F401
    from robot_action_composer.task_runtime.registry import get_skill

    path = _GROVE_TEST / "task_configs" / name
    if not path.exists():
        pytest.skip(f"{name} not available")
    cfg = load_task_dict_from_yaml(path)
    assert (_GROVE_TEST / cfg["env_scene"]).exists()
    flat = _flat_queue(cfg)
    ids = [b["id"] for b in flat]
    assert len(ids) == len(set(ids)), "queue ids must be unique"
    for b in flat:
        get_skill(b["skill"])
    defaults = cfg["skill_defaults"]
    assert not [i for i in ids if i not in defaults], "ids without skill_defaults"
    objects = {}
    for meta in (_GROVE_TEST / "task_configs" / ".meta" / "objects").glob("crate_*.yaml"):
        data = yaml.safe_load(meta.read_text())
        objects[data["object_key"]] = data
        assert data["height"] > data["stack_pitch"] > 0, data["object_key"]
    # 所有放置块都不能再带已移除的参数
    for b in flat:
        if b["skill"] == "dual_arm.place_on_pallet":
            for removed in ("release", "slide_in_until", "slide_in_margin"):
                assert removed not in defaults[b["id"]], (b["id"], removed)
    cfg["_objects"] = objects
    return cfg


@pytest.mark.parametrize("name", ["grasp_center_carry_gray_04", "grasp_center_carry_yellow_04", "grasp_center_pick_lift_pull"])
def test_prim_grasps_and_confirmed_transitions(name):
    cfg = _check_task_structure(name + ".yaml")
    defaults = cfg["skill_defaults"]
    fsm = defaults["fsm_ocs2"]
    assert (fsm["state"], fsm["then"], fsm["require_confirmed"]) == ("HOLD", "OCS2", True)
    assert "groove_profile" not in str(defaults)
    merged = merge_task_queue_skill_params(cfg["task_queue"], defaults, {})
    ids = [block.get("id") for block in merged]
    if "enable_arms_coupled" in ids:
        i = ids.index("enable_arms_coupled")
        assert ids[i+1] == "coupled_hands_lift"
        assert ids.index("coupled_hands_lift") < ids.index("left_close") < ids.index("confirm_dual_grasp")
        assert defaults["coupled_hands_lift"]["on_arrival_timeout"] == "abort"
    if "sync_groove" in ids:
        picks = [defaults["sync_groove"][side] for side in ("left", "right")]
        assert defaults["slide_pushin"]["push"] == "arm"
        assert all(pick["close"] is False for pick in picks)
        # close_wait only waits; confirm_dual_grasp prints diagnostics, then enforces the jaw opening.
        assert ids.index("coupled_hands_lift") < ids.index("close_both_wait") < ids.index("confirm_dual_grasp")
        assert 0.0 < defaults["confirm_dual_grasp"]["close_threshold"] < 1.0
    else:
        picks = [block["params"] for block in merged if block.get("skill") == "single_arm.groove.pick"]
        assert list(defaults["right_pull_out"]["lift_position_delta"]) == [0, 0, 0.062]
        assert defaults["right_pull_out"]["grasp_prim_path"] == picks[0]["grasp_prim_path"]
    for pick in picks:
        root = cfg["_objects"][pick["object_key"]]["object_prim_path"]
        assert pick["grasp_prim_path"].startswith(root + "/groove_g_")


class _StageIface:
    """最小接口：任一臂永远到不了位。"""

    class _H:
        def send_target_stamped(self, *a, **k) -> None: ...

        def send_target(self, *a, **k) -> None: ...

    left_arm_handler = _H()
    right_arm_handler = None

    def send_dual_arm_target_stamped(self, *a, **k) -> None: ...

    def wait_until_arrive(self, **_k):
        return {"arrived": False, "elapsed": 0.1, "result": {"position_distance": 0.03, "orientation_angle_deg": 1.0}}


@pytest.mark.parametrize("policy,raises", [("abort", True), ("warn", False)])
def test_arrival_timeout_policy(policy: str, raises: bool) -> None:
    from geometry_msgs.msg import Pose

    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget,
        SendMode,
        StageTarget,
        execute_stage_sequence,
    )

    stage = StageTarget(name="S", left=ArmTarget(pose=Pose(), gripper=1.0), skip_gripper_command=True)
    kwargs = dict(
        interface=_StageIface(), sequence=[stage], send_mode=SendMode.STAMPED, frame_id="f",
        arrival_timeout=0.1, arrival_poll=0.05, time_now_fn=lambda: 0.0, sleep_fn=lambda _s: None,
        gripper_action_wait=0.0, on_arrival_timeout=policy,
    )
    if raises:
        with pytest.raises(RuntimeError, match="Arrival timeout"):
            execute_stage_sequence(**kwargs)
    else:
        execute_stage_sequence(**kwargs)
    with pytest.raises(ValueError, match="on_arrival_timeout"):
        execute_stage_sequence(**{**kwargs, "on_arrival_timeout": "ignore"})


def test_warn_shares_dual_deadline_and_honors_guarded_timeout() -> None:
    from geometry_msgs.msg import Pose
    from robot_action_composer.motion_generation.sequence.cartesian_stages import (
        ArmTarget, SendMode, StageTarget, execute_stage_sequence,
    )
    clock = [0.0]
    calls = []
    iface = _StageIface()

    def wait(**kwargs):
        calls.append((kwargs['part'], kwargs['timeout']))
        clock[0] += kwargs['timeout']
        return dict(arrived=False, elapsed=kwargs['timeout'])

    iface.wait_until_arrive = wait
    stage = StageTarget(name='pair', left=ArmTarget(Pose(), 1.), right=ArmTarget(Pose(), 1.),
                        skip_gripper_command=True)
    execute_stage_sequence(interface=iface, sequence=[stage], send_mode=SendMode.DUAL_ARM_STAMPED,
                           arrival_timeout=2., arrival_poll=.05, time_now_fn=lambda: clock[0],
                           sleep_fn=lambda _: None, gripper_action_wait=0.,
                           left_arrival_guard_stage='pair', on_arrival_timeout='warn')
    assert calls == [('left_arm', 2.), ('right_arm', 0.)]
    assert clock[0] == 2.
