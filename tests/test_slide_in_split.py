"""``place_on_pallet`` / ``dual_arm.slide_in`` / ``dual_arm.slide_in_finish`` split + 层间距来源。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from geometry_msgs.msg import Pose

import robot_action_composer.task_runtime.skills  # noqa: F401
from robot_action_composer.task_runtime.object_binding import object_dimension
from robot_action_composer.task_runtime.registry import get_skill
from robot_action_composer.task_runtime.skills.dual_arm import _bimanual_place_stages, _layer_pitch


def _pose(x: float, y: float, z: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.w = 1.0
    return p


class _Arm:
    def __init__(self, pose: Pose) -> None:
        self._pose = pose

    def get_pose(self) -> Pose:
        return self._pose

    def get_frame_id(self) -> str:
        return "base_footprint"


def _ctx(left: Pose | None = None, right: Pose | None = None, objects: dict | None = None) -> Any:
    iface = SimpleNamespace(
        left_arm_handler=_Arm(left or _pose(0.8, 0.3, 0.9)),
        right_arm_handler=_Arm(right or _pose(0.8, -0.3, 0.9)),
        arm_controller="",
        get_body_current_pose=lambda: _pose(0.0, 0.0, 0.5),
        body_current_pose_frame_id="base_footprint",
    )
    return SimpleNamespace(
        interface=iface,
        sim_time=None,
        use_stamped=True,
        frame_id="base_footprint",
        gripper_open=1.0,
        gripper_closed=0.0,
        carry_task_cfg=None,
        objects=objects or {},
        active_object="",
    )


_PLACE = {
    "prepare_offset": [0.0, 0.0, 0.12],
    "spread_half": 0.08,
    "retreat_xyz": [-0.2, 0.0, 0.15],
    "release_unclamp_half": 0.006,
}
_SLIDE_PLACE = {**_PLACE, "spread_half": 0.095, "release_unclamp_half": 0.0045,
                "slide_in_arm": "left", "slide_in_offset": 0.22}
_SLIDE_IN = {
    "slide_in_arm": "left",
    "slide_in_offset": 0.22,
    "slide_in_margin": 0.025,
    "slide_in_inner_clear": 0.032,
    "slide_in_bumper_z_drop": 0.025,
    "spread_half": 0.095,
    "retreat_xyz": [-0.20, 0.0, 0.15],
    "body_tracking": False,
}


def _place(params: dict[str, Any]) -> list[Any]:
    stages, _ = _bimanual_place_stages(
        _ctx(), params, label="t", resolve_target=lambda _f, _l, _r: (0.8, 0.0, 0.8),
    )
    return stages


def _xyz(arm: Any) -> tuple[float, float, float]:
    p = arm.pose.position
    return (p.x, p.y, p.z)


def _slide_in(last_place: Any, **extra: Any) -> list[Any]:
    ctx = _ctx(last_place.left.pose, last_place.right.pose)
    stages, _ = get_skill("dual_arm.slide_in")(ctx, {**_SLIDE_IN, **extra})
    return stages


def test_plain_place_keeps_release_spread_retreat() -> None:
    names = [s.name.split("-", 1)[1] for s in _place(_PLACE)]
    assert names == [
        "0-Prepare", "1-TranslateClosed", "2-ReleaseOpen",
        "2a-ReleaseUnclamp1", "2b-ReleaseUnclamp2", "2c-ReleaseUnclamp3",
        "3-SpreadOpen", "4-RetreatOpen",
    ]


def test_slide_in_place_stops_after_release() -> None:
    stages = _place(_SLIDE_PLACE)
    names = [s.name.split("-", 1)[1] for s in stages]
    assert names == ["0-Prepare", "1-TranslateClosed", "2-ReleaseOpen"]
    # 箱子偏出格：左手 +Y 方向 0.22 m（相对当前手位 y=0.3）
    assert stages[1].left.pose.position.y == pytest.approx(0.3 + 0.22)
    # 只松内侧右手，外侧左手继续抓住。
    assert stages[-1].left.gripper == 0.0 and stages[-1].right.gripper == 1.0


def test_legacy_slide_params_keep_combined_place() -> None:
    stages = _place({**_SLIDE_PLACE, "slide_in_margin": 0.025})
    names = [s.name.split("-", 1)[1] for s in stages]
    assert "2-ReleaseOpen" in names
    assert names[-1] == "8-RetreatOuterOpen"
    assert len(names) > 3


def test_unknown_release_param_is_ignored_on_split_place() -> None:
    stages = _place({**_SLIDE_PLACE, "release": True})
    names = [s.name.split("-", 1)[1] for s in stages]
    assert names == ["0-Prepare", "1-TranslateClosed", "2-ReleaseOpen"]


def test_slide_in_push_arm_full_sequence_and_base_stops_at_bumper_close() -> None:
    last = _place(_SLIDE_PLACE)[-1]
    arm = _slide_in(last)
    assert [s.name.split("-", 1)[1] for s in arm] == [
        "3-InnerClearOpen", "4-InnerRetreatOpen",
        "5-GraspPushMid", "6-GraspPushEnd", "6b-SeatLowerClosed", "7-ReleaseOuterOpen",
        "8-OuterClearOpen", "9-RetreatOuterOpen",
    ]
    base = _slide_in(last, push="base")
    assert [s.name for s in base] == [s.name for s in arm][:2]
    assert base[-1].left.gripper == 0.0 and base[-1].right.gripper == 1.0
    # 推入前外侧手停在落箱位置并保持抓住；内侧手已收起。
    live_l = _xyz(last.left)
    assert _xyz(base[-1].left) == pytest.approx(live_l)
    assert arm[0].wait_gripper_settle is True
    assert arm[0].wait_gripper_open_min == pytest.approx(0.98)
    assert arm[2].left.gripper == 0.0 and arm[3].left.gripper == 0.0
    # 抓着推：终点 = 落箱位置朝槽内整个 offset（-Y），高度不变。margin 不再从行程里减掉。
    end = _xyz(arm[3].left)
    assert end[1] == pytest.approx(live_l[1] - 0.22)
    assert end[2] == pytest.approx(live_l[2])
    assert arm[4].name.endswith("SeatLowerClosed") and arm[4].left.gripper == 0.0
    assert arm[5].left.gripper == 1.0


def test_slide_in_validation_and_required_values() -> None:
    last = _place(_SLIDE_PLACE)[-1]
    with pytest.raises(ValueError, match="push"):
        _slide_in(last, push="later")
    fn = get_skill("dual_arm.slide_in")
    for missing in ("slide_in_offset", "spread_half", "slide_in_margin", "slide_in_inner_clear",
                    "slide_in_bumper_z_drop", "retreat_xyz"):
        with pytest.raises(ValueError, match=missing):
            fn(_ctx(), {k: v for k, v in _SLIDE_IN.items() if k != missing})
    with pytest.raises(ValueError, match="slide_in_arm"):
        fn(_ctx(), {**_SLIDE_IN, "slide_in_arm": "both"})


def test_slide_in_finish_matches_arm_push_clear_and_retreat() -> None:
    last = _place(_SLIDE_PLACE)[-1]
    arm = {s.name.split("-", 1)[1]: s for s in _slide_in(last)}
    end = arm["6-GraspPushEnd"]  # 外侧手仍抓住、停在推入终点；内侧手已收起
    ctx = _ctx(end.left.pose, end.right.pose)
    stages, _ = get_skill("dual_arm.slide_in_finish")(
        ctx,
        {
            "slide_in_arm": "left", "clear_dist": 0.125, "retreat_xyz": [-0.20, 0.0, 0.15],
            "bumper_z_rise": 0.025, "body_tracking": False,
        },
    )
    release, clear, retreat = stages
    assert release.left.gripper == 1.0 and release.wait_gripper_settle
    ref_clear, ref_retreat = arm["8-OuterClearOpen"], arm["9-RetreatOuterOpen"]
    assert _xyz(clear.left) == pytest.approx(_xyz(ref_clear.left), abs=1e-9)
    assert _xyz(clear.right) == pytest.approx(_xyz(ref_clear.right), abs=1e-9)
    assert clear.left.gripper == 1.0 and clear.right.gripper == 1.0
    assert _xyz(retreat.left)[0] == pytest.approx(_xyz(ref_retreat.left)[0], abs=1e-9)
    assert _xyz(retreat.left)[1] == pytest.approx(_xyz(ref_retreat.left)[1], abs=1e-9)
    assert retreat.wait_gripper_settle and retreat.left.gripper == 1.0


def test_slide_in_finish_requires_yaml_values() -> None:
    fn = get_skill("dual_arm.slide_in_finish")
    base = {"slide_in_arm": "left", "clear_dist": 0.125, "retreat_xyz": [-0.2, 0, 0.15], "bumper_z_rise": 0.025}
    for missing in ("clear_dist", "retreat_xyz", "bumper_z_rise"):
        with pytest.raises(ValueError, match=missing):
            fn(_ctx(), {k: v for k, v in base.items() if k != missing})
    with pytest.raises(ValueError, match="slide_in_arm"):
        fn(_ctx(), {**base, "slide_in_arm": "both"})


def test_removed_skills_are_unregistered() -> None:
    for name in ("dual_arm.release_unclamp", "dual_arm.retreat_open"):
        with pytest.raises(Exception):
            get_skill(name)


# ── 箱高 / 层间距来自对象元数据 ─────────────────────────────────────────
_OBJECTS = {
    "crate_a": {"height": 0.230, "stack_pitch": 0.219},
    "crate_h": {"height": 0.230},
    "crate_none": {},
}


def test_object_dimension_reads_and_validates() -> None:
    assert object_dimension(_OBJECTS, "crate_a", "height") == pytest.approx(0.230)
    assert object_dimension(_OBJECTS, "crate_none", "height") is None
    assert object_dimension(_OBJECTS, None, "height") is None
    with pytest.raises(ValueError, match="positive"):
        object_dimension({"x": {"height": -1}}, "x", "height")
    with pytest.raises(ValueError, match="number"):
        object_dimension({"x": {"height": "tall"}}, "x", "height")


def test_layer_pitch_priority() -> None:
    ctx = _ctx(objects=_OBJECTS)
    assert _layer_pitch(ctx, {}, "crate_a", 1, "t") == pytest.approx(0.219)  # stack_pitch 优先于 height
    assert _layer_pitch(ctx, {}, "crate_h", 1, "t") == pytest.approx(0.230)  # 退到 height
    assert _layer_pitch(ctx, {"stack_pitch": 0.2}, "crate_a", 1, "t") == pytest.approx(0.2)  # 显式覆盖
    assert _layer_pitch(ctx, {"crate_height": 0.21}, "crate_a", 1, "t") == pytest.approx(0.21)  # 旧名
    assert _layer_pitch(ctx, {}, "crate_none", 0, "t") == 0.0  # 第 0 层不需要
    assert _layer_pitch(ctx, {}, "crate_none", 2, "t") == pytest.approx(0.23)  # 旧默认
    with pytest.raises(ValueError, match="positive"):
        _layer_pitch(ctx, {"stack_pitch": 0}, "crate_a", 1, "t")


# ── stream：邻格有箱子才插入 slide_in 块 ───────────────────────────────
_STREAM_DIR = (
    "/home/fiveages/FaSim-Isaac/environment/fa-project-usd/Fiveages/2026-11 Standard Moving Boxes/task_configs"
)


def test_stream_queue_inserts_slide_pushin_only_when_neighbor_occupied() -> None:
    import yaml
    from pathlib import Path

    from robot_action_composer.task_runtime.stream.template import (
        _filter_conditional_blocks,
        render_template_value,
    )

    path = Path(_STREAM_DIR) / "stream_pallet_transfer.yaml"
    if not path.exists():
        pytest.skip("stream_pallet_transfer.yaml not available")
    cfg = yaml.safe_load(path.read_text())
    flat = [b for q in cfg["task_queue"] for b in (q["parallel"] if "parallel" in q else [q])]
    base = {
        "place_slide_in_arm": "left", "place_slide_in_offset": 0.22, "needs_lateral_pull": True,
        "can_bimanual_pick": False, "place_plain": False,
    }
    for occupied, expect in ((True, True), (False, False)):
        blocks = _filter_conditional_blocks(
            render_template_value(
                flat,
                {
                    **base,
                    "place_adjacent_occupied": occupied,
                    "place_plain": not occupied,
                },
            ),
        )
        ids = [b["id"] for b in blocks]
        assert ("slide_pushin" in ids) is expect
        if expect:
            assert ids.index("place_on_pallet_slide") + 1 == ids.index("slide_pushin")
        else:
            assert "place_on_pallet_01" in ids
    d = cfg["skill_defaults"]
    for removed in ("slide_in_margin", "slide_in_inner_clear", "slide_in_bumper_z_drop"):
        assert removed not in d["place_on_pallet_slide"] and removed in d["slide_pushin"]
    assert d["slide_pushin"]["push"] == "arm"


_GC_DIR = (
    "/home/fiveages/FaSim-Isaac/environment/fa-project-usd/Fiveages/2026-11 Standard Moving Boxes/grasp_center_test"
)


def _render_gc_stream(cfg: dict[str, Any], bindings: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    from robot_action_composer.task_runtime.stream.template import (
        _filter_conditional_blocks,
        render_template_value,
    )

    queue = _filter_conditional_blocks(render_template_value(list(cfg["task_queue"]), bindings))
    flat = [b for q in queue for b in (q["parallel"] if "parallel" in q else [q])]
    defaults = render_template_value(dict(cfg["skill_defaults"]), bindings)
    return [b["id"] for b in flat], defaults


def test_stream_grasp_center_carry_yaml() -> None:
    import json
    from pathlib import Path

    import yaml

    from robot_action_composer.task_runtime.stream.models import parse_stream_config

    path = Path(_GC_DIR) / "task_configs" / "stream_grasp_center_carry.yaml"
    if not path.exists():
        pytest.skip("stream_grasp_center_carry.yaml not available")
    cfg = yaml.safe_load(path.read_text())
    stream_cfg = parse_stream_config(cfg, scene=cfg["default_scene"])
    assert stream_cfg.sinks[0].slot_order == ((1, 0), (0, 0), (0, 1), (1, 1))
    variants = stream_cfg.binding_variants["pick_side"]

    common = {"place_slide_in_arm": "", "place_slide_in_offset": 0.0, "place_lateral_offset": 0.0}
    cases = {
        # job 1: gray（+X 邻箱在，目标格 [1,0] 邻格空）
        "gray": (
            "crate_gray_04",
            {**common, "needs_lateral_pull": True, "can_bimanual_pick": False, "place_adjacent_occupied": False,
             "place_plain": True,
             "pre_pick_body_positions": [-0.3, -0.6, -0.35, 0.0], "place_fold_waist_positions": [-1.0, -2.0, -1.0, 0.0]},
        ),
        # job 2: yellow（邻箱已搬走，目标格 [0,0] 邻格已有箱 → 推入）
        "yellow": (
            "crate_yellow_04",
            {
                **common, "needs_lateral_pull": False, "can_bimanual_pick": True, "place_adjacent_occupied": True,
                "place_plain": False,
                "pre_pick_body_positions": [-0.3, -0.6, -0.35, 0.0], "place_fold_waist_positions": [-1.0, -2.0, -1.0, 0.0],
                "place_slide_in_arm": "left", "place_slide_in_offset": 0.22, "place_lateral_offset": 0.18,
            },
        ),
    }
    pull = {"right_pull_handle_02", "left_grasp_handle_01", "right_pull_out", "enable_left_arm"}
    sync = {"open_both", "sync_groove", "enable_left_arm_bimanual"}
    slide = {"slide_pushin"}
    import itertools

    for pick_side, (name, (key, bindings)) in itertools.product(("+y", "-y"), cases.items()):
        ids, defaults = _render_gc_stream(cfg, {
            **variants[pick_side], **bindings, "item_key": key, "sink_object_key": "pallet_01", "source_object_key": "pallet",
            "source_layout": "2x2", "sink_layout": "2x2", "pick_side": pick_side, "place_side": "-y",
            "place_slot": [0, 0], "place_layer": 0, "place_via_waypoints": [],
        })
        assert pull <= set(ids) if name == "gray" else not (pull & set(ids)), name
        assert sync <= set(ids) if name == "yellow" else not (sync & set(ids)), name
        assert slide <= set(ids) if name == "yellow" else not (slide & set(ids)), name
        if name == "gray":
            assert ids.index("right_pull_handle_02") < ids.index("right_pull_out") < ids.index("left_grasp_handle_01")
            assert ids.index("left_grasp_handle_01") < ids.index("coupled_hands_lift") < ids.index("left_close")
            assert ids.index("coupled_hands_lift") < ids.index("right_close")
        if name == "yellow":
            assert ids.count("slide_pushin") == 1
            assert "slide_in_push_by_base" not in ids and "slide_in_finish" not in ids
        place_id = "place_on_pallet_slide" if name == "yellow" else "place_on_pallet_01"
        assert ids.index(place_id) < ids.index("post_place_back_out") == len(ids) - 1
        assert "retract_after_place" not in ids and ids[:2] == ["retract_for_nav", "nav_to_pallet_align"]
        for sid in ids:
            assert sid in defaults, f"{name}: no skill_defaults for block {sid}"
        # 所有渲染出的 groove_profile 文件存在且 crate 路径对应本 item。
        def _profiles(node: Any) -> list[str]:
            if isinstance(node, dict):
                out = [node["groove_profile"]] if "groove_profile" in node else []
                for v in node.values():
                    out += _profiles(v)
                return out
            return []
        for prof in _profiles(defaults):
            assert key in prof and Path(prof).exists(), prof
            assert json.loads(Path(prof).read_text())["crate"].endswith(key)
            assert (("_posx" in prof) or ("_negx" in prof)) == (pick_side == "-y"), prof
    # 合并技能使用手臂推入，底盘不再有单独平移块。
    d = cfg["skill_defaults"]
    assert d["slide_pushin"]["push"] == "arm"
    assert "slide_in_push_by_base" not in ids and "slide_in_finish" not in ids


def test_slide_pushin_is_one_arm_sequence_with_base_stationary() -> None:
    placed = _place(_SLIDE_PLACE)[-1]
    ctx = _ctx(placed.left.pose, placed.right.pose)
    stages, _ = get_skill("dual_arm.slide_pushin")(ctx, _SLIDE_IN)
    assert [s.name.split("-", 1)[1] for s in stages] == [
        "3-InnerClearOpen", "4-InnerRetreatOpen",
        "5-GraspPushMid", "6-GraspPushEnd", "6b-SeatLowerClosed", "7-ReleaseOuterOpen",
        "8-OuterClearOpen", "9-RetreatOuterOpen",
    ]
    assert stages[-1].left.gripper == 1.0 and stages[-1].right.gripper == 1.0
    with pytest.raises(ValueError, match="base locked"):
        get_skill("dual_arm.slide_pushin")(ctx, {**_SLIDE_IN, "push": "base"})
