"""托盘 2×2 / 3×3 接近点：边中线 + 方向 + 距离。"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_GRID_PATH = _ROOT / "robot_action_composer" / "task_runtime" / "pallet_grid.py"


def _load_pallet_grid():
    """Load pallet_grid.py without importing task_runtime (avoids rclpy)."""
    name = "rac_pallet_grid_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _GRID_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


grid = _load_pallet_grid()
cell_center = grid.cell_center
cell_containing = grid.cell_containing
edge_prim_path = grid.edge_prim_path
pallet_approach_pose = grid.pallet_approach_pose
pallet_frame_from_edges = grid.pallet_frame_from_edges
parent_xy = grid.parent_xy
parse_layout = grid.parse_layout


# 当前 pallet.usdc 四条边中线（托盘局部 = 该场景世界 XY）。
_EDGES = {
    "+x": (0.6047228103545592, -0.0007287562762213207),
    "-x": (-0.5952773207756579, -0.0007287562762213207),
    "+y": (0.0047227447894506724, 0.3992712973679607),
    "-y": (0.0047227447894506724, -0.40072880992040333),
}


def _axis_aligned_frame():
    return pallet_frame_from_edges(
        _EDGES["+x"], _EDGES["-x"], _EDGES["+y"], _EDGES["-y"]
    )


def test_layout_accepts_star_and_times() -> None:
    assert parse_layout("2*2") == (2, 2)
    assert parse_layout("3×3") == (3, 3)
    assert parse_layout("2x3") == (2, 3)


def test_edge_prim_path_uses_pallet_root() -> None:
    assert (
        edge_prim_path("/World/default/pallet", "+y")
        == "/World/default/pallet/edge_mid_pos_y"
    )


def test_cell_center_corner_and_gray_slot() -> None:
    frame = _axis_aligned_frame()
    # 2×2 角格 [0,0] = -X/-Y；灰箱所在 [0,1] 局部格心约 (-0.3, 0.2)。
    assert cell_center(frame, (2, 2), (0, 0)) == pytest.approx((-0.3, -0.2), abs=1e-3)
    assert cell_center(frame, (2, 2), (0, 1)) == pytest.approx((-0.3, 0.2), abs=1e-3)
    # 边中线所在系（此托盘中心接近世界原点）下，[0,1] 与灰箱世界 XY (-0.3, 0.2) 同格。
    gray_xy = parent_xy(frame, cell_center(frame, (2, 2), (0, 1)))
    assert gray_xy == pytest.approx((-0.2953, 0.1993), abs=1e-3)
    assert cell_containing(frame, (2, 2), (-0.3, 0.2)) == (0, 1)
    corner_xy = parent_xy(frame, cell_center(frame, (2, 2), (0, 0)))
    assert corner_xy[0] == pytest.approx(gray_xy[0], abs=1e-6)
    assert corner_xy[1] == pytest.approx(-0.2007, abs=1e-3)


def test_gray_crate_snaps_to_neg_x_pos_y_cell() -> None:
    frame = _axis_aligned_frame()
    # crate_gray_04 世界 XY，相对托盘原点 (-0.3, 0.2)。
    slot = cell_containing(frame, (2, 2), (-0.3, 0.2))
    assert slot == (0, 1)


def test_plus_y_approach_aligns_gray_column_and_faces_pallet() -> None:
    frame = _axis_aligned_frame()
    approach = pallet_approach_pose(
        frame,
        layout=(2, 2),
        side="+y",
        distance_m=0.8,
        slot=(0, 1),
    )
    # 列中心在包围盒 -X 半格，边外 0.8 m。原先手写落点约 (-0.30, 1.20)。
    assert approach.x == pytest.approx(-0.2953, abs=1e-3)
    assert approach.y == pytest.approx(1.1993, abs=1e-3)
    assert approach.yaw == pytest.approx(-math.pi / 2)


def test_three_by_three_middle_cell_from_plus_x() -> None:
    frame = pallet_frame_from_edges(
        (0.5, 0.0),
        (-0.5, 0.0),
        (0.0, 0.5),
        (0.0, -0.5),
    )
    approach = pallet_approach_pose(
        frame,
        layout=(3, 3),
        side="+x",
        distance_m=0.5,
        slot=(1, 1),
    )
    assert approach.x == pytest.approx(1.0)
    assert approach.y == pytest.approx(0.0)
    # 面向 -X。atan2(0, -1) 为 ±π，是同一个朝向。
    assert math.atan2(math.sin(approach.yaw - math.pi), math.cos(approach.yaw - math.pi)) == pytest.approx(0.0)


def test_rotated_pallet_approach_follows_local_axes() -> None:
    # 1.2 x 0.8 托盘，中心 (1, 2)，绕 Z 转 +90°：局部 +X → 世界 +Y。
    frame = pallet_frame_from_edges(
        (1.0, 2.6),
        (1.0, 1.4),
        (0.6, 2.0),
        (1.4, 2.0),
    )
    approach = pallet_approach_pose(
        frame,
        layout=(2, 2),
        side="+y",
        distance_m=0.8,
        slot=(0, 0),
    )
    assert approach.x == pytest.approx(-0.2)
    assert approach.y == pytest.approx(1.7)
    assert approach.yaw == pytest.approx(0.0)


def test_align_object_outside_pallet_is_rejected() -> None:
    frame = _axis_aligned_frame()
    with pytest.raises(ValueError, match="outside the pallet"):
        cell_containing(frame, (2, 2), (3.0, 0.0))
