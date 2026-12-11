"""托盘网格接近点：由四条边中线、排布和接近方向算出导航位姿。

边中线 prim 在托盘根下，局部 +X 朝外：

- ``edge_mid_pos_x`` / ``edge_mid_neg_x``
- ``edge_mid_pos_y`` / ``edge_mid_neg_y``

``layout`` 把托盘矩形等分成 ``列 × 行``。列 0 在 -X 侧，行 0 在 -Y 侧。
接近 ±Y 时底盘对准该列中心；接近 ±X 时对准该行中心。
``approach_distance`` 是从该边向外的距离。朝向默认指向托盘。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_ALIGN_MARGIN_M = 0.05

EDGE_CHILD_NAMES: dict[str, str] = {
    "+x": "edge_mid_pos_x",
    "-x": "edge_mid_neg_x",
    "+y": "edge_mid_pos_y",
    "-y": "edge_mid_neg_y",
}

_SIDE_ALIASES = {
    "+x": "+x",
    "pos_x": "+x",
    "x+": "+x",
    "-x": "-x",
    "neg_x": "-x",
    "x-": "-x",
    "+y": "+y",
    "pos_y": "+y",
    "y+": "+y",
    "-y": "-y",
    "neg_y": "-y",
    "y-": "-y",
}


@dataclass(frozen=True)
class PalletFrame:
    """托盘平面坐标系，由四条边中线的世界 XY 决定。"""

    center: tuple[float, float]
    x_axis: tuple[float, float]
    y_axis: tuple[float, float]
    half_x: float
    half_y: float


@dataclass(frozen=True)
class PalletApproach:
    x: float
    y: float
    yaw: float
    col: int
    row: int
    layout: tuple[int, int]
    side: str


def edge_prim_path(pallet_prim_path: str, side: str) -> str:
    """``side`` 为 ``+x`` / ``-x`` / ``+y`` / ``-y`` 时，返回对应边中线 prim。"""
    key = parse_approach_side(side)
    root = str(pallet_prim_path).strip().rstrip("/")
    if not root:
        raise ValueError("pallet prim path is empty")
    return f"{root}/{EDGE_CHILD_NAMES[key]}"


def parse_approach_side(raw: str) -> str:
    text = str(raw).strip().lower().replace(" ", "")
    side = _SIDE_ALIASES.get(text)
    if side is None:
        raise ValueError(
            f"approach_side must be +x, -x, +y, or -y, got {raw!r}"
        )
    return side


def parse_layout(raw: str) -> tuple[int, int]:
    """``2x2`` / ``2*2`` / ``3×3`` → ``(列, 行)``。"""
    text = (
        str(raw)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("*", "x")
        .replace("×", "x")
    )
    parts = text.split("x")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"layout must look like 2x2 or 3x3, got {raw!r}")
    try:
        cols = int(parts[0])
        rows = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"layout must look like 2x2 or 3x3, got {raw!r}") from exc
    if cols < 1 or rows < 1:
        raise ValueError(f"layout counts must be >= 1, got {raw!r}")
    return cols, rows


def parse_slot(raw: object) -> tuple[int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return int(raw[0]), int(raw[1])
    raise ValueError(f"slot must be [col, row], got {raw!r}")


def pallet_frame_from_edges(
    pos_x: tuple[float, float],
    neg_x: tuple[float, float],
    pos_y: tuple[float, float],
    neg_y: tuple[float, float],
) -> PalletFrame:
    """四条边中线的世界 XY → 托盘中心、轴向和半宽。"""
    x_axis, half_x = _axis_and_half(pos_x, neg_x, "X")
    y_axis, half_y = _axis_and_half(pos_y, neg_y, "Y")
    center = (
        0.25 * (pos_x[0] + neg_x[0] + pos_y[0] + neg_y[0]),
        0.25 * (pos_x[1] + neg_x[1] + pos_y[1] + neg_y[1]),
    )
    return PalletFrame(
        center=center,
        x_axis=x_axis,
        y_axis=y_axis,
        half_x=half_x,
        half_y=half_y,
    )


def cell_containing(
    frame: PalletFrame,
    layout: tuple[int, int],
    world_xy: tuple[float, float],
    *,
    margin_m: float = _ALIGN_MARGIN_M,
) -> tuple[int, int]:
    """把世界 XY 落到网格格。点落在托盘外超过 ``margin_m`` 时失败。"""
    cols, rows = layout
    local_x, local_y = _to_local(frame, world_xy)
    if (
        local_x < -frame.half_x - margin_m
        or local_x > frame.half_x + margin_m
        or local_y < -frame.half_y - margin_m
        or local_y > frame.half_y + margin_m
    ):
        raise ValueError(
            "align object is outside the pallet grid "
            f"(local=({local_x:.3f}, {local_y:.3f}), "
            f"half=({frame.half_x:.3f}, {frame.half_y:.3f}), margin={margin_m:.3f})"
        )
    col = int(math.floor((local_x + frame.half_x) / (2.0 * frame.half_x / cols)))
    row = int(math.floor((local_y + frame.half_y) / (2.0 * frame.half_y / rows)))
    return min(max(col, 0), cols - 1), min(max(row, 0), rows - 1)


def cell_center(
    frame: PalletFrame,
    layout: tuple[int, int],
    slot: tuple[int, int],
) -> tuple[float, float]:
    """格心在托盘局部 XY。列 0 在 -X，行 0 在 -Y。"""
    cols, rows = int(layout[0]), int(layout[1])
    col, row = int(slot[0]), int(slot[1])
    if cols < 1 or rows < 1:
        raise ValueError(f"layout counts must be >= 1, got {cols}x{rows}")
    if col < 0 or col >= cols or row < 0 or row >= rows:
        raise ValueError(
            f"slot [{col}, {row}] is outside layout {cols}x{rows} "
            "(col 0 is the -X side, row 0 is the -Y side)"
        )
    cell_w = 2.0 * frame.half_x / cols
    cell_h = 2.0 * frame.half_y / rows
    return (
        -frame.half_x + (col + 0.5) * cell_w,
        -frame.half_y + (row + 0.5) * cell_h,
    )


def parent_xy(frame: PalletFrame, local_xy: tuple[float, float]) -> tuple[float, float]:
    """托盘局部 XY → 边中线所在坐标系的 XY。"""
    return _to_world(frame, local_xy)


def pallet_approach_pose(
    frame: PalletFrame,
    *,
    layout: tuple[int, int],
    side: str,
    distance_m: float,
    slot: tuple[int, int],
) -> PalletApproach:
    """边外 ``distance_m`` 处、对准 ``slot`` 的世界平面目标。朝向指向托盘。"""
    approach_side = parse_approach_side(side)
    col, row = int(slot[0]), int(slot[1])
    lane_x, lane_y = cell_center(frame, layout, slot)
    if approach_side == "+y":
        anchor = (lane_x, frame.half_y)
        outward = frame.y_axis
    elif approach_side == "-y":
        anchor = (lane_x, -frame.half_y)
        outward = (-frame.y_axis[0], -frame.y_axis[1])
    elif approach_side == "+x":
        anchor = (frame.half_x, lane_y)
        outward = frame.x_axis
    else:
        anchor = (-frame.half_x, lane_y)
        outward = (-frame.x_axis[0], -frame.x_axis[1])
    ax, ay = _to_world(frame, anchor)
    goal_x = ax + outward[0] * float(distance_m)
    goal_y = ay + outward[1] * float(distance_m)
    yaw = math.atan2(-outward[1], -outward[0])
    return PalletApproach(
        x=goal_x,
        y=goal_y,
        yaw=yaw,
        col=col,
        row=row,
        layout=layout,
        side=approach_side,
    )


def _axis_and_half(
    positive: tuple[float, float],
    negative: tuple[float, float],
    label: str,
) -> tuple[tuple[float, float], float]:
    dx = float(positive[0]) - float(negative[0])
    dy = float(positive[1]) - float(negative[1])
    length = math.hypot(dx, dy)
    if length < 1e-4:
        raise ValueError(f"pallet {label} edge midpoints are coincident")
    return (dx / length, dy / length), 0.5 * length


def _to_local(frame: PalletFrame, world_xy: tuple[float, float]) -> tuple[float, float]:
    dx = float(world_xy[0]) - frame.center[0]
    dy = float(world_xy[1]) - frame.center[1]
    return (
        dx * frame.x_axis[0] + dy * frame.x_axis[1],
        dx * frame.y_axis[0] + dy * frame.y_axis[1],
    )


def _to_world(frame: PalletFrame, local_xy: tuple[float, float]) -> tuple[float, float]:
    return (
        frame.center[0] + frame.x_axis[0] * local_xy[0] + frame.y_axis[0] * local_xy[1],
        frame.center[1] + frame.x_axis[1] * local_xy[0] + frame.y_axis[1] * local_xy[1],
    )
