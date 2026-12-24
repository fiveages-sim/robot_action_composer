"""Pure-Python deterministic telemetry probes reusing ROS 2 and SimBackend state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class ProbeThresholds:
    """Thresholds governing joint saturation, gripper interlock, and drag detection."""

    joint_limit_margin_rad: float = 0.03
    joint_limit_margin_prismatic_m: float = 0.003
    ee_pos_conflict_m: float = 0.05
    ee_orient_conflict_rad: float = 0.25
    gripper_cmd_err_frac: float = 0.12
    gripper_vel_stall_max: float = 1e-3
    gripper_effort_ratio_min: float = 0.80
    drag_vel_min_mps: float = 0.015
    drag_vel_cos_min: float = 0.65
    gripper_link_substrings: tuple[str, ...] = ("gripper", "finger", "pad")
    j6_limit_deg: float = 58.0
    j7_limit_deg: float = 78.0
    j67_diag_limit_deg: float = 110.5
    j67_slope: float = 1.025
    j67_margin_warn_deg: float = 3.0


def _opt_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def parse_urdf_joint_limits(urdf_xml: str) -> dict[str, dict[str, Any]]:
    """Parse revolute/prismatic joint limits from a URDF XML string safely."""
    if not isinstance(urdf_xml, str) or not urdf_xml.strip():
        return {}
    try:
        root = ET.fromstring(urdf_xml)
    except Exception:
        return {}

    limits: dict[str, dict[str, Any]] = {}
    for joint_el in root.findall(".//joint"):
        jname = str(joint_el.attrib.get("name") or "").strip()
        jtype = str(joint_el.attrib.get("type") or "").strip().lower()
        if not jname or jtype not in ("revolute", "prismatic"):
            continue
        lim_el = joint_el.find("limit")
        if lim_el is None:
            continue
        limits[jname] = {
            "type": jtype,
            "lower": _opt_float(lim_el.attrib.get("lower")),
            "upper": _opt_float(lim_el.attrib.get("upper")),
            "effort": _opt_float(lim_el.attrib.get("effort")),
            "velocity": _opt_float(lim_el.attrib.get("velocity")),
        }
    return limits


def _unwrap_pose(raw: Any) -> Any:
    if raw is None:
        return None
    return getattr(raw, "pose", raw)


def _pose_error(cur_pose: Any, tgt_pose: Any) -> tuple[float | None, float | None]:
    """Compute Euclidean position error (m) and geodesic orientation error (rad) silently."""
    cur = _unwrap_pose(cur_pose)
    tgt = _unwrap_pose(tgt_pose)
    if cur is None or tgt is None:
        return None, None
    cp = getattr(cur, "position", None)
    tp = getattr(tgt, "position", None)
    if cp is None or tp is None:
        return None, None
    try:
        pos_err = math.sqrt(
            (float(cp.x) - float(tp.x)) ** 2
            + (float(cp.y) - float(tp.y)) ** 2
            + (float(cp.z) - float(tp.z)) ** 2
        )
    except (AttributeError, TypeError, ValueError):
        return None, None

    orient_err: float | None = None
    co = getattr(cur, "orientation", None)
    to = getattr(tgt, "orientation", None)
    if co is not None and to is not None:
        try:
            q1 = (float(co.x), float(co.y), float(co.z), float(co.w))
            q2 = (float(to.x), float(to.y), float(to.z), float(to.w))
            n1 = math.sqrt(sum(c * c for c in q1))
            n2 = math.sqrt(sum(c * c for c in q2))
            if n1 > 1e-12 and n2 > 1e-12:
                dot = abs(sum((a / n1) * (b / n2) for a, b in zip(q1, q2)))
                dot = max(0.0, min(1.0, dot))
                orient_err = 2.0 * math.acos(dot)
        except (AttributeError, TypeError, ValueError):
            orient_err = None
    return pos_err, orient_err


def _joint_state_arrays(
    latest_js: Any,
) -> tuple[list[str], list[float], list[float], list[float]]:
    if not isinstance(latest_js, Mapping):
        return [], [], [], []
    names = [str(n) for n in (latest_js.get("names") or latest_js.get("name") or ())]
    positions = list(latest_js.get("positions") or latest_js.get("position") or ())
    velocities = list(latest_js.get("velocities") or latest_js.get("velocity") or ())
    efforts = list(latest_js.get("efforts") or latest_js.get("effort") or ())
    return names, positions, velocities, efforts


def _side_from_joint_name(name: str) -> str | None:
    lname = name.lower()
    if "gripper" not in lname and "finger" not in lname:
        return None
    if "left_" in lname or lname.startswith("left"):
        return "left"
    if "right_" in lname or lname.startswith("right"):
        return "right"
    return None


def _is_excluded_from_arm_saturation(name: str) -> bool:
    lname = name.lower()
    return any(tok in lname for tok in ("gripper", "finger", "wheel", "caster"))


class DeterministicProbeCollector:
    """Aggregates zero-print ROS 2 controller probes and SimBackend physics probes."""

    def __init__(
        self,
        interface: Any = None,
        sim_backend: Any = None,
        *,
        thresholds: ProbeThresholds | None = None,
    ) -> None:
        self._interface = interface
        self._sim = sim_backend
        self._th = thresholds or ProbeThresholds()
        self._urdf_source: str | None = None
        self._joint_limits: dict[str, dict[str, Any]] = {}

    def _ensure_joint_limits(self) -> dict[str, dict[str, Any]]:
        if self._interface is None:
            return self._joint_limits
        urdf_xml: str | None = None
        getter = getattr(self._interface, "get_robot_description", None)
        if callable(getter):
            try:
                raw = getter()
                if isinstance(raw, str):
                    urdf_xml = raw
            except Exception:
                urdf_xml = None
        if urdf_xml is None:
            raw = getattr(self._interface, "latest_robot_description", None)
            if isinstance(raw, str):
                urdf_xml = raw
        if urdf_xml and urdf_xml != self._urdf_source:
            self._urdf_source = urdf_xml
            self._joint_limits = parse_urdf_joint_limits(urdf_xml)
        return self._joint_limits

    def _sample_ee_errors(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "left_ee_pos_error_m": None,
            "left_ee_orient_error_rad": None,
            "right_ee_pos_error_m": None,
            "right_ee_orient_error_rad": None,
            "ee_pos_error_m": None,
            "ee_orient_error_rad": None,
        }
        if self._interface is None:
            return out

        pos_vals: list[float] = []
        ori_vals: list[float] = []
        for side in ("left", "right"):
            handler = getattr(self._interface, f"{side}_arm_handler", None)
            if handler is None:
                continue
            get_pose = getattr(handler, "get_pose", None)
            get_target = getattr(handler, "get_target_pose", None)
            if not (callable(get_pose) and callable(get_target)):
                continue
            try:
                pos_err, ori_err = _pose_error(get_pose(), get_target())
            except Exception:
                pos_err, ori_err = None, None
            if pos_err is not None:
                out[f"{side}_ee_pos_error_m"] = round(pos_err, 5)
                pos_vals.append(pos_err)
            if ori_err is not None:
                out[f"{side}_ee_orient_error_rad"] = round(ori_err, 5)
                ori_vals.append(ori_err)
        if pos_vals:
            out["ee_pos_error_m"] = round(max(pos_vals), 5)
        if ori_vals:
            out["ee_orient_error_rad"] = round(max(ori_vals), 5)
        return out

    def _sample_joint_saturation(self) -> list[str]:
        if self._interface is None:
            return []
        limits = self._ensure_joint_limits()
        if not limits:
            return []
        names, positions, _vels, _effs = _joint_state_arrays(
            getattr(self._interface, "latest_joint_state", None)
        )
        saturated: list[str] = []
        for idx, jname in enumerate(names):
            if idx >= len(positions) or _is_excluded_from_arm_saturation(jname):
                continue
            lim = limits.get(jname)
            if not lim:
                continue
            pos = _opt_float(positions[idx])
            if pos is None:
                continue
            lo = lim.get("lower")
            hi = lim.get("upper")
            margin = (
                self._th.joint_limit_margin_prismatic_m
                if lim.get("type") == "prismatic"
                else self._th.joint_limit_margin_rad
            )
            if (lo is not None and pos <= float(lo) + margin) or (
                hi is not None and pos >= float(hi) - margin
            ):
                saturated.append(jname)
        return saturated

    def _sample_j67_margins(self) -> tuple[dict[str, float], float | None, bool]:
        """Compute wrist J6/J7 octagon coupling margins (deg) when *_joint6/7 exist."""
        if self._interface is None:
            return {}, None, False
        names, positions, _vels, _effs = _joint_state_arrays(
            getattr(self._interface, "latest_joint_state", None)
        )
        by_name: dict[str, float] = {}
        for idx, jname in enumerate(names):
            if idx >= len(positions):
                continue
            val = _opt_float(positions[idx])
            if val is not None:
                by_name[jname.lower()] = val
        margins: dict[str, float] = {}
        for side in ("left", "right"):
            j6_rad = by_name.get(f"{side}_joint6")
            j7_rad = by_name.get(f"{side}_joint7")
            if j6_rad is None or j7_rad is None:
                continue
            a6 = abs(math.degrees(j6_rad))
            a7 = abs(math.degrees(j7_rad))
            margin = min(
                self._th.j6_limit_deg - a6,
                self._th.j7_limit_deg - a7,
                self._th.j67_diag_limit_deg - (self._th.j67_slope * a6 + a7),
            )
            margins[side] = round(margin, 2)
        if not margins:
            return {}, None, False
        min_margin = min(margins.values())
        return margins, min_margin, bool(min_margin <= self._th.j67_margin_warn_deg)

    def _sample_fsm_and_wbc(self) -> dict[str, Any]:
        if self._interface is None:
            return {"fsm_state": None, "fsm_in_hold": None, "wbc_state": None}

        fsm_state: int | None = None
        get_fsm = getattr(self._interface, "get_fsm_state", None)
        if callable(get_fsm):
            try:
                raw = get_fsm()
                if raw is not None:
                    fsm_state = int(raw)
            except Exception:
                fsm_state = None
        if fsm_state is None:
            raw_attr = getattr(self._interface, "_current_fsm_state", None)
            if raw_attr is not None:
                try:
                    fsm_state = int(raw_attr)
                except (TypeError, ValueError):
                    fsm_state = None

        wbc_raw = getattr(self._interface, "wbc_state", None)
        wbc_dict: dict[str, int] | None = None
        if wbc_raw is not None:
            wbc_dict = {}
            for field in (
                "base_state",
                "body_state",
                "bimanual_state",
                "left_arm_state",
                "right_arm_state",
            ):
                val = getattr(wbc_raw, field, None)
                if val is not None:
                    try:
                        wbc_dict[field] = int(val)
                    except (TypeError, ValueError):
                        pass
            if not wbc_dict:
                wbc_dict = None

        return {
            "fsm_state": fsm_state,
            "fsm_in_hold": bool(fsm_state == 2) if fsm_state is not None else None,
            "wbc_state": wbc_dict,
        }

    def _sample_grippers(self) -> dict[str, dict[str, Any]]:
        if self._interface is None:
            return {}
        limits = self._ensure_joint_limits()
        names, positions, velocities, efforts = _joint_state_arrays(
            getattr(self._interface, "latest_joint_state", None)
        )

        js_by_side: dict[str, tuple[str, float | None, float | None, float | None]] = {}
        for idx, jname in enumerate(names):
            side = _side_from_joint_name(jname)
            if side is None:
                continue
            pos = _opt_float(positions[idx]) if idx < len(positions) else None
            vel = _opt_float(velocities[idx]) if idx < len(velocities) else None
            eff = _opt_float(efforts[idx]) if idx < len(efforts) else None
            js_by_side[side] = (jname, pos, vel, eff)

        grippers: dict[str, dict[str, Any]] = {}
        for side in ("left", "right"):
            handler = getattr(self._interface, f"{side}_gripper_handler", None)
            jname, pos, vel, eff = js_by_side.get(side, ("", None, None, None))
            if pos is None and handler is not None:
                hist = getattr(handler, "position_history", None)
                if hist:
                    pos = _opt_float(hist[-1])
            if handler is None and pos is None:
                continue

            cfg = getattr(handler, "config", None) if handler is not None else None
            lo = _opt_float(getattr(cfg, "gripper_min_position", None))
            hi = _opt_float(getattr(cfg, "gripper_max_position", None))
            span = (hi - lo) if (lo is not None and hi is not None and abs(hi - lo) > 1e-9) else None

            open_frac: float | None = None
            if pos is not None and lo is not None and span is not None:
                open_frac = max(0.0, min(1.0, (pos - lo) / span))

            cmd_pos = _opt_float(getattr(handler, "target_position", None)) if handler is not None else None
            cmd_frac: float | None = None
            if cmd_pos is not None and lo is not None and span is not None:
                cmd_frac = max(0.0, min(1.0, (cmd_pos - lo) / span))

            raw_is_open = getattr(handler, "is_open", None) if handler is not None else None
            is_open_cmd: bool | None = bool(raw_is_open) if raw_is_open is not None else None
            if is_open_cmd is None and cmd_frac is not None:
                is_open_cmd = cmd_frac >= 0.5

            cmd_err_frac: float | None = None
            if cmd_frac is not None and open_frac is not None:
                cmd_err_frac = abs(cmd_frac - open_frac)

            eff_limit = (limits.get(jname) or {}).get("effort") if jname else None
            eff_ratio: float | None = None
            if eff is not None and eff_limit is not None and float(eff_limit) > 1e-9:
                eff_ratio = abs(eff) / float(eff_limit)

            kinematic_stalled = bool(
                cmd_err_frac is not None
                and cmd_err_frac >= self._th.gripper_cmd_err_frac
                and vel is not None
                and abs(vel) <= self._th.gripper_vel_stall_max
            )
            stalled_interlock = bool(
                kinematic_stalled
                and eff_ratio is not None
                and eff_ratio >= self._th.gripper_effort_ratio_min
            )

            grippers[side] = {
                "joint": jname or None,
                "actual_pos": round(pos, 5) if pos is not None else None,
                "open_fraction": round(open_frac, 4) if open_frac is not None else None,
                "cmd_pos": round(cmd_pos, 5) if cmd_pos is not None else None,
                "cmd_open_fraction": round(cmd_frac, 4) if cmd_frac is not None else None,
                "is_open_cmd": is_open_cmd,
                "cmd_error_frac": round(cmd_err_frac, 4) if cmd_err_frac is not None else None,
                "velocity": round(vel, 6) if vel is not None else None,
                "effort": round(eff, 4) if eff is not None else None,
                "effort_limit": round(float(eff_limit), 4) if eff_limit is not None else None,
                "effort_ratio": round(eff_ratio, 4) if eff_ratio is not None else None,
                "kinematic_stalled": kinematic_stalled,
                "stalled_interlock": stalled_interlock,
            }
        return grippers

    def _sample_sim_physics(self, target_prim: str | None) -> dict[str, Any]:
        if self._sim is None or not target_prim:
            return {"contact_available": False}

        out: dict[str, Any] = {
            "contact_available": False,
            "gripper_contact_active": None,
            "contacting_gripper_links": [],
            "all_contacting_links": [],
            "target_net_contact_force_n": None,
            "target_net_contact_force_norm_n": None,
            "target_linear_vel_mps": None,
            "target_linear_speed_mps": None,
            "velocity_coupled_drag": False,
        }

        query_contacts = getattr(self._sim, "query_contacts", None)
        if callable(query_contacts):
            try:
                c_res = query_contacts(
                    target_prim,
                    other_substrings=self._th.gripper_link_substrings,
                )
                if isinstance(c_res, Mapping):
                    avail = bool(c_res.get("available", False))
                    out["contact_available"] = avail
                    if avail:
                        matched = [str(x) for x in (c_res.get("matched_links") or ())]
                        all_links = [str(x) for x in (c_res.get("contacting_links") or ())]
                        raw_in = c_res.get("in_contact")
                        out["gripper_contact_active"] = (
                            bool(raw_in) if raw_in is not None else bool(matched)
                        )
                        out["contacting_gripper_links"] = matched
                        out["all_contacting_links"] = all_links
                    f_vec = c_res.get("target_net_contact_force_n")
                    f_norm = _opt_float(c_res.get("target_net_contact_force_norm_n"))
                    if isinstance(f_vec, Sequence) and len(f_vec) >= 3:
                        out["target_net_contact_force_n"] = [
                            round(float(f_vec[0]), 4),
                            round(float(f_vec[1]), 4),
                            round(float(f_vec[2]), 4),
                        ]
                    if f_norm is not None:
                        out["target_net_contact_force_norm_n"] = round(f_norm, 4)
            except Exception:
                pass

        get_vels = getattr(self._sim, "get_body_velocities", None)
        if callable(get_vels):
            try:
                t_vels = get_vels([target_prim])
                t_entry = None
                if isinstance(t_vels, Mapping):
                    t_entry = t_vels.get(target_prim) or (
                        next(iter(t_vels.values())) if t_vels else None
                    )
                t_lv: tuple[float, float, float] | None = None
                t_spd: float | None = None
                if isinstance(t_entry, Mapping):
                    raw_lv = t_entry.get("linear_velocity")
                    if isinstance(raw_lv, Sequence) and len(raw_lv) >= 3:
                        t_lv = (float(raw_lv[0]), float(raw_lv[1]), float(raw_lv[2]))
                        out["target_linear_vel_mps"] = [
                            round(t_lv[0], 5),
                            round(t_lv[1], 5),
                            round(t_lv[2], 5),
                        ]
                    t_spd = _opt_float(t_entry.get("linear_speed"))
                    if t_spd is not None:
                        out["target_linear_speed_mps"] = round(t_spd, 5)
                    if out["target_net_contact_force_n"] is None:
                        f_vec = t_entry.get("net_contact_force_n")
                        f_norm = _opt_float(t_entry.get("net_contact_force_norm_n"))
                        if isinstance(f_vec, Sequence) and len(f_vec) >= 3:
                            out["target_net_contact_force_n"] = [
                                round(float(f_vec[0]), 4),
                                round(float(f_vec[1]), 4),
                                round(float(f_vec[2]), 4),
                            ]
                        if f_norm is not None:
                            out["target_net_contact_force_norm_n"] = round(f_norm, 4)

                if t_lv is not None:
                    s_t = math.sqrt(sum(c * c for c in t_lv))
                    if s_t >= self._th.drag_vel_min_mps:
                        g_vels = get_vels(substrings=self._th.gripper_link_substrings)
                        if isinstance(g_vels, Mapping) and g_vels:
                            c_links = set(out["contacting_gripper_links"])
                            candidates = (
                                {k: g_vels[k] for k in c_links if k in g_vels}
                                if c_links
                                else g_vels
                            )
                            for g_entry in candidates.values():
                                if not isinstance(g_entry, Mapping):
                                    continue
                                raw_gv = g_entry.get("linear_velocity")
                                if not isinstance(raw_gv, Sequence) or len(raw_gv) < 3:
                                    continue
                                g_lv = (float(raw_gv[0]), float(raw_gv[1]), float(raw_gv[2]))
                                s_g = math.sqrt(sum(c * c for c in g_lv))
                                if s_g < self._th.drag_vel_min_mps:
                                    continue
                                cos_sim = (
                                    t_lv[0] * g_lv[0] + t_lv[1] * g_lv[1] + t_lv[2] * g_lv[2]
                                ) / (s_t * s_g)
                                if cos_sim >= self._th.drag_vel_cos_min:
                                    out["velocity_coupled_drag"] = True
                                    break
            except Exception:
                pass

        return out

    def _sample_body_pose(self) -> dict[str, Any] | None:
        if self._interface is None:
            return None
        get_body = getattr(self._interface, "get_body_current_pose", None)
        if not callable(get_body):
            return None
        try:
            pose = get_body()
        except Exception:
            return None
        if pose is None or not hasattr(pose, "position"):
            return None
        raw_frame = str(
            getattr(self._interface, "body_current_pose_frame_id", None) or ""
        ).strip().lstrip("/")
        resolved_frame = raw_frame or "base_footprint"
        if raw_frame and raw_frame not in ("base_footprint", "base_link"):
            tf_fn = getattr(self._interface, "transform_pose", None)
            transformed = None
            if callable(tf_fn):
                try:
                    transformed = tf_fn(pose, raw_frame, "base_footprint", timeout=0.05)
                except Exception:
                    transformed = None
            if transformed is not None and hasattr(transformed, "position"):
                pose = transformed
                resolved_frame = "base_footprint"
            elif raw_frame in ("world", "odom", "map"):
                # Avoid misinterpreting world/odom X coordinate as base-relative torso lean.
                return None
        x = _opt_float(getattr(pose.position, "x", None))
        y = _opt_float(getattr(pose.position, "y", None))
        z = _opt_float(getattr(pose.position, "z", None))
        if x is None or z is None:
            return None
        out: dict[str, Any] = {
            "frame_id": resolved_frame,
            "x_m": round(x, 4),
            "y_m": round(y, 4) if y is not None else None,
            "z_m": round(z, 4),
        }
        ori = getattr(pose, "orientation", None)
        if ori is not None:
            qx = _opt_float(getattr(ori, "x", None))
            qy = _opt_float(getattr(ori, "y", None))
            qz = _opt_float(getattr(ori, "z", None))
            qw = _opt_float(getattr(ori, "w", None))
            if None not in (qx, qy, qz, qw):
                sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
                out["pitch_deg"] = round(math.degrees(math.asin(sinp)), 2)
        return out

    def sample_fast(self, *, step_context: str = "") -> dict[str, Any]:
        """In-memory ROS telemetry snapshot (zero sim service RPCs; safe for high-rate loops)."""
        ee = self._sample_ee_errors()
        sat = self._sample_joint_saturation()
        j67_margins, min_j67, j67_sat = self._sample_j67_margins()
        fsm_wbc = self._sample_fsm_and_wbc()
        grippers = self._sample_grippers()
        body_pose = self._sample_body_pose()

        stalled_interlock = any(
            bool(g.get("stalled_interlock")) for g in grippers.values()
        )
        return {
            "step_context": step_context,
            "ee_pos_error_m": ee.get("ee_pos_error_m"),
            "ee_orient_error_rad": ee.get("ee_orient_error_rad"),
            "ee_errors": ee,
            "saturated_joints": sat,
            "j67_margins_deg": j67_margins,
            "min_j67_margin_deg": min_j67,
            "j67_saturated": j67_sat,
            "fsm_state": fsm_wbc.get("fsm_state"),
            "fsm_in_hold": fsm_wbc.get("fsm_in_hold"),
            "wbc_state": fsm_wbc.get("wbc_state"),
            "body_pose": body_pose,
            "grippers": grippers,
            "gripper_stalled_interlock": stalled_interlock,
        }

    def sample(
        self,
        *,
        target_prim: str | None = None,
        step_context: str = "",
        base_fast: Mapping[str, Any] | None = None,
        sim_physics_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Collect structured telemetry evidence from ROS 2 interface and SimBackend."""
        if base_fast is not None:
            base = dict(base_fast)
            base["step_context"] = step_context
        else:
            base = self.sample_fast(step_context=step_context)
        sim_phys = (
            dict(sim_physics_override)
            if sim_physics_override is not None
            else self._sample_sim_physics(target_prim)
        )
        base["gripper_contact_active"] = sim_phys.get("gripper_contact_active")
        base["velocity_coupled_drag"] = bool(sim_phys.get("velocity_coupled_drag", False))
        base["sim_physics"] = sim_phys
        return base
