"""Predict the task ``judge:`` verdicts from the dry-run world (ideal tracking).

If a rule already fails here, the live run will fail too (or the rule is wrong):
e.g. an ``expected_object_up_axis`` that does not match the commanded flip, a place
``target_offset_xyz`` that does not match ``object_position_offset``, or a grasp that
never encloses the object.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from robot_action_composer.preflight.usd_world import T_to_pose


def _quat(T: np.ndarray) -> tuple[float, float, float, float]:
    return T_to_pose(T)[1]


def make_judge_evaluator(objects: Mapping[str, Any] | None, active_object: str | None):
    from ros2_robot_interface.utils.quat_pose import (  # noqa: PLC0415
        quat_conjugate,
        quat_multiply,
        quat_normalize,
        rotate_vector_by_quat,
    )

    from robot_action_composer.task_runtime.judge import (  # noqa: PLC0415
        _axis_unit,
        _block_matches_rule,
        _canonical_wrap_deg,
        _quat_geodesic_deg,
        _vec3,
    )

    objs = dict(objects or {})

    def _prim(rule: Any, key_param: str = "object_prim_path", key_name: str | None = None) -> str:
        explicit = str(rule.params.get(key_param) or "").strip()
        if explicit:
            return explicit
        key = (key_name if key_name is not None else rule.object_key) or active_object or ""
        entry = objs.get(str(key).strip()) if key else None
        return str(entry.get("object_prim_path") or "") if isinstance(entry, Mapping) else ""

    def evaluate(dr: Any, spec: Any, pre: Mapping[str, np.ndarray], rules: Sequence[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rule in rules:
            if not _block_matches_rule(spec, rule):
                continue
            if rule.check in ("undisturbed", "base_motion", "clearance", "suction_contact"):
                continue
            prim = _prim(rule)
            body = dr.world.body_of(prim) if prim else None
            if body is None:
                continue
            T_pre = pre.get(body, dr.world.body_T(body))
            T_post = dr.world.body_T(body)
            holders = set(dr.holders.get(body, []))
            p = rule.params
            metrics: dict[str, Any] = {"holders": sorted(holders)}
            code: str | None = None
            msg = ""
            chk = rule.check
            if chk in ("grasp", "held", "rotation") and (chk != "rotation" or bool(p.get("require_held", True))):
                missing = [a for a in rule.arms if a not in holders]
                if missing:
                    code = {"grasp": "GRASP_MISSED_EMPTY", "held": "HELD_GRIPPER_EMPTY"}.get(chk, "ROTATION_GRIP_LOST")
                    msg = f"arms {missing} do not hold the object"
            z = float(T_post[2, 3])
            metrics["after_z_m"] = round(z, 4)
            if code is None and p.get("min_z_m") is not None and z < float(p["min_z_m"]):
                code, msg = "TARGET_DROPPED", f"z={z:.3f} < {float(p['min_z_m']):.3f}"
            if code is None and chk == "grasp":
                dz = z - float(T_pre[2, 3])
                drift = _quat_geodesic_deg(_quat(T_pre), _quat(T_post))
                metrics.update(lift_dz_m=round(dz, 4), orient_drift_deg=round(drift, 2))
                if float(p.get("lift_min_m", 0.0) or 0.0) > 0 and dz < float(p["lift_min_m"]):
                    code, msg = "TARGET_NOT_LIFTED", f"lift {dz:.3f} < {float(p['lift_min_m']):.3f}"
                elif p.get("max_orient_drift_deg") is not None and drift > float(p["max_orient_drift_deg"]):
                    code, msg = "GRASP_UNSTABLE_TILT", f"drift {drift:.1f}deg"
            if code is None and chk == "rotation":
                q_b, q_a = _quat(T_pre), _quat(T_post)
                q_rel = quat_normalize(quat_multiply(quat_conjugate(q_b), q_a))
                if q_rel[3] < 0.0:
                    q_rel = tuple(-c for c in q_rel)
                vn = math.sqrt(q_rel[0] ** 2 + q_rel[1] ** 2 + q_rel[2] ** 2)
                exp = float(p.get("expected_delta_deg", 90.0))
                ang_tol = float(p.get("angle_tol_deg", 20.0))
                ax_tol = float(p.get("axis_tol_deg", 25.0))
                up_ok = True
                if p.get("expected_object_up_axis") is not None:
                    up = _axis_unit(p["expected_object_up_axis"], name="expected_object_up_axis")
                    wd = rotate_vector_by_quat(up, q_a)
                    up_err = math.degrees(math.acos(max(-1.0, min(1.0, wd[2]))))
                    metrics["up_axis_err_deg"] = round(up_err, 1)
                    up_ok = up_err <= float(p.get("up_axis_tol_deg", 22.0))
                if p.get("axis_in_object") is not None:
                    u = _axis_unit(p["axis_in_object"], name="axis_in_object")
                    proj = q_rel[0] * u[0] + q_rel[1] * u[1] + q_rel[2] * u[2]
                    actual = _canonical_wrap_deg(math.degrees(2.0 * math.atan2(proj, q_rel[3])))
                    if vn > 1e-6:
                        cos_ax = (q_rel[0] * u[0] + q_rel[1] * u[1] + q_rel[2] * u[2]) / vn
                        cos_ax *= 1.0 if exp >= 0 else -1.0
                        ax_err = math.degrees(math.acos(max(-1.0, min(1.0, cos_ax))))
                    else:
                        ax_err = 180.0
                    metrics.update(actual_angle_deg=round(actual, 1), axis_err_deg=round(ax_err, 1))
                    if not (abs(_canonical_wrap_deg(actual - exp)) <= ang_tol and ax_err <= ax_tol and up_ok):
                        code = "ROTATION_FAILED"
                        msg = f"angle={actual:+.1f} (exp {exp:+.1f}) axis_err={ax_err:.1f} up_err={metrics.get('up_axis_err_deg', '-')}"
                elif not up_ok:
                    code, msg = "ROTATION_FAILED", f"up_err={metrics.get('up_axis_err_deg')}"
            if code is None and chk == "place":
                if p.get("world_box_min_xyz") is not None or p.get("world_box_max_xyz") is not None:
                    # Free-falling material (e.g. poured fruit) is not simulated offline.
                    metrics["world_box"] = "not predicted offline (dynamic material); verify with motion-verify"
                ref = _prim(rule, "reference_object_prim_path", str(p.get("reference_object_key") or "") or None)
                if ref:
                    Tr = dr.world.world_T(ref)
                    rel = Tr[:3, :3].T @ (T_post[:3, 3] - Tr[:3, 3])
                    metrics["rel_offset_m"] = [round(float(v), 4) for v in rel]
                    if p.get("target_offset_xyz") is not None:
                        tx, ty, _tz = _vec3(p["target_offset_xyz"], name="target_offset_xyz")
                        err_xy = math.hypot(rel[0] - tx, rel[1] - ty)
                        metrics["err_xy_m"] = round(err_xy, 4)
                        if p.get("tol_xy_m") is not None and err_xy > float(p["tol_xy_m"]):
                            code, msg = "PLACEMENT_OUT_OF_TOLERANCE", f"err_xy={err_xy:.3f}"
                    if code is None and p.get("min_z_offset_m") is not None and rel[2] < float(p["min_z_offset_m"]):
                        code, msg = "PLACEMENT_OUT_OF_TOLERANCE", f"rel_z={rel[2]:.3f} < min"
                    if code is None and p.get("max_z_offset_m") is not None and rel[2] > float(p["max_z_offset_m"]):
                        code, msg = "PLACEMENT_OUT_OF_TOLERANCE", f"rel_z={rel[2]:.3f} > max"
                    if code is None and p.get("expected_rel_yaw_deg") is not None:
                        q_rel_r = quat_normalize(quat_multiply(quat_conjugate(_quat(Tr)), _quat(T_post)))
                        siny = 2.0 * (q_rel_r[3] * q_rel_r[2] + q_rel_r[0] * q_rel_r[1])
                        cosy = 1.0 - 2.0 * (q_rel_r[1] * q_rel_r[1] + q_rel_r[2] * q_rel_r[2])
                        rel_yaw = _canonical_wrap_deg(math.degrees(math.atan2(siny, cosy)))
                        exp_yaw = float(p["expected_rel_yaw_deg"])
                        tol_yaw = float(p.get("rel_yaw_tol_deg", 5.0))
                        err_yaw = abs(_canonical_wrap_deg(rel_yaw - exp_yaw))
                        metrics["rel_yaw_deg"] = round(rel_yaw, 2)
                        metrics["rel_yaw_err_deg"] = round(err_yaw, 2)
                        if err_yaw > tol_yaw:
                            code = "PLACE_WRONG_ORIENTATION"
                            msg = f"rel_yaw={rel_yaw:+.2f}deg (exp {exp_yaw:+.2f}±{tol_yaw:.2f}deg)"
                if code is None and p.get("expected_object_up_axis") is not None:
                    up = _axis_unit(p["expected_object_up_axis"], name="expected_object_up_axis")
                    wd = rotate_vector_by_quat(up, _quat(T_post))
                    up_err = math.degrees(math.acos(max(-1.0, min(1.0, wd[2]))))
                    metrics["up_axis_err_deg"] = round(up_err, 1)
                    if up_err > float(p.get("up_axis_tol_deg", 22.0)):
                        code, msg = "PLACE_WRONG_ORIENTATION", f"up_err={up_err:.1f}deg"
                if code is None and bool(p.get("require_grippers_open", True)):
                    stuck = [a for a in rule.arms if dr.robot.grip_open.get(a, 1.0) < float(p.get("grip_open_min", 0.7))]
                    if stuck or holders:
                        code, msg = "GRIPPER_NOT_OPEN_AFTER_PLACE", f"still holding/closed: {sorted(set(stuck) | holders)}"
            status = "FAIL" if code else "PASS"
            entry = {"rule": rule.name, "block": str(spec.id or spec.skill), "check": chk, "status": status, "code": code, "summary": msg, "metrics": metrics}
            out.append(entry)
            if code:
                prev_stage = dr._stage
                dr._stage = f"judge:{rule.name}"
                dr._issue("FAIL", "JUDGE_PREDICT_FAIL", f"rule {rule.name} would fail [{code}] {msg}")
                dr._stage = prev_stage
        return out

    return evaluate


__all__ = ["make_judge_evaluator"]
