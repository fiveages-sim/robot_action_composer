"""Resolve the planning URDF + OCS2 task file that the live controller would use.

Order (first hit wins):

1. explicit CLI paths (``--urdf`` / ``--ocs2-info``);
2. ``robot.yaml`` ``preflight.planning_urdf`` / ``preflight.ocs2_info``;
3. regenerate through ``robot_common_launch`` (same xacro + cache as the live
   ``ROS2ControlLaunch`` emit), using robot / EE types / ``infoFile`` read from the
   env USD ``ROS2ControlLaunch`` node and ``Robot`` / ``EE`` variants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

_DEFAULT_INFO_CANDIDATES = ("mobile_base_tcp", "mobile_base", "fixed_base_tcp", "fixed_base")
_ARM_CHILDREN = {"left": ("Left_Arm", "left_arm", "Arm_Left"), "right": ("Right_Arm", "right_arm", "Arm_Right")}


@dataclass
class ControlLaunchSpec:
    """What the env USD asks the live controller to launch."""

    node_path: str = ""
    robot: str = ""
    mode: str = ""
    info_file: str = ""
    left_type: str = ""
    right_type: str = ""
    robot_type: str = ""


@dataclass
class RobotAssets:
    robot_name: str
    urdf_path: Path
    info_path: Path | None
    launch: ControlLaunchSpec = field(default_factory=ControlLaunchSpec)
    notes: list[str] = field(default_factory=list)


def _variant_selection(prim: Any, name: str) -> str:
    try:
        vsets = prim.GetVariantSets()
        if not vsets.HasVariantSet(name):
            return ""
        return str(vsets.GetVariantSet(name).GetVariantSelection() or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _ee_key(selection: str) -> str:
    s = (selection or "").strip()
    if not s or s.lower() == "none":
        return ""
    return s if s.startswith("AG2F") else s.lower()


def read_control_launch_spec(stage: Any, robot_root: str = "") -> ControlLaunchSpec:
    """Read ``ROS2ControlLaunch`` inputs and Robot/EE variants from an opened USD stage."""
    spec = ControlLaunchSpec()
    node = None
    for prim in stage.Traverse():
        if prim.GetName() == "ROS2ControlLaunch" or "ControlLaunch" in prim.GetName():
            if robot_root and not str(prim.GetPath()).startswith(robot_root.rstrip("/") + "/"):
                continue
            node = prim
            break
    if node is not None:
        spec.node_path = str(node.GetPath())

        def _inp(name: str) -> str:
            attr = node.GetAttribute(f"inputs:{name}")
            val = attr.Get() if attr and attr.IsValid() else None
            return str(val or "").strip()

        spec.robot = _inp("robot")
        spec.mode = _inp("mode")
        spec.info_file = _inp("infoFile")
        spec.robot_type = _inp("type")

    # Walk ancestors of the node (or the robot root) for Robot / EE variants.
    start = spec.node_path or robot_root
    path = start.rstrip("/")
    roots: list[Any] = []
    while path:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            roots.append(prim)
        parent = path.rsplit("/", 1)[0]
        if parent == path:
            break
        path = parent
    for prim in roots:
        if not spec.robot:
            sel = _variant_selection(prim, "Robot")
            if sel and sel.lower() not in ("none", "robot"):
                spec.robot = sel
        if not spec.left_type:
            spec.left_type = _ee_key(_variant_selection(prim, "EE_Left"))
        if not spec.right_type:
            spec.right_type = _ee_key(_variant_selection(prim, "EE_Right"))
    for side in ("left", "right"):
        if getattr(spec, f"{side}_type"):
            continue
        for prim in roots:
            for child in _ARM_CHILDREN[side]:
                arm = stage.GetPrimAtPath(f"{prim.GetPath()}/{child}")
                if arm and arm.IsValid():
                    key = _ee_key(_variant_selection(arm, "EE"))
                    if key:
                        setattr(spec, f"{side}_type", key)
                        break
            if getattr(spec, f"{side}_type"):
                break
    return spec


def _ros_setup_scripts() -> list[str]:
    out: list[str] = []
    for raw in (os.environ.get("FA_ROS_SETUP", ""), "/opt/ros/jazzy/setup.bash"):
        if raw and os.path.isfile(raw) and raw not in out:
            out.append(raw)
    ws = os.environ.get("FA_ROS_WS", "").strip() or os.path.expanduser("~/ros2_ws")
    ws_setup = os.path.join(ws, "install", "setup.bash")
    if os.path.isfile(ws_setup):
        out.append(ws_setup)
    return out


_GEN_SNIPPET = r"""
import json, sys
from robot_common_launch.common import robot_utils as ru
args = json.loads(sys.argv[1])
cfg = {k: v for k, v in args["launch"].items() if v}
res = ru.build_planning_urdf_launch_params(args["robot"], cfg, planning_scope=args["scope"]) or {}
pkg = ru.get_robot_package_path(args["robot"]) or ""
print("@@RESULT@@" + json.dumps({"urdf": res.get("planning_urdf_path", ""), "pkg": pkg}))
"""


def _generate_planning_urdf(robot: str, launch: ControlLaunchSpec, scope: str) -> tuple[str, str]:
    payload = json.dumps(
        {
            "robot": robot,
            "scope": scope,
            "launch": {
                "left_type": launch.left_type,
                "right_type": launch.right_type,
                "type": launch.robot_type,
            },
        }
    )
    try:  # already in a sourced ROS env
        from robot_common_launch.common import robot_utils as ru  # type: ignore[import-not-found]

        cfg = {k: v for k, v in json.loads(payload)["launch"].items() if v}
        res = ru.build_planning_urdf_launch_params(robot, cfg, planning_scope=scope) or {}
        return str(res.get("planning_urdf_path") or ""), str(ru.get_robot_package_path(robot) or "")
    except ImportError:
        pass
    setups = _ros_setup_scripts()
    if not setups:
        raise RuntimeError(
            "robot_common_launch is not importable and no ROS setup.bash was found; "
            "pass --urdf/--ocs2-info or source ROS (FA_ROS_SETUP / FA_ROS_WS)."
        )
    python = shutil.which("python3", path="/usr/bin:/bin") or "python3"
    src = " && ".join(f"source {s}" for s in setups)
    cmd = f"{src} && {python} -c {json.dumps(_GEN_SNIPPET)} {json.dumps(payload)}"
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=180)
    for line in proc.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            data = json.loads(line[len("@@RESULT@@"):])
            return str(data.get("urdf") or ""), str(data.get("pkg") or "")
    raise RuntimeError(
        f"planning URDF generation failed (rc={proc.returncode}): {proc.stderr.strip()[-800:]}"
    )


def _find_description_pkg(robot: str) -> str:
    for raw in (os.environ.get("AMENT_PREFIX_PATH") or "").split(":"):
        cand = os.path.join(raw.strip(), "share", f"{robot}_description")
        if raw.strip() and os.path.isdir(cand):
            return cand
    return ""


def resolve_robot_assets(
    *,
    stage: Any,
    robot_key: str,
    robot_root: str = "",
    urdf: str | Path | None = None,
    ocs2_info: str | Path | None = None,
    preflight_cfg: dict[str, Any] | None = None,
) -> RobotAssets:
    cfg = dict(preflight_cfg or {})
    launch = read_control_launch_spec(stage, robot_root)
    robot = launch.robot or str(cfg.get("planning_robot") or "") or robot_key
    notes: list[str] = []
    urdf_raw = urdf or cfg.get("planning_urdf")
    info_raw = ocs2_info or cfg.get("ocs2_info")
    pkg = ""
    if urdf_raw:
        urdf_path = Path(os.path.expandvars(str(urdf_raw))).expanduser()
        notes.append(f"planning URDF from config: {urdf_path}")
    else:
        scope = "arms" if launch.mode in ("split_body", "arms") else "full"
        gen, pkg = _generate_planning_urdf(robot, launch, scope)
        if not gen:
            raise RuntimeError(f"robot_common_launch returned no planning URDF for {robot!r}")
        urdf_path = Path(gen)
        notes.append(
            f"planning URDF via robot_common_launch (robot={robot}, left={launch.left_type or '-'}, "
            f"right={launch.right_type or '-'}): {urdf_path}"
        )
    if not urdf_path.is_file():
        raise FileNotFoundError(f"planning URDF not found: {urdf_path}")

    info_path: Path | None = None
    if info_raw:
        info_path = Path(os.path.expandvars(str(info_raw))).expanduser()
    else:
        pkg = pkg or _find_description_pkg(robot)
        if pkg:
            names = [launch.info_file] if launch.info_file else []
            names += [n for n in _DEFAULT_INFO_CANDIDATES if n not in names]
            for name in names:
                cand = Path(pkg) / "config" / "ocs2" / f"{name}.info"
                if cand.is_file():
                    info_path = cand
                    if name != launch.info_file:
                        notes.append(f"ROS2ControlLaunch infoFile unset/missing; using {name}.info")
                    break
    if info_path is not None and not info_path.is_file():
        raise FileNotFoundError(f"OCS2 info file not found: {info_path}")
    if info_path is None:
        notes.append("OCS2 info file not found: bodyRelative / joint67 / input-cost use defaults")
    return RobotAssets(robot_name=robot, urdf_path=urdf_path, info_path=info_path, launch=launch, notes=notes)


__all__ = ["ControlLaunchSpec", "RobotAssets", "read_control_launch_spec", "resolve_robot_assets"]
