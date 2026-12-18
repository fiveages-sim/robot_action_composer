"""Cinematography session bridge for ``motion-generation``.

Connects ``robot_action_composer`` block execution hooks (``pre_block_hook`` /
``post_block_hook``) to ``FaSim-Isaac``'s ``fasim.replicator.sdg`` extension
over Unix domain socket, supporting:

  - **two-stage** (default): Pass 1 records zero-overhead simulation-time rigid
    body transforms + block cues inside Isaac Sim; Pass 2 runs offline headless
    ``cinema_render.sh`` (``RaytracedLighting`` or ``PathTracing``) after
    simulation completes to emit a constant-FPS, simulation-time-accurate MP4.
  - **record-only**: runs Pass 1 only and prints the offline re-render command.
  - **live**: single-pass bypass capture inside Isaac Sim (RaytracedLighting).
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
from typing import Any, Callable, Mapping

from robot_action_composer.sim_backend.isaac_launcher import find_fasim_isaac_root


def _plain_data(obj: Any) -> Any:
    """Recursively convert tuples/numpy scalars into plain JSON/YAML-safe types."""
    if isinstance(obj, Mapping):
        return {str(k): _plain_data(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain_data(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    return obj


def _parse_resolution(res: str | None) -> tuple[int, int] | None:
    if not res:
        return None
    text = str(res).strip().lower().replace("×", "x")
    if "x" not in text:
        raise ValueError(f"Invalid --cinema-res {res!r}; expected WxH (e.g. 1280x720 or 1920x1080)")
    w_s, h_s = text.split("x", 1)
    w, h = int(w_s.strip()), int(h_s.strip())
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid --cinema-res {res!r}: dimensions must be positive")
    return (w, h)


def discover_sdg_socket(explicit: str | Path | None = None) -> Path:
    """Resolve the active ``fasim.replicator.sdg`` Unix socket path."""
    if explicit:
        return Path(explicit).expanduser().resolve()

    env_rt = os.environ.get("FASIM_SDG_RUNTIME", "").strip()
    if env_rt:
        return Path(env_rt).expanduser().resolve() / "capture.sock"

    try:
        fasim_root = find_fasim_isaac_root()
        local_json = fasim_root / "config" / "sdg.local.json"
        if local_json.is_file():
            cfg = json.loads(local_json.read_text(encoding="utf-8"))
            rt = str(cfg.get("runtime_dir") or "").strip()
            if rt:
                return Path(rt).expanduser().resolve() / "capture.sock"
            dr = str(cfg.get("data_root") or "").strip()
            if dr:
                return Path(dr).expanduser().resolve() / ".runtime" / "capture.sock"
    except Exception:  # noqa: BLE001
        pass

    env_data = os.environ.get("FASIM_SDG_DATA", "").strip()
    if env_data:
        return Path(env_data).expanduser().resolve() / ".runtime" / "capture.sock"

    return (Path.home() / "fasim_data" / ".runtime" / "capture.sock").resolve()


def find_cinema_render_script() -> Path:
    """Locate ``FaSim-Isaac/exts/fasim.replicator.sdg/scripts/cinema_render.sh``."""
    fasim_root = find_fasim_isaac_root()
    script = fasim_root / "exts" / "fasim.replicator.sdg" / "scripts" / "cinema_render.sh"
    if not script.is_file():
        raise FileNotFoundError(f"cinema_render.sh not found at {script}")
    return script


def resolve_camera_script_source(
    *,
    explicit_path: str | Path | None,
    task_entry: Mapping[str, Any] | None,
    scene: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Resolve cinematography script by precedence:
    1. Explicit ``--camera-script PATH``
    2. Scene preset ``cinematography`` mapping
    3. Task root ``cinematography`` mapping
    4. Companion ``<task_stem>.camera.yaml`` / ``.camera.yml`` next to task YAML
    """
    import yaml

    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Camera script YAML not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, Mapping):
            raise ValueError(f"Camera script YAML must be a mapping: {p}")
        return p, _plain_data(data)

    if isinstance(task_entry, Mapping):
        if scene:
            presets = task_entry.get("scene_presets")
            if isinstance(presets, Mapping):
                preset = presets.get(scene)
                if isinstance(preset, Mapping) and isinstance(preset.get("cinematography"), Mapping):
                    return None, _plain_data(preset["cinematography"])
        if isinstance(task_entry.get("cinematography"), Mapping):
            return None, _plain_data(task_entry["cinematography"])

        cfg_path_raw = task_entry.get("_config_path")
        if cfg_path_raw:
            cfg_path = Path(str(cfg_path_raw))
            for suffix in (".camera.yaml", ".camera.yml"):
                cand = cfg_path.with_name(cfg_path.stem + suffix)
                if cand.is_file():
                    data = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
                    if isinstance(data, Mapping):
                        return cand.resolve(), _plain_data(data)

    return None, None


class CinemaSocketClient:
    """Minimal newline-delimited JSON client for ``fasim.replicator.sdg`` socket."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = Path(socket_path)

    def request(self, payload: Mapping[str, Any], *, timeout: float = 30.0) -> dict[str, Any]:
        if not self.socket_path.exists():
            return {
                "ok": False,
                "error": (
                    f"SDG/Cinema socket not found: {self.socket_path} "
                    "(ensure fasim.replicator.sdg extension is enabled in Isaac Sim)"
                ),
            }
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(str(self.socket_path))
            wire = (json.dumps(_plain_data(payload), ensure_ascii=False) + "\n").encode("utf-8")
            sock.sendall(wire)
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
            if not buf.strip():
                return {"ok": False, "error": "Empty response from SDG/Cinema socket"}
            line = buf.split(b"\n", 1)[0].decode("utf-8", "replace")
            return json.loads(line)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            try:
                sock.close()
            except OSError:
                pass


@dataclass
class CinemaOptions:
    enabled: bool = False
    mode: str = "two-stage"  # two-stage | record-only | live
    output_mp4: Path | None = None
    take_dir: Path | None = None
    camera_script_path: Path | None = None
    quality: str | None = None
    rendermode: str | None = None
    subframes: int | None = None
    fps: int | None = None
    sample_fps: int | None = None
    resolution: tuple[int, int] | None = None
    no_pip: bool = False
    no_subtitles: bool = False
    no_post: bool = False
    variants: tuple[str, ...] = ()
    preview_keyframes: bool = False
    socket_path: Path | None = None

    @classmethod
    def from_cli(
        cls,
        *,
        record_video: str | None,
        cinema_mode: str = "two-stage",
        camera_script: str | None = None,
        cinema_quality: str | None = None,
        cinema_rendermode: str | None = None,
        cinema_subframes: int | None = None,
        cinema_fps: int | None = None,
        cinema_res: str | None = None,
        cinema_take_dir: str | None = None,
        cinema_no_pip: bool = False,
        cinema_no_subtitles: bool = False,
        cinema_no_post: bool = False,
        cinema_variants: list[str] | tuple[str, ...] | None = None,
        cinema_preview_keyframes: bool = False,
        cinema_socket: str | None = None,
    ) -> "CinemaOptions":
        enabled = bool(record_video is not None or cinema_take_dir is not None)
        out_mp4: Path | None = None
        if record_video and record_video != "__AUTO__":
            out_mp4 = Path(record_video).expanduser().resolve()
        take_dir = Path(cinema_take_dir).expanduser().resolve() if cinema_take_dir else None
        script_path = Path(camera_script).expanduser().resolve() if camera_script else None
        sock_path = Path(cinema_socket).expanduser().resolve() if cinema_socket else None
        return cls(
            enabled=enabled,
            mode=str(cinema_mode or "two-stage").strip().lower(),
            output_mp4=out_mp4,
            take_dir=take_dir,
            camera_script_path=script_path,
            quality=str(cinema_quality).strip().lower() if cinema_quality else None,
            rendermode=str(cinema_rendermode).strip() if cinema_rendermode else None,
            subframes=int(cinema_subframes) if cinema_subframes is not None else None,
            fps=int(cinema_fps) if cinema_fps is not None else None,
            sample_fps=int(cinema_fps) if cinema_fps is not None else None,
            resolution=_parse_resolution(cinema_res),
            no_pip=bool(cinema_no_pip),
            no_subtitles=bool(cinema_no_subtitles),
            no_post=bool(cinema_no_post),
            variants=tuple(str(v).strip() for v in (cinema_variants or ()) if str(v).strip()),
            preview_keyframes=bool(cinema_preview_keyframes),
            socket_path=sock_path,
        )


def _extract_objects_map(runtime: Any) -> tuple[dict[str, str], str, str]:
    objects_map: dict[str, str] = {}
    raw_objs = getattr(runtime, "objects", None)
    if isinstance(raw_objs, Mapping):
        for key, entry in raw_objs.items():
            if isinstance(entry, Mapping):
                prim = str(entry.get("object_prim_path") or "").strip()
                if prim:
                    objects_map[str(key)] = prim
    active_key = str(getattr(runtime, "active_object", None) or "").strip()
    active_prim = objects_map.get(active_key, "")
    single_arm = getattr(runtime, "single_arm", None)
    base_link = str(
        getattr(runtime, "base_link_entity_path", None)
        or getattr(single_arm, "base_link_entity_path", None)
        or ""
    ).strip()
    return objects_map, active_prim, base_link


class CinematographySession:
    """Manages Pass 1 recording / live capture and Pass 2 offline rendering."""

    def __init__(
        self,
        *,
        options: CinemaOptions,
        project_root: Path,
        robot_key: str,
        task_key: str,
        scene_name: str,
        task_entry: Mapping[str, Any] | None,
        scene_usd: Path | None,
        sdg_socket_path: Path | None = None,
    ) -> None:
        self.options = options
        self.project_root = Path(project_root).resolve()
        self.robot_key = str(robot_key or "")
        self.task_key = str(task_key or "")
        self.scene_name = str(scene_name or "")
        self.scene_usd = Path(scene_usd).resolve() if scene_usd else None

        self.script_path, self.script_dict = resolve_camera_script_source(
            explicit_path=options.camera_script_path,
            task_entry=task_entry,
            scene=scene_name,
        )

        sock = discover_sdg_socket(options.socket_path or sdg_socket_path)
        self.client = CinemaSocketClient(sock)

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"{stamp}_{self.task_key or 'task'}_{self.scene_name or 'default'}"
        default_dir = self.project_root / ".diag" / "cinema" / tag

        if options.take_dir is not None:
            self.take_dir = options.take_dir
        elif options.output_mp4 is not None and options.output_mp4.suffix.lower() == ".mp4":
            self.take_dir = options.output_mp4.with_suffix(".take")
        elif options.output_mp4 is not None:
            # User passed a directory path to --record-video
            self.take_dir = options.output_mp4 / f"{tag}.take"
        else:
            self.take_dir = default_dir / "take"

        if options.output_mp4 is not None and options.output_mp4.suffix.lower() == ".mp4":
            self.output_mp4 = options.output_mp4
        elif options.output_mp4 is not None:
            self.output_mp4 = options.output_mp4 / f"{tag}.mp4"
        else:
            self.output_mp4 = default_dir / "demo.mp4"

        self._prepared = False
        self._started = False
        self._stopped = False
        self._runtime: Any = None
        self._cue_warned = False
        self.pass1_result: dict[str, Any] | None = None

    def prepare(self, *, runtime: Any = None) -> None:
        """Bind task runtime metadata; actual Isaac recording begins on the first block (after reset_env)."""
        self._runtime = runtime
        self._prepared = True

    def start(self, *, runtime: Any = None) -> None:
        if self._started:
            return
        if runtime is not None:
            self._runtime = runtime
        objects_map, active_prim, base_link = (
            _extract_objects_map(self._runtime) if self._runtime is not None else ({}, "", "")
        )
        script_cfg = self.script_dict or {}
        if isinstance(script_cfg, Mapping) and isinstance(script_cfg.get("cinematography"), Mapping):
            script_inner = script_cfg["cinematography"]
        else:
            script_inner = script_cfg

        if self.options.mode == "live":
            req: dict[str, Any] = {
                "cmd": "cinema_live_start",
                "output_mp4": str(self.output_mp4),
                "camera_script": script_cfg or None,
                "objects": objects_map,
                "active_object_prim": active_prim,
                "base_link_prim": base_link,
            }
            if self.options.fps is not None:
                req["fps"] = self.options.fps
            if self.options.resolution is not None:
                req["width"], req["height"] = self.options.resolution
            resp = self.client.request(req, timeout=30.0)
            if not resp.get("ok"):
                raise RuntimeError(f"[Cinema] Failed to start live capture: {resp.get('error')}")
            self._started = True
            print(
                f"[Cinema] Live capture started -> {self.output_mp4} "
                f"(socket={self.client.socket_path})",
                flush=True,
            )
            return

        # Pass 1 (two-stage or record-only)
        sample_fps = int(
            self.options.sample_fps
            or script_inner.get("sample_fps")
            or script_inner.get("fps")
            or 30
        )
        req = {
            "cmd": "cinema_record_start",
            "take_dir": str(self.take_dir),
            "sample_fps": sample_fps,
            "scene_usd": str(self.scene_usd) if self.scene_usd else "",
            "robot_key": self.robot_key,
            "task_key": self.task_key,
            "scene_preset": self.scene_name,
            "objects": objects_map,
            "active_object_prim": active_prim,
            "base_link_prim": base_link,
            "camera_script": script_cfg if script_cfg else None,
        }
        resp = self.client.request(req, timeout=30.0)
        if not resp.get("ok"):
            raise RuntimeError(f"[Cinema] Failed to start Pass 1 recording: {resp.get('error')}")
        self._started = True
        src_desc = str(self.script_path) if self.script_path else ("inline YAML" if self.script_dict else "default overview")
        print(
            f"[Cinema] Pass 1 recording started -> {self.take_dir} "
            f"({resp.get('prim_count', '?')} rigid bodies @ {sample_fps}Hz sim-time, script={src_desc})",
            flush=True,
        )

    def _emit_cue(self, ctx: Any, spec: Any, *, phase: str) -> None:
        if not self._started or self._stopped:
            return
        cmd = "cinema_live_cue" if self.options.mode == "live" else "cinema_record_cue"
        seg = getattr(ctx, "segment", None)
        seg_idx = int(getattr(seg, "index", 0) or 0) if seg is not None else 0
        ros_sim_t = None
        try:
            st = getattr(ctx, "sim_time", None)
            if st is not None:
                ros_sim_t = float(st.now_seconds())
        except Exception:  # noqa: BLE001
            pass

        cur_block = getattr(ctx, "current_block", None)
        block_id = str(getattr(spec, "id", None) or getattr(cur_block, "block_key", "") or "")
        skill = str(getattr(spec, "skill", None) or "")
        payload = {
            "cmd": cmd,
            "phase": phase,
            "block_id": block_id,
            "skill": skill,
            "segment": seg_idx,
            "task_key": str(getattr(cur_block, "task_key", "") or self.task_key),
            "scene": str(getattr(cur_block, "scene", "") or self.scene_name),
            "ros_sim_time": ros_sim_t,
        }
        resp = self.client.request(payload, timeout=3.0)
        if not resp.get("ok") and not self._cue_warned:
            self._cue_warned = True
            print(f"[Cinema] WARN cue send failed ({block_id}/{phase}): {resp.get('error')}", flush=True)

    def pre_block_hook(self, ctx: Any, spec: Any) -> None:
        if not self._started and not self._stopped:
            try:
                self.start(runtime=self._runtime or getattr(ctx, "runtime", None))
            except Exception:
                self._stopped = True
                raise
        self._emit_cue(ctx, spec, phase="pre")

    def post_block_hook(self, ctx: Any, spec: Any) -> None:
        self._emit_cue(ctx, spec, phase="post")

    def stop(self) -> dict[str, Any] | None:
        if not self._started or self._stopped:
            return self.pass1_result
        self._stopped = True
        cmd = "cinema_live_stop" if self.options.mode == "live" else "cinema_record_stop"
        resp = self.client.request({"cmd": cmd}, timeout=60.0)
        self.pass1_result = resp
        if not resp.get("ok"):
            print(f"[Cinema] WARN stop failed: {resp.get('error')}", flush=True)
            return resp
        if self.options.mode == "live":
            print(
                f"[Cinema] Live MP4 saved: {resp.get('output_mp4')} "
                f"(frames={resp.get('frames')}, dropped={resp.get('dropped')})",
                flush=True,
            )
        else:
            print(
                f"[Cinema] Pass 1 saved: {resp.get('take_dir')} "
                f"({resp.get('frames')} frames, {resp.get('cue_count')} cues, "
                f"sim={resp.get('duration_sim_s')}s, RTF={resp.get('effective_rtf')}, "
                f"{resp.get('size_mb')} MB)",
                flush=True,
            )
        return resp

    def build_render_command(self) -> list[str]:
        renderer_sh = find_cinema_render_script()
        cmd = [str(renderer_sh), str(self.take_dir)]
        if self.script_path is not None:
            cmd.extend(["--camera-script", str(self.script_path)])
        if self.options.preview_keyframes:
            cmd.extend(["--preview-keyframes", str(self.take_dir / "keyframes")])
        else:
            cmd.extend(["--output", str(self.output_mp4)])
        if self.options.quality:
            cmd.extend(["--quality", self.options.quality])
        if self.options.rendermode:
            cmd.extend(["--rendermode", self.options.rendermode])
        if self.options.subframes is not None:
            cmd.extend(["--subframes", str(self.options.subframes)])
        if self.options.fps is not None:
            cmd.extend(["--fps", str(self.options.fps)])
        if self.options.resolution is not None:
            cmd.extend(["--width", str(self.options.resolution[0]), "--height", str(self.options.resolution[1])])
        if self.options.no_pip:
            cmd.append("--no-pip")
        if self.options.no_subtitles:
            cmd.append("--no-subtitles")
        if self.options.no_post:
            cmd.append("--no-post")
        for vspec in self.options.variants:
            cmd.extend(["--variant", vspec])
        return cmd

    def render_offline(self) -> int:
        """Invoke Pass 2 offline renderer (call AFTER simulation / managed Isaac exits)."""
        if self.options.mode == "live":
            return 0
        if not self.pass1_result or not self.pass1_result.get("ok"):
            print("[Cinema] Skipping Pass 2 render because Pass 1 recording did not succeed.", flush=True)
            return 1

        cmd = self.build_render_command()
        pretty = " ".join(shlex.quote(c) for c in cmd)
        if self.options.mode == "record-only":
            print(f"[Cinema] Pass 1 complete (--cinema-mode record-only). Render offline with:\n  {pretty}", flush=True)
            return 0

        print(f"[Cinema] Starting Pass 2 offline render:\n  {pretty}", flush=True)
        proc = subprocess.run(cmd)
        if proc.returncode == 0:
            target = (self.take_dir / "keyframes" / "contact_sheet.png") if self.options.preview_keyframes else self.output_mp4
            print(f"[Cinema] Pass 2 complete -> {target}", flush=True)
            print(f"[Cinema] Re-cut / re-render anytime without re-running physics:\n  {pretty}", flush=True)
        else:
            print(f"[Cinema] ERROR: Pass 2 render exited with code {proc.returncode}", flush=True)
        return int(proc.returncode)


def compose_hooks(
    first: Callable[[Any, Any], None] | None,
    second: Callable[[Any, Any], None] | None,
) -> Callable[[Any, Any], None] | None:
    if first is None:
        return second
    if second is None:
        return first

    def _both(ctx: Any, spec: Any) -> None:
        first(ctx, spec)
        second(ctx, spec)

    return _both
