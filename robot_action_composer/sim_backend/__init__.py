"""Pluggable simulation backends (Isaac ROS 2 services vs Motrix local RPC)."""

from __future__ import annotations

from robot_action_composer.sim_backend.base import (
    SimBackend,
    get_sim_backend,
    set_sim_backend,
    use_sim_backend,
)
from robot_action_composer.sim_backend.isaac import IsaacSimBackend, probe_isaac_sim
from robot_action_composer.sim_backend.isaac_launcher import (
    ManagedIsaacProcess,
    find_fasim_isaac_full_runner,
    find_fasim_isaac_root,
    find_fasim_isaac_runner,
)
from robot_action_composer.sim_backend.motrix_launcher import (
    ManagedMotrixProcess,
    find_fasim_motrix_bin,
)
from robot_action_composer.sim_backend.motrix_socket import (
    MotrixSocketBackend,
    default_motrix_scene_socket,
    probe_motrix_socket,
)
from robot_action_composer.sim_backend.renderer import OvrtxViewerProcess

__all__ = [
    "OvrtxViewerProcess",
    "SimBackend",
    "get_sim_backend",
    "set_sim_backend",
    "use_sim_backend",
    "IsaacSimBackend",
    "probe_isaac_sim",
    "ManagedIsaacProcess",
    "find_fasim_isaac_root",
    "find_fasim_isaac_runner",
    "find_fasim_isaac_full_runner",
    "MotrixSocketBackend",
    "default_motrix_scene_socket",
    "probe_motrix_socket",
    "ManagedMotrixProcess",
    "find_fasim_motrix_bin",
]
