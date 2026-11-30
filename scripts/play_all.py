"""Play every frozen mocke tracker on one reference clip, overlaid in one viewer.

Each tracker runs in its own single-world env (its exact mocke play env), and all of them step
in lockstep from the same start at the same origin. The viewer renders the first env with its
robot hidden. The green ghost is the shared reference, and each tracker is a translucent ghost
in its own color, tagged by a colored marker above its head. Viser writes each name next to its
marker. Native shows a color legend instead, since MuJoCo draws no text on scene-added geoms.
Failure terminations are off, so a fallen tracker stays down until the clip ends. Then every
env resets together, which is also what the viewer's reset does.

Usage:
    python scripts/play_all.py
    python scripts/play_all.py --trackers sonic,supermimic --viewer native
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from rsl_rl.models import (
    ModularNormMLPWithAdapterModel,
    SonicBaseModel,
    SuperMimicBaseModel,
)

from mocke import PRETRAINED_DIR, default_motion_file
from mocke.sonic.env_cfg import sonic_tracking_env_cfg
from mocke.supermimic.env_cfg import supermimic_tracking_env_cfg
from mocke.textop.env_cfg import textop_tracking_env_cfg

_IO = dict(obs_groups={"actor": ["policy"]}, obs_set="actor", output_dim=29)


def _textop(obs, ckpt: str) -> torch.nn.Module:
    """Adapter model with every layer skipped == the frozen textop base (as in play_textop.py)."""
    return ModularNormMLPWithAdapterModel(
        obs=obs, **_IO, hidden_dims=[2048, 1024, 512], activation="elu", obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        base_checkpoint=ckpt, adapter_obs_group="policy", rank=[None] * 4,
    )


@dataclass(frozen=True)
class Tracker:
    env_cfg: Callable  # mocke tracking-env factory
    policy: Callable  # (obs, checkpoint) -> frozen model
    checkpoint: Path
    rgba: tuple[float, float, float, float]
    color: str  # legend word for rgba


TRACKERS: dict[str, Tracker] = {  # one row per tracker; the world count follows this table
    "textop": Tracker(
        textop_tracking_env_cfg, _textop,
        PRETRAINED_DIR / "textop/model_75000_ported.pt", (1.0, 0.55, 0.1, 0.5), "orange"),
    "sonic": Tracker(
        sonic_tracking_env_cfg, lambda obs, ckpt: SonicBaseModel(obs=obs, **_IO, base_checkpoint=ckpt),
        PRETRAINED_DIR / "sonic/last_ported.pt", (0.2, 0.45, 1.0, 0.5), "blue"),
    "supermimic": Tracker(
        supermimic_tracking_env_cfg, lambda obs, ckpt: SuperMimicBaseModel(obs=obs, **_IO, base_checkpoint=ckpt),
        PRETRAINED_DIR / "supermimic/actor_ported.pt", (0.85, 0.2, 0.85, 0.5), "magenta"),
}
REFERENCE = ("reference", "green")  # mjlab's reference ghost
_HEAD, _TAG_LIFT, _TAG_STEP = 0.3, 0.55, 0.14  # m above torso_link: head top, first tag, tag spacing


def ghost_model(model: mujoco.MjModel, rgba) -> mujoco.MjModel:
    """Visual geoms in ``rgba``, collision geoms hidden (mjlab's reference-ghost recipe)."""
    ghost = copy.deepcopy(model)
    collision = (ghost.geom_contype != 0) | (ghost.geom_conaffinity != 0)
    ghost.geom_rgba[collision, 3] = 0.0
    ghost.geom_rgba[~collision] = rgba
    return ghost


class TrackerGhosts:
    """``manager_visualizers`` entry: every tracker as a translucent colored ghost, tagged by name."""

    def __init__(self, names: list[str], envs: list[RslRlVecEnvWrapper]) -> None:
        host = envs[0].unwrapped
        robot = host.scene["robot"]
        self._free = robot.indexing.free_joint_q_adr.cpu().numpy()
        self._joints = robot.indexing.joint_q_adr.cpu().numpy()
        self._torso = robot.body_names.index("torso_link")
        self._nq = host.sim.mj_model.nq
        self._ghosts = [
            (name, env.unwrapped.scene["robot"], ghost_model(host.sim.mj_model, TRACKERS[name].rgba))
            for name, env in zip(names, envs, strict=True)
        ]
        self._cmd = host.command_manager.get_term("motion")
        self._ref_torso = self._cmd.cfg.body_names.index("torso_link")
        self._ref_rgba = tuple(self._cmd.cfg.viz.ghost_color)
        self._labels: dict = {}  # viser text handles, created once and moved every frame

    def debug_vis(self, visualizer) -> None:
        self._tag(visualizer, 0, REFERENCE[0], self._ref_rgba, self._cmd.body_pos_w[0, self._ref_torso])
        for slot, (name, robot, model) in enumerate(self._ghosts, start=1):
            qpos = np.zeros(self._nq)
            qpos[self._free[0:3]] = robot.data.root_link_pos_w[0].cpu().numpy()
            qpos[self._free[3:7]] = robot.data.root_link_quat_w[0].cpu().numpy()
            qpos[self._joints] = robot.data.joint_pos[0].cpu().numpy()
            visualizer.add_ghost_mesh(qpos, model=model, alpha=TRACKERS[name].rgba[3], label=f"tracker_{name}")
            self._tag(visualizer, slot, name, TRACKERS[name].rgba, robot.data.body_link_pos_w[0, self._torso])

    def _tag(self, visualizer, slot: int, name: str, rgba, torso: torch.Tensor) -> None:
        """Leader line from the head to a colored marker; tags stack by slot so overlapping ghosts stay readable."""
        head = torso.cpu().numpy() + np.array([0.0, 0.0, _HEAD])
        tag = head + np.array([0.0, 0.0, _TAG_LIFT - _HEAD + _TAG_STEP * slot])
        solid = (*rgba[:3], 1.0)
        visualizer.add_cylinder(head, tag, 0.004, solid)
        visualizer.add_sphere(tag, 0.03, solid)
        server = getattr(visualizer, "server", None)  # viser: write the name at the marker
        if server is not None:
            if name not in self._labels:
                self._labels[name] = server.scene.add_label(f"/play_all/{name}", f"   {name}", anchor="center-left")
            self._labels[name].position = tag


class LegendViewer(NativeMujocoViewer):
    """Native viewer + a color legend (top right): MuJoCo draws no text on scene-added geoms."""

    legend: tuple = ()

    def _set_status_overlay(self, viewer) -> None:
        status: list = []
        super()._set_status_overlay(SimpleNamespace(set_texts=status.append))  # capture mjlab's status block
        viewer.set_texts([*status, self.legend])


class Lockstep:
    """The viewer's env: steps every tracker on its own obs, resets all at the clip end."""

    def __init__(self, envs: list[RslRlVecEnvWrapper], policies: list[torch.nn.Module]) -> None:
        self.envs, self.policies, self.host = envs, policies, envs[0]
        self._last = int(self.host.unwrapped.command_manager.get_term("motion").motion.time_step_total) - 1
        self._t = 0
        self._obs = [env.get_observations() for env in envs]  # carried from step(): no recompute

    def __getattr__(self, name: str):
        return getattr(self.host, name)  # device, cfg, unwrapped, num_envs, ...

    def get_observations(self):
        return self._obs[0]

    @torch.no_grad()
    def step(self, actions):  # the viewer's actions are ignored: each tracker acts on its own obs
        out = [env.step(pi(obs)) for env, pi, obs in zip(self.envs, self.policies, self._obs, strict=True)]
        self._obs = [o[0] for o in out]
        self._t += 1
        if self._t >= self._last:  # motion-length termination, for every tracker at once
            self.reset()
        return out[0]

    def reset(self):
        self._t = 0
        self._obs = [env.reset()[0] for env in self.envs]
        return self._obs[0], {}

    def close(self) -> None:
        for env in self.envs:
            env.close()


def hide_robot(env: RslRlVecEnvWrapper) -> None:
    """Zero the host robot's alpha on the sim model (viewers sync rgba from it) and the CPU copy."""
    sim, ids = env.unwrapped.sim, env.unwrapped.scene["robot"].indexing.geom_ids
    sim.model.geom_rgba[:, ids, 3] = 0.0
    sim.mj_model.geom_rgba[ids.cpu().numpy(), 3] = 0.0


def build(names: list[str], motion: str, il_ordered: bool, device: str) -> Lockstep:
    """One play env + frozen policy per tracker; ghosts drawn by the first (host) env."""
    envs, policies = [], []
    for name in names:
        tracker = TRACKERS[name]
        cfg = tracker.env_cfg(motion_file=motion, play=True, il_ordered=il_ordered)
        cfg.scene.num_envs = 1  # one world each, so every origin is (0, 0, 0)
        cfg.terminations = {k: t for k, t in cfg.terminations.items() if t.time_out}  # no failure resets
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=None)
        policies.append(tracker.policy(env.get_observations(), str(tracker.checkpoint)).to(device).eval())
        envs.append(env)
        print(f"[play_all] {name:<11} {tracker.color}")
    envs[0].unwrapped.manager_visualizers["trackers"] = TrackerGhosts(names, envs)
    hide_robot(envs[0])
    return Lockstep(envs, policies)


def main():
    parser = argparse.ArgumentParser(description="Play every frozen mocke tracker, overlaid.")
    parser.add_argument("--trackers", type=str, default=",".join(TRACKERS),
                        help=f"comma list from {list(TRACKERS)}; the first one hosts the viewer.")
    parser.add_argument("--motion", type=str, default=None,
                        help="motion.npz clip to track (default: mjlab demo clip).")
    parser.add_argument("--il_ordered", action="store_true",
                        help="--motion clip is IL-ordered (retargeted-dataset format).")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--viewer", choices=["auto", "native", "viser"], default="auto")
    args = parser.parse_args()

    names = args.trackers.split(",")
    unknown = set(names) - set(TRACKERS)
    assert not unknown, f"unknown trackers {sorted(unknown)}; choose from {list(TRACKERS)}"
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    motion = args.motion or default_motion_file()
    assert motion, "no motion clip found — pass --motion"
    il_ordered = args.il_ordered if args.motion else False

    print(f"[play_all] motion={motion}\n[play_all] {REFERENCE[0]:<11} {REFERENCE[1]}")
    env = build(names, motion, il_ordered, device)

    if args.viewer == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        resolved = "native" if has_display else "viser"
    else:
        resolved = args.viewer

    if resolved == "native":
        rows = [REFERENCE, *((n, TRACKERS[n].color) for n in names)]
        LegendViewer.legend = (
            mujoco.mjtFontScale.mjFONTSCALE_150.value, mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,
            "\n".join(n for n, _ in rows), "\n".join(c for _, c in rows),
        )
        LegendViewer(env, lambda obs: None).run()
    else:
        ViserPlayViewer(env, lambda obs: None).run()
    env.close()


if __name__ == "__main__":
    main()
