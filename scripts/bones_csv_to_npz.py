"""BONES-SEED G1 CSVs -> mjlab motion.npz (play `--motion` format), batched FK. Local only: never uploads.

CSV: https://nvlabs.github.io/ProtoMotions/getting_started/seed_g1_csv_preparation.html

Usage:
    python scripts/bones_csv_to_npz.py data/boneseed_subset                   # npz next to each CSV
    python scripts/bones_csv_to_npz.py bones-seed/g1/csv --out data/bones_g1  # whole dataset, resumable
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
from pathlib import Path

import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.scripts.csv_to_npz import MotionLoader
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from scipy.spatial.transform import Rotation

FPS_IN = 120
ROOT_COLS = ["Frame", *(f"root_translate{a}" for a in "XYZ"), *(f"root_rotate{a}" for a in "XYZ")]
STATE = ("motion_base_poss", "motion_base_rots", "motion_base_lin_vels", "motion_base_ang_vels",
         "motion_dof_poss", "motion_dof_vels")
KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


class BonesMotion(MotionLoader):
    """mjlab's resampler fed a BONES-SEED CSV: cm -> m, extrinsic-XYZ deg -> wxyz quat, deg -> rad."""

    def _load_motion(self) -> None:
        raw = np.loadtxt(self.motion_file, delimiter=",", skiprows=1, ndmin=2)[:, 1:]  # drop Frame
        rot = Rotation.from_euler("xyz", raw[:, 3:6], degrees=True).as_quat(scalar_first=True)
        self.motion_base_poss_input, self.motion_base_rots_input, self.motion_dof_poss_input = (
            torch.as_tensor(a, dtype=torch.float32, device=self.device)
            for a in (raw[:, 0:3] / 100.0, rot, np.deg2rad(raw[:, 6:])))
        self.input_frames = raw.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt


def dof_names(path: Path) -> list[str] | None:
    """Joint names of a BONES-SEED G1 CSV (MuJoCo order), or None for any other CSV."""
    with path.open() as f:
        header = next(csv.reader(f), [])
    return [h.removesuffix("_dof") for h in header[7:]] if header[:7] == ROOT_COLS else None


class Kinematics:
    """`batch` G1 worlds stepped together: write each clip's reference state, forward, read its bodies."""

    def __init__(self, batch: int, fps: int, device: str) -> None:
        scene_cfg = unitree_g1_flat_tracking_env_cfg().scene
        scene_cfg.num_envs = batch
        sim_cfg = SimulationCfg()
        sim_cfg.mujoco.timestep = 1.0 / fps
        self.scene = Scene(scene_cfg, device=device)
        self.sim = Simulation(num_envs=batch, cfg=sim_cfg, model=self.scene.compile(), device=device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.robot, self.batch, self.device = self.scene["robot"], batch, device
        self.shift = torch.zeros_like(self.scene.env_origins)
        self.shift[:, :2] = self.scene.env_origins[:, :2]  # csv_to_npz offsets xy only

    def __call__(self, clips: list[BonesMotion], dofs: list[str]) -> list[dict[str, np.ndarray]]:
        T = max(c.output_frames for c in clips)
        held = clips + [clips[0]] * (self.batch - len(clips))  # idle worlds replay clip 0
        rows = [torch.arange(T, device=self.device).clamp(max=c.output_frames - 1) for c in held]
        pos, rot, lin, ang, dof, dof_vel = (torch.stack([getattr(c, s)[r] for c, r in zip(held, rows, strict=True)])
                                            for s in STATE)  # (B, T, ...): short clips hold their last frame
        idx = self.robot.find_joints(dofs, preserve_order=True)[0]
        d, log = self.robot.data, {k: [] for k in KEYS}
        self.scene.reset()
        for t in range(T):
            root = d.default_root_state.clone()
            root[:, 0:3], root[:, 3:7], root[:, 7:10], root[:, 10:] = pos[:, t] + self.shift, rot[:, t], lin[:, t], ang[:, t]
            self.robot.write_root_state_to_sim(root)
            q, qd = d.default_joint_pos.clone(), d.default_joint_vel.clone()
            q[:, idx], qd[:, idx] = dof[:, t], dof_vel[:, t]
            self.robot.write_joint_state_to_sim(q, qd)
            self.sim.forward()
            self.scene.update(self.sim.mj_model.opt.timestep)
            for k, v in zip(KEYS, (d.joint_pos, d.joint_vel, d.body_link_pos_w - self.shift[:, None],
                                   d.body_link_quat_w, d.body_link_lin_vel_w, d.body_link_ang_vel_w), strict=True):
                log[k].append(v.clone())
        out = {k: torch.stack(v, dim=1).cpu().numpy() for k, v in log.items()}
        return [{k: v[i, :c.output_frames] for k, v in out.items()} for i, c in enumerate(clips)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="directory searched recursively for BONES-SEED G1 CSVs")
    ap.add_argument("--out", type=Path, default=None, help="output root, mirrors `root` (default: beside each CSV)")
    ap.add_argument("--batch", type=int, default=256, help="clips forwarded in parallel")
    ap.add_argument("--fps", type=int, default=50, help="output frame rate")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true", help="re-convert clips whose npz already exists")
    a = ap.parse_args()

    out_root, jobs, skipped = a.out or a.root, [], {"not G1": 0, "exists": 0}
    for src in sorted(a.root.rglob("*.csv"), key=lambda p: p.stat().st_size):  # similar lengths batch together
        dst = out_root / src.relative_to(a.root).with_suffix(".npz")
        dofs = dof_names(src)
        if dofs is None or (dst.exists() and not a.force):
            skipped["not G1" if dofs is None else "exists"] += 1
            continue
        jobs.append((src, dst, dofs))
    print(f"[bones] {len(jobs)} to convert, skipped {skipped}")
    if not jobs:
        return

    schema = jobs[0][2]
    assert all(j[2] == schema for j in jobs), "BONES-SEED G1 CSVs disagree on joint columns"
    fk = Kinematics(min(a.batch, len(jobs)), a.fps, a.device)
    for b in range(0, len(jobs), fk.batch):
        chunk = jobs[b:b + fk.batch]
        with contextlib.redirect_stdout(io.StringIO()):  # MotionLoader prints per clip
            clips = [BonesMotion(str(src), FPS_IN, a.fps, a.device) for src, _, _ in chunk]
        for (_, dst, _), arrays in zip(chunk, fk(clips, schema), strict=True):
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, fps=[a.fps], **arrays)
        print(f"[bones] {b + len(chunk)}/{len(jobs)}  (batch of {len(chunk)}, {max(c.output_frames for c in clips)} frames)")


if __name__ == "__main__":
    main()
