"""G1 SuperMimic tracking env — minimal port of the SuperMimic training env to mjlab.

Mirrors upstream ``gencoord_env_cfg`` (arXiv:2610.28480, App. A): pelvis anchor, 50 Hz PD
control, DR = friction + CoM + encoder bias (no pushes), no end-effector termination,
self-collision penalty dropped, joint-limit weight -2.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from mocke import g1_env
from mocke.mdp import G1_TRACKED_BODY_NAMES, FutureMotionCommandCfg
from mocke.supermimic import profile

_EVENTS = ("foot_friction", "base_com", "encoder_bias")


def supermimic_tracking_env_cfg(
    motion_file: str, play: bool = False, il_ordered: bool = True
) -> ManagerBasedRlEnvCfg:
    """G1 SuperMimic tracking env config."""
    cfg = make_tracking_env_cfg()

    robot = profile.robot_cfg()
    cfg.scene.entities = {"robot": robot}
    cfg.actions["joint_pos"] = profile.action_cfg(robot)

    base_cmd = cfg.commands.pop("motion")
    cfg.commands["motion"] = FutureMotionCommandCfg(
        entity_name="robot",
        motion_file=motion_file,
        anchor_body_name="pelvis",
        body_names=G1_TRACKED_BODY_NAMES,
        resampling_time_range=base_cmd.resampling_time_range,
        pose_range=base_cmd.pose_range,
        velocity_range=base_cmd.velocity_range,
        joint_position_range=(-0.1, 0.1),
        sampling_mode="start",
        debug_vis=True,
        il_ordered=il_ordered,
    )

    cfg.observations = {
        "policy": ObservationGroupCfg(
            terms=profile.policy_obs_terms(noisy=True),
            concatenate_terms=True,
            enable_corruption=True,
        ),
        **profile.extra_obs_groups("motion"),
    }

    g1_env.wire_g1(cfg)
    # SuperMimic's deltas over the BeyondMimic recipe (wired terms first, then trimmed).
    cfg.events = {name: term for name, term in cfg.events.items() if name in _EVENTS}
    cfg.terminations.pop("ee_body_pos", None)
    cfg.rewards.pop("self_collisions", None)
    cfg.rewards["joint_limit"].weight = -2.0
    if play:
        g1_env.play_overrides(cfg)
    return cfg
