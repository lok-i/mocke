"""SuperMimic WBC profile — everything the frozen base needs from an env.

Deployable proprio actor (arXiv:2610.28480, Table A.1): 10-step proprio history plus a
10-frame reference window. Both streams reuse SONIC's layout (term keys, order, history,
noise); scripts/port_supermimic_checkpoint.py bakes SuperMimic's own layouts into the
ported checkpoint. The robot keeps mjlab's stock actuator grouping, which SuperMimic trained on.
"""

from __future__ import annotations

from mjlab.envs import mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mocke.sonic.mdp.observations import sonic_g1_tokenizer

HISTORY = 10
"""Proprio history length the decoder was trained with."""


def policy_obs_terms(noisy: bool = False) -> dict[str, ObservationTermCfg]:
    """Decoder proprio stream: SONIC's keys and order; joints read through the biased encoder."""
    _h = {"history_length": HISTORY, "flatten_history_dim": True}

    def _n(term: ObservationTermCfg, half_width: float) -> ObservationTermCfg:
        if noisy:
            term.noise = Unoise(n_min=-half_width, n_max=half_width)
        return term

    return {
        "base_ang_vel": _n(ObservationTermCfg(func=mdp.base_ang_vel, **_h), 0.2),
        "joint_pos": _n(ObservationTermCfg(func=mdp.joint_pos_rel, params={"biased": True}, **_h), 0.01),
        "joint_vel": _n(ObservationTermCfg(func=mdp.joint_vel_rel, **_h), 0.5),
        "actions": ObservationTermCfg(func=mdp.last_action, **_h),
        "gravity_dir": _n(ObservationTermCfg(func=mdp.projected_gravity, **_h), 0.05),
    }


def extra_obs_groups(command_name: str = "motion", mode: str = "g1") -> dict[str, ObservationGroupCfg]:
    """Goal-encoder input: SONIC's g1 reference window (10 frames @ 0.1 s). No SMPL encoder."""
    if mode != "g1":
        raise ValueError(f"SuperMimic has only a g1 motion encoder, got mode={mode!r}")
    return {
        "tokenizer": ObservationGroupCfg(
            terms={
                "g1_tokenizer": ObservationTermCfg(
                    func=sonic_g1_tokenizer, params={"command_name": command_name}
                ),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }


def robot_cfg(base=None):
    """G1 with mjlab's stock actuator grouping (hip_pitch on 7520_14), as SuperMimic trained.

    Args:
        base: EntityCfg to use as-is (e.g. a flat-hand G1); default mjlab G1.
    """
    if base is None:
        from mjlab.asset_zoo.robots import get_g1_robot_cfg
        base = get_g1_robot_cfg()
    return base


def action_cfg(robot) -> JointPositionActionCfg:
    """MuJoCo-order PD-target action, 0.25 * effort / stiffness scale per joint."""
    scale = {
        name: 0.25 * a.effort_limit / a.stiffness
        for a in robot.articulation.actuators
        for name in a.target_names_expr
    }
    return JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=scale,
        use_default_offset=True,
    )
