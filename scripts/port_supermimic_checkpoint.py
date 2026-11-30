"""Port a SuperMimic proprio actor to a mjlab-native SuperMimicBaseModel state dict.

Keeps the motion encoder + shared decoder (the untrained velocity encoder is dropped) and bakes
two fixed permutations into the first layers + normalizers, so the runtime reads mocke's streams
verbatim, with no runtime converters:

  tokenizer (640)  mocke g1 window  [jp x10 | jv x10].reshape(10, 58) ++ ori(10, 6)
                   -> SuperMimic    [jp_f | jv_f] x10 ++ ori x10
  policy    (930)  mocke history    term-major [ang_vel | joint_pos | joint_vel | actions | gravity]
                   -> SuperMimic    frame-major [gravity | ang_vel | joint_pos | joint_vel | actions] x10

world_model.pt pins the action contract (scale, default offset) to mocke.supermimic.profile.
A parity check (reference vs ported forward on the same semantic inputs) gates the save.

Usage:
    python scripts/port_supermimic_checkpoint.py --actor <run>/actor.pt --world-model <run>/world_model.pt
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]

F, J = 10, 29  # reference frames, joints
WIDTHS = {"gravity_dir": 3, "base_ang_vel": 3, "joint_pos": J, "joint_vel": J, "actions": J}
SUPERMIMIC_FRAME = ("gravity_dir", "base_ang_vel", "joint_pos", "joint_vel", "actions")  # upstream sensor order
RENAME = {  # upstream prefix -> SuperMimicBaseModel prefix; None = dropped
    "obs_normalizer.": "proprio_normalizer.",
    "goal_normalizers.motion.": "goal_normalizer.",
    "encoders.motion.": "encoder.",
    "decoder.": "decoder.",
    "goal_normalizers.velocity.": None,  # velocity encoder: never trained (slot_mix 0)
    "encoders.velocity.": None,
}


# --- layouts: one function per side, shared by the permutation and the parity check ---


def mocke_layout(jp, jv, ori, hist, policy_order):
    """mocke streams: sonic_g1_tokenizer op-chain + mjlab term-major history (oldest first)."""
    b = jp.shape[0]
    chop = torch.cat([jp.reshape(b, -1), jv.reshape(b, -1)], -1).reshape(b, F, 2 * J)
    tokenizer = torch.cat([chop, ori], -1).reshape(b, -1)
    policy = torch.cat([hist[t].reshape(b, -1) for t in policy_order], -1)
    return tokenizer, policy


def supermimic_layout(jp, jv, ori, hist):
    """Upstream actor inputs: motion_goal_window ++ rel_ori, frame-major (B, H, 93) history."""
    b = jp.shape[0]
    goal = torch.cat([torch.cat([jp, jv], -1).reshape(b, -1), ori.reshape(b, -1)], -1)
    history = torch.cat([hist[t] for t in SUPERMIMIC_FRAME], -1)
    return goal, history


def permutations(history: int, policy_order) -> tuple[torch.Tensor, torch.Tensor]:
    """``(tok, pol)`` with ``supermimic == mocke[:, perm]``, from symbolic ids through both layouts."""
    shapes = {"jp": (F, J), "jv": (F, J), "ori": (F, 6), **{t: (history, w) for t, w in WIDTHS.items()}}
    ids, start = {}, 0
    for name, (rows, cols) in shapes.items():  # every scalar quantity gets a unique id
        ids[name] = torch.arange(start, start + rows * cols).view(1, rows, cols)
        start += rows * cols
    hist = {t: ids[t] for t in WIDTHS}
    tok_m, pol_m = mocke_layout(ids["jp"], ids["jv"], ids["ori"], hist, policy_order)
    tok_s, pol_s = supermimic_layout(ids["jp"], ids["jv"], ids["ori"], hist)
    perms = []
    for theirs, ours in ((tok_s.reshape(-1), tok_m.reshape(-1)), (pol_s.reshape(-1), pol_m.reshape(-1))):
        perm = torch.argsort(ours)[torch.searchsorted(ours.sort().values, theirs)]
        assert torch.equal(ours[perm], theirs), "layouts are not a permutation of each other"
        perms.append(perm)
    return perms[0], perms[1]


def scatter_cols(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Column ``k`` of ``x`` moves to column ``perm[k]`` (input-side re-indexing)."""
    out = torch.empty_like(x)
    out[:, perm] = x
    return out


# --- contract ---


def g1_contract():
    """(joint_order, action_scale, default_joint_pos) of the SuperMimic profile's robot."""
    import mujoco

    from mocke.supermimic import profile

    robot = profile.robot_cfg()
    model = robot.spec_fn().compile()
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]

    def resolve(patterns: dict, default: float | None = None) -> torch.Tensor:
        vals = [next((v for p, v in patterns.items() if re.fullmatch(p, n)), default) for n in names]
        assert None not in vals, f"unresolved joints: {[n for n, v in zip(names, vals, strict=True) if v is None]}"
        return torch.tensor(vals, dtype=torch.float32)

    return names, resolve(profile.action_cfg(robot).scale), resolve(robot.init_state.joint_pos, 0.0)


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actor", required=True, help="upstream actor.pt (proprio, history 10)")
    parser.add_argument("--world-model", required=True, help="upstream world_model.pt (pins the action contract)")
    parser.add_argument("--out", default=str(_REPO_ROOT / "pretrained/supermimic/actor_ported.pt"))
    parser.add_argument("--std", type=float, default=0.1, help="fixed PPO action std (paper Table A.5 action noise)")
    parser.add_argument("--upstream", default="HybridRobotics/supermimic@5fb9229", help="trainer provenance")
    args = parser.parse_args()

    from rsl_rl.models import SuperMimicBaseModel
    from rsl_rl.models.supermimic_model import block_mlp
    from rsl_rl.modules import EmpiricalNormalization
    from tensordict import TensorDict

    from mocke.supermimic import profile

    src = torch.load(args.actor, map_location="cpu", weights_only=True)
    wm = torch.load(args.world_model, map_location="cpu", weights_only=True)["dynamics"]

    # --- refuse anything but the deployable proprio H=10 actor ---
    frame_dim = src["obs_normalizer._mean"].shape[-1]
    assert frame_dim == sum(WIDTHS.values()), (
        f"obs is {frame_dim}-d per frame, not proprio {sum(WIDTHS.values())} (rep_state actor?)")
    enc_linears = sorted(int(k.split(".")[2]) for k in src if k.startswith("encoders.motion.") and k.endswith(".weight")
                         and src[k].dim() == 2)
    latent = src[f"encoders.motion.{enc_linears[-1]}.weight"].shape[0]
    hidden = [src[f"encoders.motion.{i}.weight"].shape[0] for i in enc_linears[:-1]]
    history = (src["decoder.0.weight"].shape[1] - latent) // frame_dim
    assert history == profile.HISTORY, f"history {history} != profile.HISTORY {profile.HISTORY}"
    assert src["goal_normalizers.motion._mean"].shape[-1] == 2 * F * J + 6 * F, "goal is not the 640-d window"

    # --- action contract: the base's PD targets must mean the same thing in this env ---
    joint_order, scale, default = g1_contract()
    assert torch.allclose(wm["action_scale"][0], scale, atol=1e-6), "action scale != profile.action_cfg"
    assert torch.allclose(wm["action_offset"][0], default, atol=1e-6), "action offset != robot default pose"

    # --- rename + bake permutations ---
    policy_order = list(profile.policy_obs_terms())
    tok_perm, pol_perm = permutations(history, policy_order)
    dec_perm = torch.cat([torch.arange(latent), latent + pol_perm])
    state = {}
    for key, val in src.items():
        prefix = next(p for p in RENAME if key.startswith(p))  # StopIteration = unknown key, loud by design
        if RENAME[prefix] is None:
            continue
        new = RENAME[prefix] + key[len(prefix):]
        if new.startswith("goal_normalizer._"):
            val = scatter_cols(val, tok_perm)
        elif new.startswith("proprio_normalizer._"):
            val = scatter_cols(val.repeat(1, history), pol_perm)  # per-frame stats tiled over H
        elif new == "encoder.0.weight":
            val = scatter_cols(val, tok_perm)
        elif new == "decoder.0.weight":
            val = scatter_cols(val, dec_perm)
        state[new] = val.clone()

    meta = {
        "joint_order": joint_order,
        "action_std": [args.std] * J,
        "latent_dim": latent,
        "hidden_dims": hidden,
        "history_length": history,
        "num_future_frames": F,
        "future_dt": 0.1,
        "tokenizer_dim": tok_perm.numel(),
        "proprio_dim": pol_perm.numel(),
        "action_dim": J,
        "source": {
            "upstream": args.upstream,
            "actor_sha256": sha256(args.actor),
            "world_model_sha256": sha256(args.world_model),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"model_state_dict": state, "meta": meta}, tmp)

    # --- G0 parity: upstream forward on SuperMimic layout == ported forward on mocke layout ---
    ref = nn.ModuleDict({
        "obs_normalizer": EmpiricalNormalization(frame_dim),
        "goal_normalizers": nn.ModuleDict({"motion": EmpiricalNormalization(tok_perm.numel())}),
        "encoders": nn.ModuleDict({"motion": block_mlp(tok_perm.numel(), hidden, latent)}),
        "decoder": block_mlp(latent + history * frame_dim, hidden, J),
    })
    ref.load_state_dict({k: v for k, v in src.items() if RENAME[next(p for p in RENAME if k.startswith(p))] is not None})
    g = torch.Generator().manual_seed(0)
    b = 64
    jp, jv, ori = torch.randn(b, F, J, generator=g), torch.randn(b, F, J, generator=g), torch.randn(b, F, 6, generator=g)
    hist = {t: torch.randn(b, history, w, generator=g) for t, w in WIDTHS.items()}
    goal, hist_s = supermimic_layout(jp, jv, ori, hist)
    tokenizer, policy = mocke_layout(jp, jv, ori, hist, policy_order)
    obs = TensorDict({"tokenizer": tokenizer, "policy": policy}, batch_size=[b])
    ported = SuperMimicBaseModel(
        obs, {"actor": ["policy"]}, "actor", J, latent_dim=latent, hidden_dims=hidden, base_checkpoint=str(tmp)
    ).eval()
    with torch.no_grad():
        z = torch.tanh(ref["encoders"]["motion"](ref["goal_normalizers"]["motion"](goal)))
        expected = ref["decoder"](torch.cat([z, ref["obs_normalizer"](hist_s).flatten(1)], -1))
        err = (ported(obs) - expected).abs().max().item()
    if err > 1e-5:
        tmp.unlink()
        raise AssertionError(f"port parity failed: max err {err:.2e}")
    tmp.replace(out)
    print(f"[port] proprio {frame_dim}x{history}, latent {latent}, hidden {hidden}")
    print(f"[port] parity (upstream vs ported, {b} samples) max err: {err:.2e}")
    print(f"[port] saved: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
