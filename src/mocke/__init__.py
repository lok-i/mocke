"""Frozen-WBC tracking library + sandbox tasks (no object, no dataset).

Registers Mocke-Tracking-{Textop,Sonic,SuperMimic}-G1 against mjlab's demo clip when it is
already cached (MJ-native npz -> il_ordered=False); importing never downloads. Consumers compose
their own envs from mocke.{textop,sonic,supermimic}.profile and mocke.mdp; ported base checkpoints ship in
<repo>/pretrained (see PRETRAINED_DIR).
"""

from pathlib import Path

PRETRAINED_DIR = Path(__file__).resolve().parents[2] / "pretrained"
# NOTE: PRETRAINED_DIR must precede the mjlab imports — mjlab's task discovery
# imports consumer packages that do `from mocke import PRETRAINED_DIR`, so the
# name must exist before this module re-enters via mjlab.

from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.tracking.config.g1.rl_cfg import (  # noqa: E402
    unitree_g1_tracking_ppo_runner_cfg,
)


def default_motion_file(download: bool = True, timeout_s: float = 15.0) -> str:
    """mjlab's demo clip: the sha-verified cache, else (``download``) a bounded fetch; "" if unavailable.

    mjlab's own downloader has no timeout, and a stalled connect hangs forever, so the fetch is
    done here with one (stdlib only). The bytes are hash-checked before they land, and land by
    atomic rename, so a concurrent reader never sees a partial file. Play scripts pass
    ``--motion`` when the clip is unreachable.
    """
    try:
        from mjlab.scripts.gcs import ASSETS, verify_file_hash
    except ImportError:
        return ""
    asset = ASSETS["demo_motion.npz"]
    path = Path(asset["path"])
    if verify_file_hash(path, asset["sha256"]):
        return str(path)
    if not download:
        return ""
    import hashlib
    import os
    import tempfile
    import urllib.request

    try:
        with urllib.request.urlopen(asset["url"], timeout=timeout_s) as response:
            data = response.read()
    except Exception as e:  # offline, moved upstream (404), or stalled: fall through to ""
        print(f"[mocke] demo clip unavailable ({type(e).__name__}): pass --motion <clip.npz>")
        return ""
    if hashlib.sha256(data).hexdigest() != asset["sha256"]:
        print("[mocke] demo clip failed its hash check: pass --motion <clip.npz>")
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return str(path)


def _register() -> None:
    """Play-only sandboxes, registered only when the demo clip is ALREADY cached: an import never
    touches the network (task discovery imports mocke for every consumer)."""
    motion = default_motion_file(download=False)
    if not motion:
        return
    from mocke.sonic.env_cfg import sonic_tracking_env_cfg
    from mocke.supermimic.env_cfg import supermimic_tracking_env_cfg
    from mocke.textop.env_cfg import textop_tracking_env_cfg

    for task_id, factory in (
        ("Mocke-Tracking-Textop-G1", textop_tracking_env_cfg),
        ("Mocke-Tracking-Sonic-G1", sonic_tracking_env_cfg),
        ("Mocke-Tracking-SuperMimic-G1", supermimic_tracking_env_cfg),
    ):
        register_mjlab_task(
            task_id=task_id,
            env_cfg=factory(motion_file=motion, il_ordered=False),
            play_env_cfg=factory(motion_file=motion, play=True, il_ordered=False),
            rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),  # placeholder (play-only sandboxes)
        )


_register()
