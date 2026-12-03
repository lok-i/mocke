# mocke

minimal `mjlab` implementations of pretrained whole-body tracking recipes for
G1.

`mocke` provides the MDP contracts needed to train and run these controllers:

- flat-ground tracking from standard `motion.npz` clips
- future reference windows and command conditioning
- checkpoint-compatible observation and action layouts
- Isaac Lab ↔ MuJoCo joint and body mappings
- play-only environments for checking frozen controllers

## install

requires Python 3.10+ and GitHub SSH access for the pinned `rsl_rl` fork.

```bash
bash scripts/setup/install.sh
```

## play

run any frozen controller on `mjlab`'s demo clip (fetched once; if unreachable, pass `--motion <clip.npz>`):

```bash
python scripts/play_textop.py --num_envs 1
python scripts/play_sonic.py --num_envs 1
python scripts/play_supermimic.py --num_envs 1
```

overlay every tracker on one reference (green), one translucent color per tracker, same origin,
name -> color legend next to the status block (viser: Info panel, native: top right);
nominal physics (no startup DR), so every tracker drives the same robot;
failure terminations off, so a fallen tracker stays down until the clip ends:

```bash
python scripts/play_all.py
python scripts/play_all.py --trackers sonic,supermimic --viewer viser
```

use `--il_ordered` only when a custom clip follows Isaac Lab joint order:

```bash
python scripts/play_sonic.py --motion path/to/motion.npz --il_ordered
```

convert [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) G1 CSVs (MuJoCo joint order,
so no `--il_ordered`) to `motion.npz`; local only, resumable, batched FK:

```bash
python scripts/bones_csv_to_npz.py data/boneseed_subset                   # npz beside each CSV
python scripts/bones_csv_to_npz.py bones-seed/g1/csv --out data/bones_g1  # whole dataset, mirrored tree
python scripts/play_supermimic.py --motion data/boneseed_subset/flip_360/flip_360_001__A304.npz
```

## library surface

- `mocke.mdp` — joint maps, motion loading, and future-motion commands
- `mocke.textop.profile` — TextOp observation, robot, and action contract
- `mocke.sonic.profile` — SONIC observation, robot, and action contract
- `mocke.supermimic.profile` — SuperMimic observation, robot, and action contract (reuses SONIC's stream layouts)
- `mocke.{textop,sonic,supermimic}.env_cfg` — flat-ground tracking environment factories

observation order, action order, and future-window shape must match the
checkpoint.

## checkpoints

port the public SONIC release checkpoint to the native `mjlab` layout:

```bash
python scripts/port_sonic_checkpoint.py
python scripts/port_sonic_checkpoint.py --smpl
```

port a SuperMimic proprio actor (history 10) onto the same `tokenizer` / `policy` streams:

```bash
python scripts/port_supermimic_checkpoint.py --actor <run>/actor.pt --world-model <run>/world_model.pt
```

ported TextOp, SONIC and SuperMimic checkpoints live in `pretrained/` and retain their
upstream licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## export

export either frozen controller to ONNX and run the two-world parity check:

```bash
pip install -e ".[export]"
python scripts/export_onnx.py sonic
python scripts/export_onnx.py textop
python scripts/export_onnx.py sonic --adapter --rank 16
python scripts/export_onnx.py sonic --viewer native
```

world 0 compares PyTorch and ONNX on the same observations. World 1 runs ONNX
closed-loop. Artifacts are kept only when both checks pass. Use `--output-dir`
to choose their directory. With `--viewer native`, results print at
`--check-steps` and playback continues.

## tasks

importing `mocke` registers three play-only tasks when the demo clip is already cached (a play script
fetches it on first use; importing never touches the network):

- `Mocke-Tracking-Textop-G1`
- `Mocke-Tracking-Sonic-G1`
- `Mocke-Tracking-SuperMimic-G1`

```bash
python -c "import mocke; from mjlab.tasks.registry import list_tasks; print('\n'.join(list_tasks()))"
```

## supported recipes

- `textop` — TextOpTracker with Isaac Lab-ordered observations and actions
- `sonic` — SONIC with MuJoCo-ordered observations and actions
- `supermimic` — SuperMimic proprio actor with MuJoCo-ordered observations and actions, stock G1 actuators

datasets and task-specific robot logic are outside this package.

## acknowledgements

`mocke` builds on
[SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl),
[TextOp](https://github.com/TeleHuman/TextOp),
[SuperMimic](https://supermimic.github.io),
[mjlab](https://github.com/mujocolab/mjlab), and
[RSL-RL](https://github.com/leggedrobotics/rsl_rl). Please cite the relevant
research when using a corresponding recipe or checkpoint.

## third-party code and models

`mocke`'s original code and documentation are BSD-3-Clause licensed. Adapted
implementations and bundled model artifacts retain their upstream terms:

| component | upstream | terms |
|---|---|---|
| SONIC-compatible implementation | [GR00T Whole-Body Control](https://github.com/NVlabs/GR00T-WholeBodyControl) | Apache-2.0 |
| SONIC checkpoints and derivatives | [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) | NVIDIA Open Model License |
| TextOp-compatible implementation and checkpoints | [TextOp](https://github.com/TeleHuman/TextOp) | MIT |
| SuperMimic-compatible implementation | [SuperMimic](https://github.com/HybridRobotics/supermimic) | Apache-2.0 |
| SuperMimic checkpoint | trained with the SuperMimic reference implementation on BONES-SEED | [BONES-SEED agreement](https://bones.studio/info/seed-license) conditions on trained models |

SuperMimic weights: training data includes Motion Data by
[Bones Studio](https://bones.studio/). Use of the underlying dataset is subject
to the BONES Motion Capture Dataset License Agreement.

The complete scope, attribution, and redistributed license texts are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSES/`](LICENSES/).

## license

`mocke`'s original material is available under the
[BSD 3-Clause License](LICENSE). Third-party components are excluded from that
grant and remain under the terms above.

## citation

`mocke` was developed as part of [ViBe](https://arxiv.org/abs/2609.09918). If
you use this repository in your research, please consider citing:

```bibtex
@misc{krishna2026vibe,
  title={ViBe: Visual Behavior Adaptation for Perceptive Humanoid Whole-Body Control},
  author={Lokesh Krishna and Sarvesh Venkatesan and An Zhang and Quan Nguyen},
  year={2026},
  eprint={2609.09918},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.09918},
}
```
