# Third-party notices

The BSD-3-Clause license at the repository root applies only to original Mocke
material. The following components retain their upstream terms.

## GEAR-SONIC

The SONIC-compatible observation, action, environment, export, and checkpoint
porting code under `src/mocke/sonic/`, the relevant shared contracts under
`src/mocke/mdp/`, and `scripts/port_sonic_checkpoint.py` implement or adapt
GEAR-SONIC interfaces. They are subject to Apache-2.0 in addition to Mocke's
license. See `LICENSES/Apache-2.0.txt`.

Files under `pretrained/sonic/` are GEAR-SONIC model weights or derivative
models. They are subject to the NVIDIA Open Model License. Redistribution must
include that agreement and this attribution:

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License.

See `LICENSES/GEAR-SONIC-LICENSE.txt` and the accompanying GEAR-SONIC notices
in `LICENSES/`. Source: [NVIDIA GR00T Whole-Body
Control](https://github.com/NVlabs/GR00T-WholeBodyControl).

## TextOp

The TextOp-compatible implementation under `src/mocke/textop/` and the model
artifacts under `pretrained/textop/` originate from or adapt the TextOp project.
They retain the TextOp Team's MIT terms in `LICENSES/TextOp-MIT.txt`.

Source: [TeleHuman/TextOp](https://github.com/TeleHuman/TextOp).

## SuperMimic

The SuperMimic-compatible profile and environment under `src/mocke/supermimic/`
and `scripts/port_supermimic_checkpoint.py` implement SuperMimic's actor
interfaces (observation layouts, network shape, training-environment deltas).
They are subject to Apache-2.0 in addition to Mocke's license. See
`LICENSES/Apache-2.0.txt`.

Source: [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)
(Copyright 2026 The SuperMimic Authors).

Files under `pretrained/supermimic/` are weights trained with the SuperMimic
reference implementation on the BONES-SEED motion dataset, ported to the
mjlab layout. Required attribution:

> Training data includes Motion Data by Bones Studio (https://bones.studio/).
> Use of the underlying dataset is subject to the BONES Motion Capture Dataset
> License Agreement.

The agreement's conditions on trained models (no recovery of the raw data, no
high-risk or malicious use) apply to these weights. See
`LICENSES/BONES-SEED-NOTICE.txt` and the agreement at
<https://bones.studio/info/seed-license>.

## Runtime dependencies

Mocke imports but does not vendor `mjlab`, RSL-RL, MuJoCo, PyTorch, NumPy, and
other installed dependencies. Their own distributions and licenses govern
their use.

Acknowledgement and citation do not replace compliance with any license above.
