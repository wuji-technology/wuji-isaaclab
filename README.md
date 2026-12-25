# wuji-isaaclab

English | [简体中文](README_zh.md)

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver.svg)](https://isaac-sim.github.io/IsaacLab/v2.3.2/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![pre-commit](https://img.shields.io/github/actions/workflow/status/wuji-technology/wuji-isaaclab/pre-commit.yaml?logo=pre-commit&logoColor=white&label=pre-commit&color=brightgreen)](https://github.com/wuji-technology/wuji-isaaclab/actions/workflows/pre-commit.yaml)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

| Cube reorientation | Pen spinning |
|:---:|:---:|
| ![WUJI Hand 2 cube reorientation, simulation above the real hand](docs/images/demo-reorient.gif) | ![WUJI Hand 2 pen spinning, simulation above the real hand](docs/images/demo-pen-spin.gif) |

Top: Isaac Lab simulation · Bottom: WUJI Hand 2 hardware (both 1× real-time).

In-hand cube reorientation and pen spinning for the WUJI Hand 2, trained with
[rsl_rl](https://github.com/leggedrobotics/rsl_rl) PPO on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 2.3.2 and
Isaac Sim 5.1.

## Repository Structure

```text
wuji-isaaclab/
├── src/wuji_isaaclab/
│   ├── assets/                    // WUJI Hand 2, cube, pen and jig configs
│   ├── rl/                        // rsl-rl runner, config, ONNX export
│   ├── tasks/reorient/            // reorientation env and MDP terms
│   └── tasks/pen_spin/            // pen-spin env, MDP terms, motion recipes
├── scripts/
│   ├── rsl_rl/                    // train / play
│   └── tools/                     // diagnostic tools
├── docker/                        // optional container build
└── pixi.toml                      // environment + tasks
```

## Installation

This repository pins Isaac Lab 2.3.2 on Isaac Sim 5.1.0 (Python 3.11).

Requires Linux x86_64 with glibc >= 2.35, an NVIDIA GPU and [pixi](https://pixi.sh) (tested with 0.72.0). NVIDIA
recommends driver 580.65.06 for Isaac Sim 5.1; training and play in this repository were also run on driver 570.169.

```bash
git clone https://github.com/wuji-technology/wuji-isaaclab.git
cd wuji-isaaclab
pixi install
```

The environment is about 19 GB. `pixi.toml` sets `OMNI_KIT_ACCEPT_EULA=YES`, so running the tasks below accepts the
[Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html).

## Smoke Test

After `pixi install`, two training iterations confirm that Isaac Sim starts, the assets load and training runs:

```bash
pixi run train --task Wuji-Hand2-Reorient-v0 --headless --num_envs 1024 --max_iterations 2
```

The run prints the tables of `Learning iteration 0/2` and `Learning iteration 1/2`, ends with a
`Training time: <N> seconds` line and leaves `model_0.pt` and `model_1.pt` under
`logs/rsl_rl/wuji_hand2_reorient/<timestamp>/`. On an RTX 5090 it finishes in under a minute once Isaac Sim has
built its caches; the first launch takes several minutes longer. The pen-spinning block below has the same check
for `Wuji-Hand2-PenSpin-v0`, which needs its motion clips first.

## Training and Play

```bash
pixi run train --task Wuji-Hand2-Reorient-v0 --headless
pixi run play --task Wuji-Hand2-Reorient-Play-v0
```

Training defaults to 16384 environments and 4000 iterations, the settings of the released checkpoints; use
`--num_envs` to fit smaller GPUs and `--max_iterations` for a shorter run. On an RTX 5090 one iteration takes about
6 s. `play` loads the latest checkpoint
under `logs/rsl_rl/wuji_hand2_reorient/` (or the one given by `--checkpoint`), exports `policy.pt`,
`policy.onnx` and `config.json` to `exported/` next to it, and then steps the policy until interrupted; it also runs
on a machine without a display.

To play a released policy, unzip the [asset bundle](#release-assets) and pass its checkpoint:

```bash
pixi run play --task Wuji-Hand2-Reorient-Play-v0 --checkpoint <bundle>/reorient/checkpoints/hand2/model.pt
```

Pen spinning tracks reference motion clips. Copy them from the asset bundle into the repository (or pass
`env.commands.motion.clips_root=<bundle>/pen_spin/data/rawdata/clips` to `train` and `play` instead); the clip
recipes under `tasks/pen_spin/data/recipe/` select the clips of each motion group, `03_continuous_multi_axis` by
default.

```bash
mkdir -p src/wuji_isaaclab/tasks/pen_spin/data/rawdata
cp -r <bundle>/pen_spin/data/rawdata/clips src/wuji_isaaclab/tasks/pen_spin/data/rawdata/
pixi run train --task Wuji-Hand2-PenSpin-v0 --headless --num_envs 1024 --max_iterations 2   # smoke test
pixi run train --task Wuji-Hand2-PenSpin-v0 --headless
pixi run play --task Wuji-Hand2-PenSpin-Play-v0
pixi run play --task Wuji-Hand2-PenSpin-Play-v0 --checkpoint <bundle>/pen_spin/checkpoints/03_continuous_multi_axis/model.pt
```

Pen spinning logs under `logs/rsl_rl/wuji_hand2_pen_spin/`; one iteration takes about 8 s on an RTX 5090.

`scripts/tools/record_demo.py` records one Play environment to an mp4 with the stand, backdrop and lights of the
simulation panels above:

```bash
pixi run python scripts/tools/record_demo.py --task Wuji-Hand2-Reorient-Play-v0 \
  --checkpoint <bundle>/reorient/checkpoints/hand2/model.pt --output demo.mp4
```

## Release Assets

[v2026.12.25 release](https://github.com/wuji-technology/wuji-isaaclab/releases/tag/v2026.12.25) · [Download asset bundle](https://github.com/wuji-technology/wuji-isaaclab/releases/download/v2026.12.25/wuji-isaaclab-v2026.12.25-assets.zip)

Unzip it anywhere, for example next to the repository. It unpacks into `wuji-isaaclab-v2026.12.25-assets/`, written
`<bundle>` in this README; paths below are relative to it, and `sha256sum -c SHA256SUMS` inside it verifies the files.

| Bundle path | Contents |
|---|---|
| `reorient/checkpoints/hand2/` | `Wuji-Hand2-Reorient-v0` policy: `model.pt`, `policy.onnx`, `config.json` and `params/` (training configuration) |
| `pen_spin/checkpoints/03_continuous_multi_axis/` | `Wuji-Hand2-PenSpin-v0` policy, same files |
| `pen_spin/data/rawdata/clips/`, `pen_spin/data/recipe/` | Pen-spin motion clips and recipes |

Both policies were trained on a single RTX 5090 with 16384 environments for 4000 iterations (seed 42): 7 h 12 min
for reorientation and 8 h 48 min for pen spinning. `params/` next to each checkpoint records the full configuration.

Mounting jigs and the cube and pen CAD files are in the
[wuji-mjlab asset bundle](https://github.com/wuji-technology/wuji-mjlab/releases).

## Tasks

- `Wuji-Hand2-Reorient-v0`: reorient a cube in the palm of a fixed-base WUJI Hand 2 to randomly sampled target
  orientations.
- `Wuji-Hand2-PenSpin-v0`: spin a pen in the fingers of a fixed-base WUJI Hand 2 by tracking reference motion clips;
  the wrist jig behind the hand is a static collider.

Both tasks step physics at 200 Hz and control at 50 Hz.

Every task has a `-Play-v0` twin for `play`.

## Sim-to-Real Deployment

Exported policies use exactly the same observation, action and `config.json` definition as
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab), so they run on its real-hand deployment stack. With the rig
set up as described in its [sim-to-real guide](https://github.com/wuji-technology/wuji-mjlab/blob/main/docs/external/en/sim2real.mdx),
run each command in its own terminal from a wuji-mjlab checkout (`<wuji-mjlab>`), which defines the
`reorient-deploy` and `pen-spin-deploy` environments:

```bash
cd <wuji-mjlab>
pixi install -e reorient-deploy
# homes and holds; Ctrl+C before starting play-real
pixi run -e reorient-deploy home --hand right --ckpt <wuji-isaaclab>/logs/rsl_rl/wuji_hand2_reorient/<run>/exported/policy.onnx
# cube observer, keeps running
pixi run -e reorient-deploy vision
pixi run -e reorient-deploy play-real --hand right --ckpt <wuji-isaaclab>/logs/rsl_rl/wuji_hand2_reorient/<run>/exported/policy.onnx
```

`home` reads the gains it holds the hand with from the same policy. `--ckpt` also accepts a released policy, e.g.
`<bundle>/reorient/checkpoints/hand2/policy.onnx`.
`config.json` is read from the same directory as `policy.onnx`. It carries the training actuators' per-joint gains
and torque limit in physical units (`kp_nm_per_rad`, `kd_nm_s_per_rad`, `torque_limit_nm`); a deployment stack that
drives the hand in the `wuji_sdk` MIT_V2 control mode writes them to the hand unchanged. This mode needs firmware
3.1.0 or later; upgrading to 3.3.1 (3.3.0 or later) is recommended.

Pen-spin policies are exported for deployment with the standalone exporter, which reads `params/` next to the
checkpoint and does not start Isaac Sim; given a reorient checkpoint, it writes the same `config.json` and policy
identity as `play`. From this repository:

```bash
pixi run python -m wuji_isaaclab.rl.standalone_export logs/rsl_rl/wuji_hand2_pen_spin/<run>/model_<N>.pt --out <export dir>
```

`<run>` is a run directory under `logs/rsl_rl/wuji_hand2_pen_spin/`, `<N>` the iteration of a checkpoint in it (the
highest is the latest) and `<export dir>` any output directory. The released pen-spin `policy.onnx` and `config.json`
were written this way. The policy then runs on the same stack's
`pen-spin-deploy` environment with a clip of the group it was trained on:

```bash
cd <wuji-mjlab>
pixi install -e pen-spin-deploy
pixi run -e pen-spin-deploy pen-observer --preview         # pen pose observer, keeps running
pixi run -e pen-spin-deploy pen-policy \
  --policy <export dir>/policy.onnx \
  --motion <bundle>/pen_spin/data/rawdata/clips/03_continuous_multi_axis/clip_001.npz
```

Start `pen-policy` only after the observer has finished sampling the wrist tag and its preview shows the pen outline
tracking the pen; the [pen-spin deployment guide](https://github.com/wuji-technology/wuji-mjlab/blob/main/src/wuji_mjlab/tasks/pen_spin/docs/deploy.md) describes the check.
`--policy` also accepts the released `<bundle>/pen_spin/checkpoints/03_continuous_multi_axis/policy.onnx`.

For the hand's simulator configurations outside this training stack, see
[wuji-sim](https://github.com/wuji-technology/wuji-sim).

## Related

| Repository | Role |
|---|---|
| [wuji-description](https://github.com/wuji-technology/wuji-description) | Hand models (URDF, MJCF, USD); this repository installs the PyPI package [`wuji-hand2-2-description`](https://pypi.org/project/wuji-hand2-2-description/) |
| [wuji-sim](https://github.com/wuji-technology/wuji-sim) | Minimal, checked WUJI Hand 2 configurations and examples for MuJoCo, MuJoCo Warp and Isaac Lab 3.0 |
| [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) | mjlab training of the same tasks, and the real-hand deployment stack used by the policies exported here |
| [wuji-sdk](https://github.com/wuji-technology/wuji-sdk) | Device SDK the deployment stack drives the hand with |

## Citation

If you find this project useful, please consider citing:

```bibtex
@software{wuji2026isaaclab,
  title={WUJI-IsaacLab: RL Training for WUJI Hand Dexterous Manipulation in Isaac Lab},
  author={{Wuji Technology}},
  year={2026},
  url={https://github.com/wuji-technology/wuji-isaaclab}
}
```

## Support

Please report bugs and questions via [GitHub Issues](https://github.com/wuji-technology/wuji-isaaclab/issues); for other inquiries contact [support@wuji.tech](mailto:support@wuji.tech).

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Isaac Sim, which this project depends on, includes components under proprietary licensing terms; see the [Isaac Sim license](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html).
