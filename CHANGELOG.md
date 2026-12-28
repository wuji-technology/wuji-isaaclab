# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [calendar versioning](https://calver.org/) (`YYYY.M.D`).

## [Unreleased]

## [2026.12.25]

### Breaking

- WUJI Hand 2 checkpoints and exported policy packages from `v2026.10.19` are incompatible with this release's
  `2026.12.21` hand model, 200 Hz physics, and `MIT_V2` deployment contract; use the `v2026.12.25` asset bundle (or
  retrain with this release) and upgrade hand firmware to `3.3.1` (`3.3.0+` recommended; `3.1.0+` minimum).
- Tensor friction randomization (`randomize_rigid_body_material`) on the robot is rejected; randomize hand contacts
  with the `hand_contact_materials` event instead.
- The `wandb` and `neptune` loggers no longer default to a built-in project name; pass `--log_project_name` (or set
  `WANDB_PROJECT` for `wandb`).

### Added

- WUJI Hand 2 pen-spin task (`Wuji-Hand2-PenSpin-v0` / `Wuji-Hand2-PenSpin-Play-v0`) with tagged pen and static
  wrist-jig assets and clip recipes under `src/wuji_isaaclab/tasks/pen_spin/data/recipe/`.
- Retrained WUJI Hand 2 Reorient and PenSpin policy packages and pen-spin reference clips in the `v2026.12.25`
  release asset bundle.
- Kit-free ONNX exporter (`wuji_isaaclab.rl.standalone_export`) producing `policy.onnx` and `config.json` from
  `model_N.pt` and `params/` for both tasks without launching Isaac Sim.
- Per-joint `kp_nm_per_rad`, `kd_nm_s_per_rad`, and `torque_limit_nm` in exported `config.json` sidecars for
  `wuji_sdk` `MIT_V2` deployment.
- `WUJI_DIST_BACKEND` environment variable (`nccl` default, or `gloo`) to select the `torch.distributed` backend for
  multi-GPU training.
- Visual tag faces on the reorient cube, goal marker, and pen heads, single-environment Play video recorder
  (`scripts/tools/record_demo.py`), and Chinese documentation (`README_zh.md`).

### Changed

- Upgrade `wuji-hand2-2-description` to `2026.12.21`: WUJI Hand 2 tasks use the published glove USD
  (`usd/right_with_glove/wujihand2_2_glove.usd`), upstream joint armature and velocity limits, and updated per-joint
  torque limits.
- `Wuji-Hand2-Reorient-v0` runs 200 Hz physics (50 Hz control) and trains for 4000 iterations by default.
- Replace robot tensor friction randomization with per-collider compliant contact material and rest-offset
  randomization (`hand_contact_materials`); `-Play-v0` tasks bind nominal contact parameters without jitter.
- Package USD, texture, recipe, and calibration JSON assets ship as wheel package data resolved relative to the
  installed package.
- `-Play-v0` tasks add scene lights and a viewer framed on the hand, so `play --video` shows the hand.

### Removed

- `third_party/wuji-description` git submodule; `pixi install` installs `wuji-hand2-2-description==2026.12.21` from
  PyPI (`git clone` no longer needs `--recursive`).
- `make_reorient_env_cfg`, `WujiHand2ReorientPlayEnvCfg`, `WujiHand2ReorientPPORunnerCfg`, and unprefixed `RslRl*`
  runner config classes; use `WujiHand2ReorientEnvCfg` / `WujiHand2ReorientEnvCfg_PLAY`,
  `WujiHand2ReorientRslRlRunnerCfg`, and `WujiRslRl*` instead.
- `wuji_isaaclab.WUJI_HAND2_USD_PATH`, `wuji_isaaclab.assets.robots.wuji_hand2_cfg`, and
  `wuji_isaaclab.tasks.reorient.config.wuji_hand2.hand2_constants`; import shared hand definitions from
  `wuji_isaaclab.assets.robots.wuji_hand2` (or Kit-free joint tables from
  `wuji_isaaclab.assets.robots.wuji_hand2_joints`) and task constants from `wuji_isaaclab.tasks.reorient.constants`.

### Fixed

- Diverged environments resetting on `nan_guard` or `numerical_instability` no longer propagate non-finite values
  into rollout rewards, `Episode_Reward/*`, or `Episode_Metrics/*`.

## [2026.10.19]

Initial public release.

### Added

- Wuji Hand 2 in-hand cube reorientation task on Isaac Lab
  (`Wuji-Hand2-Reorient-v0` / `Wuji-Hand2-Reorient-Play-v0`).
- Wuji Hand 2 asset sourced from the `wuji-description` submodule.
- rsl_rl PPO training and play scripts, with ONNX policy export on play.
- Optional container build (`docker/`).

[Unreleased]: https://github.com/wuji-technology/wuji-isaaclab/compare/v2026.12.25...HEAD
[2026.12.25]: https://github.com/wuji-technology/wuji-isaaclab/releases/tag/v2026.12.25
[2026.10.19]: https://github.com/wuji-technology/wuji-isaaclab/releases/tag/v2026.10.19
