# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Run zero-action static smoke checks and camera-tiled Play-mode videos."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

DATE_TAG = datetime.now().strftime("%Y%m%d-%H%M%S")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / f"hand2-smoke-{DATE_TAG}"
DEFAULT_ASSETS_DIR = DEFAULT_OUTPUT_DIR
OBJECT_DISTURBANCE_EVENTS = ("object_disturbance_force", "reset_object_disturbance_force")


def _parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("static", "videos", "diagnostic"), default="static")
    parser.add_argument("--static_case", choices=("play", "train"), default="play")
    parser.add_argument("--diagnostic_case", choices=("play", "train"), default="train")
    parser.add_argument("--video_kind", choices=("random", "zero", "all"), default="all")
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--static_steps", type=int, default=500)
    parser.add_argument("--random_seconds", type=float, default=20.0)
    parser.add_argument("--zero_seconds", type=float, default=10.0)
    parser.add_argument("--diagnostic_seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--assets_dir", type=Path, default=DEFAULT_ASSETS_DIR)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    if args.mode == "videos":
        args.enable_cameras = True
    return args


def _numpy(value: Any, dtype: np.dtype | None = np.float64) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array.copy()


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_inv(q: np.ndarray) -> np.ndarray:
    conjugate = q * np.asarray([1.0, -1.0, -1.0, -1.0])
    return conjugate / np.maximum(np.sum(q * q, axis=-1, keepdims=True), 1.0e-9)


def _finite_difference(pos: np.ndarray, quat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    linear = np.diff(pos, axis=0) / dt
    relative = _quat_mul(quat[1:], _quat_inv(quat[:-1]))
    vector_norm = np.linalg.norm(relative[..., 1:], axis=-1)
    angle = 2.0 * np.arctan2(vector_norm, np.abs(relative[..., 0]))
    angular = np.zeros((*angle.shape, 3), dtype=np.float64)
    nonzero = vector_norm > 1.0e-12
    angular[nonzero] = relative[..., 1:][nonzero] / vector_norm[nonzero, None] * angle[nonzero, None] / dt
    return linear, angular


def _configure_env(case: str, num_envs: int, seed: int, *, remove_object_disturbance: bool = True):
    from wuji_isaaclab.tasks.reorient.config.wuji_hand2.env_cfg import (
        WujiHand2ReorientEnvCfg,
        WujiHand2ReorientEnvCfg_PLAY,
    )

    if case == "play":
        cfg = WujiHand2ReorientEnvCfg_PLAY()
        cfg.observations.policy.enable_corruption = False
        cfg.observations.policy.cube_pos_in_tag.params["injection_prob"] = 0.0
        cfg.observations.policy.cube_ori_error.params["injection_prob"] = 0.0
        removed_events = []
        task = "Wuji-Hand2-Reorient-Play-v0"
    elif case == "train":
        cfg = WujiHand2ReorientEnvCfg()
        removed_events = []
        if remove_object_disturbance:
            for name in OBJECT_DISTURBANCE_EVENTS:
                if name in cfg.events:
                    cfg.events.pop(name)
                    removed_events.append(name)
        task = "Wuji-Hand2-Reorient-v0"
    else:
        raise ValueError(case)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    return task, cfg, removed_events


def _static_report(
    env: Any, case: str, steps: int, output_dir: Path, assets_dir: Path, removed_events: list[str]
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    base = env.unwrapped
    num_envs = base.num_envs
    dt = float(base.step_dt)
    base.reset(seed=int(base.cfg.seed))
    pos_rows: list[np.ndarray] = []
    quat_rows: list[np.ndarray] = []
    linvel_rows: list[np.ndarray] = []
    angvel_rows: list[np.ndarray] = []
    cage_rows: list[np.ndarray] = []
    cage_drop_rows: list[np.ndarray] = []
    terminated_rows: list[np.ndarray] = []
    timeout_rows: list[np.ndarray] = []
    zero_action = torch.zeros((num_envs, base.action_manager.total_action_dim), device=base.device)
    for _ in range(steps):
        _, _, terminated, timeouts, _ = base.step(zero_action)
        cube = base.scene["object"]
        pos_rows.append(_numpy(cube.data.root_link_pos_w))
        quat_rows.append(_numpy(cube.data.root_link_quat_w))
        linvel_rows.append(_numpy(cube.data.root_link_lin_vel_w))
        angvel_rows.append(_numpy(cube.data.root_link_ang_vel_w))
        cage_counter = getattr(base, "_cage_penalty_counter", None)
        cage_rows.append(_numpy(cage_counter) if cage_counter is not None else np.zeros(num_envs))
        cage_drop_rows.append(_numpy(base.termination_manager.get_term("cage_drop"), dtype=np.bool_))
        terminated_rows.append(_numpy(terminated, dtype=np.bool_))
        timeout_rows.append(_numpy(timeouts, dtype=np.bool_))

    position = np.stack(pos_rows)
    quaternion = np.stack(quat_rows)
    linear = np.stack(linvel_rows)
    angular = np.stack(angvel_rows)
    cage = np.stack(cage_rows)
    cage_drop = np.stack(cage_drop_rows)
    terminated = np.stack(terminated_rows)
    timeouts = np.stack(timeout_rows)
    time = np.arange(1, steps + 1, dtype=np.float64) * dt
    read_mask = (time >= 1.0) & (time <= 10.0)
    fd_linear, fd_angular = _finite_difference(position, quaternion, dt)
    fd_time = time[1:]
    fd_mask = (fd_time >= 1.0) & (fd_time <= 10.0)

    linear_speed = np.linalg.norm(linear[read_mask], axis=-1)
    angular_speed = np.linalg.norm(angular[read_mask], axis=-1)
    fd_linear_speed = np.linalg.norm(fd_linear[fd_mask], axis=-1)
    fd_angular_speed = np.linalg.norm(fd_angular[fd_mask], axis=-1)
    per_env_linear_rms = np.sqrt(np.mean(linear_speed * linear_speed, axis=0))
    per_env_angular_rms = np.sqrt(np.mean(angular_speed * angular_speed, axis=0))
    per_env_linear_max = np.max(linear_speed, axis=0)
    per_env_angular_max = np.max(angular_speed, axis=0)
    representative = int(np.argmax(per_env_linear_max + per_env_angular_max))

    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"reorient-static-{case}-trajectory-{DATE_TAG}.npz"
    np.savez_compressed(
        npz_path,
        time=time,
        cube_pos_w=position,
        cube_quat_w=quaternion,
        cube_linvel_w=linear,
        cube_angvel_w=angular,
        cage_counter=cage,
        cage_drop=cage_drop,
        terminated=terminated,
        timeouts=timeouts,
        fd_linvel_w=fd_linear,
        fd_angvel_w=fd_angular,
        representative_env=np.asarray(representative, dtype=np.int64),
    )
    figure_path = assets_dir / f"reorient-static-{case}-trajectory-{DATE_TAG}.png"
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(time, np.linalg.norm(linear[:, representative], axis=-1) * 1e3, label="readback")
    axes[0].plot(fd_time, np.linalg.norm(fd_linear[:, representative], axis=-1) * 1e3, "--", label="finite difference")
    axes[0].set_ylabel("Cube linear speed (mm/s)")
    axes[0].legend()
    axes[1].plot(time, np.linalg.norm(angular[:, representative], axis=-1), label="readback")
    axes[1].plot(fd_time, np.linalg.norm(fd_angular[:, representative], axis=-1), "--", label="finite difference")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Cube angular speed (rad/s)")
    axes[1].legend()
    fig.suptitle(f"{case.title()} zero-action static smoke; representative environment {representative}")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    report = {
        "case": case,
        "task": "Wuji-Hand2-Reorient-Play-v0" if case == "play" else "Wuji-Hand2-Reorient-v0",
        "num_envs": num_envs,
        "steps": steps,
        "step_dt": dt,
        "duration_s": float(steps * dt),
        "removed_events": removed_events,
        "cage_drop_trigger_count": int(cage_drop.sum()),
        "cage_drop_env_count": int(np.count_nonzero(np.any(cage_drop, axis=0))),
        "cage_counter_max": float(cage.max()),
        "linear_velocity_rms_readback_m_per_s": float(np.sqrt(np.mean(linear_speed * linear_speed))),
        "angular_velocity_rms_readback_rad_per_s": float(np.sqrt(np.mean(angular_speed * angular_speed))),
        "linear_velocity_rms_fd_m_per_s": float(np.sqrt(np.mean(fd_linear_speed * fd_linear_speed))),
        "angular_velocity_rms_fd_rad_per_s": float(np.sqrt(np.mean(fd_angular_speed * fd_angular_speed))),
        "linear_velocity_rms_readback_mm_per_s": float(np.sqrt(np.mean(linear_speed * linear_speed)) * 1e3),
        "per_env_linear_rms_mm_per_s": (per_env_linear_rms * 1e3).tolist(),
        "per_env_angular_rms_rad_per_s": per_env_angular_rms.tolist(),
        "per_env_linear_max_mm_per_s": (per_env_linear_max * 1e3).tolist(),
        "per_env_angular_max_rad_per_s": per_env_angular_max.tolist(),
        "per_env_linear_rms_median_mm_per_s": float(np.median(per_env_linear_rms) * 1e3),
        "per_env_angular_rms_median_rad_per_s": float(np.median(per_env_angular_rms)),
        "per_env_linear_max_median_mm_per_s": float(np.median(per_env_linear_max) * 1e3),
        "per_env_angular_max_median_rad_per_s": float(np.median(per_env_angular_max)),
        "representative_env": representative,
        "figure": str(figure_path),
        "data": str(npz_path),
        "thresholds": {"linear_rms_mm_per_s": 5.0, "angular_rms_rad_per_s": 0.1, "cage_drop": 0},
        "pass": bool(
            cage_drop.sum() == 0
            and np.sqrt(np.mean(linear_speed * linear_speed)) < 0.005
            and np.sqrt(np.mean(angular_speed * angular_speed)) < 0.1
        ),
    }
    report_path = output_dir / f"reorient-static-{case}-{DATE_TAG}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "case",
                    "cage_drop_trigger_count",
                    "cage_counter_max",
                    "linear_velocity_rms_readback_mm_per_s",
                    "angular_velocity_rms_readback_rad_per_s",
                    "linear_velocity_rms_fd_m_per_s",
                    "angular_velocity_rms_fd_rad_per_s",
                    "pass",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return report_path


def _diagnostic_report(
    env: Any,
    case: str,
    steps: int,
    seed: int,
    output_dir: Path,
    assets_dir: Path,
    removed_events: list[str],
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    base = env.unwrapped
    from wuji_isaaclab.tasks.reorient.config.wuji_hand2.agents.rsl_rl_ppo_cfg import WujiHand2ReorientRslRlRunnerCfg

    runner_cfg = WujiHand2ReorientRslRlRunnerCfg()
    base.max_common_steps = int(runner_cfg.max_iterations) * int(runner_cfg.num_steps_per_env)
    base.reset(seed=seed)
    num_envs = int(base.num_envs)
    dt = float(base.step_dt)
    rng = np.random.default_rng(seed)
    termination_names = list(base.termination_manager._term_names)
    termination_flags: list[np.ndarray] = []
    height_rows: list[np.ndarray] = []
    cage_rows: list[np.ndarray] = []
    outside_rows: list[np.ndarray] = []
    cage_size_rows: list[np.ndarray] = []
    cage_term = next(
        (
            cfg.func
            for cfg in base.reward_manager._class_term_cfgs
            if cfg.func.__class__.__name__ == "CageEscapePenalty"
        ),
        None,
    )
    action_dim = int(base.action_manager.total_action_dim)
    for _ in range(steps):
        action = torch.as_tensor(
            rng.uniform(-1.0, 1.0, size=(num_envs, action_dim)).astype(np.float32),
            device=base.device,
        )
        base.step(action)
        termination_flags.append(
            np.stack(
                [_numpy(base.termination_manager.get_term(name), dtype=np.bool_) for name in termination_names],
                axis=-1,
            )
        )
        height_rows.append(_numpy(base.scene["object"].data.root_link_pos_w[:, 2]))
        counter = getattr(base, "_cage_penalty_counter", None)
        cage_rows.append(_numpy(counter) if counter is not None else np.zeros(num_envs, dtype=np.float64))
        if cage_term is None:
            outside_rows.append(np.zeros(num_envs, dtype=np.bool_))
            cage_size_rows.append(np.zeros((num_envs, 3), dtype=np.float64))
        else:
            _, _, full_size, outside = cage_term.cage_boxes_w()
            outside_rows.append(_numpy(outside, dtype=np.bool_))
            cage_size_rows.append(_numpy(full_size))

    flags = np.stack(termination_flags)
    heights = np.stack(height_rows)
    counters = np.stack(cage_rows)
    outside = np.stack(outside_rows)
    cage_sizes = np.stack(cage_size_rows)
    term_counts = {name: int(flags[:, :, index].sum()) for index, name in enumerate(termination_names)}
    term_env_counts = {
        name: int(np.count_nonzero(np.any(flags[:, :, index], axis=0))) for index, name in enumerate(termination_names)
    }
    outside_step_counts = outside.sum(axis=0).astype(np.int64)
    per_env_max_counter = counters.max(axis=0)
    outside_counter_pairs = int(np.count_nonzero(outside & (counters > 0.0)))
    heights_flat = heights.reshape(-1)
    quantiles = np.quantile(heights_flat, [0.0, 0.01, 0.5, 0.99, 1.0])
    term_cfgs = {}
    for name in termination_names:
        cfg = base.termination_manager.get_term_cfg(name)
        term_cfgs[name] = {
            "time_out": bool(cfg.time_out),
            "params_repr": {key: repr(value) for key, value in cfg.params.items()},
        }
    cage_geometry = None
    if cage_term is not None:
        cage_geometry = {
            "margin_m": float(cage_term._margin),
            "up_axis": int(cage_term._up_axis),
            "up_margin_m": 0.03,
            "max_outside_steps": int(cage_term._max_outside_steps),
            "max_count": float(cage_term._max_count),
            "counter_decay_rate": float(cage_term._counter_decay_rate),
            "full_size_min_m": cage_sizes.reshape(-1, 3).min(axis=0).tolist(),
            "full_size_max_m": cage_sizes.reshape(-1, 3).max(axis=0).tolist(),
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"termination-diagnostic-{case}-{DATE_TAG}.npz"
    np.savez_compressed(
        data_path,
        time=np.arange(1, steps + 1, dtype=np.float64) * dt,
        termination_flags=flags,
        cube_center_height_m=heights,
        cage_counter=counters,
        cage_outside=outside,
        cage_full_size_m=cage_sizes,
    )
    figure_path = assets_dir / f"termination-diagnostic-{case}-{DATE_TAG}.png"
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].hist(heights_flat, bins=40, color="tab:blue")
    axes[0].set_ylabel("Samples")
    axes[0].set_title(f"{case.title()} random-action cube center height")
    axes[1].plot(np.arange(1, steps + 1) * dt, counters.max(axis=1), label="max cage counter")
    axes[1].plot(
        np.arange(1, steps + 1) * dt,
        outside.mean(axis=1) * max(float(counters.max()), 1.0),
        label="outside fraction scaled",
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Counter / scaled fraction")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    report = {
        "case": case,
        "task": "Wuji-Hand2-Reorient-Play-v0" if case == "play" else "Wuji-Hand2-Reorient-v0",
        "num_envs": num_envs,
        "steps": steps,
        "duration_s": float(steps * dt),
        "seed": seed,
        "removed_events": removed_events,
        "termination_names": termination_names,
        "termination_config": term_cfgs,
        "termination_trigger_counts": term_counts,
        "termination_trigger_env_counts": term_env_counts,
        "cube_center_height_quantiles_m": {
            "q00": float(quantiles[0]),
            "q01": float(quantiles[1]),
            "q50": float(quantiles[2]),
            "q99": float(quantiles[3]),
            "q100": float(quantiles[4]),
        },
        "cage_counter_max": float(counters.max()),
        "cage_counter_per_env_max": per_env_max_counter.tolist(),
        "cage_outside_step_count_max": int(outside_step_counts.max()),
        "cage_outside_env_count": int(np.count_nonzero(outside_step_counts)),
        "outside_counter_pairs": outside_counter_pairs,
        "cage_geometry": cage_geometry,
        "figure": str(figure_path),
        "data": str(data_path),
    }
    report_path = output_dir / f"termination-diagnostic-{case}-{DATE_TAG}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                "case": case,
                "termination_trigger_counts": term_counts,
                "termination_trigger_env_counts": term_env_counts,
                "cube_center_height_quantiles_m": report["cube_center_height_quantiles_m"],
                "cage_counter_max": report["cage_counter_max"],
                "cage_outside_step_count_max": report["cage_outside_step_count_max"],
                "outside_counter_pairs": outside_counter_pairs,
                "report": str(report_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return report_path


def _camera_cfg():
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils.math import quat_from_matrix

    eye = np.asarray((0.15, -0.33, 0.78), dtype=np.float64)
    target = np.asarray((-0.055, 0.0, 0.54), dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    left = np.cross(np.asarray((0.0, 0.0, 1.0)), forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    rotation = torch.as_tensor(np.stack((forward, left, up), axis=-1), dtype=torch.float32)
    orientation = tuple(float(value) for value in quat_from_matrix(rotation).tolist())

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/SmokeCamera",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=30.0,
            focus_distance=1.0,
            clipping_range=(0.01, 5.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in eye),
            rot=orientation,
            convention="world",
        ),
        data_types=["rgb"],
        width=320,
        height=240,
    )


def _tile_frame(camera: Any, scene: Any, title: str, elapsed_s: float) -> np.ndarray:
    from PIL import Image, ImageDraw

    rgb = camera.data.output["rgb"]
    if hasattr(rgb, "detach"):
        rgb = rgb.detach().cpu().numpy()
    rgb = np.asarray(rgb)
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    rgb = np.asarray(np.clip(rgb, 0, 255), dtype=np.uint8)
    num_envs, height, width, _ = rgb.shape
    cols = int(np.ceil(np.sqrt(num_envs)))
    rows = int(np.ceil(num_envs / cols))
    banner_height = 38
    canvas = Image.new("RGB", (cols * width, rows * height + banner_height), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, banner_height), fill=(20, 40, 60))
    draw.text((10, 10), f"{title} | t = {elapsed_s:.2f} s", fill=(255, 255, 255))
    for env_id in range(num_envs):
        row, col = divmod(env_id, cols)
        tile = Image.fromarray(rgb[env_id], mode="RGB")
        canvas.paste(tile, (col * width, row * height + banner_height))
        draw.text((col * width + 6, row * height + banner_height + 6), f"env {env_id:02d}", fill=(255, 255, 255))
    return np.asarray(canvas)


def _record_video(env: Any, kind: str, seconds: float, seed: int, output_path: Path) -> None:
    import imageio.v2 as imageio
    import torch

    base = env.unwrapped
    camera = base.scene["camera"]
    steps = int(round(seconds / float(base.step_dt)))
    rng = np.random.default_rng(seed)
    base.reset(seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output_path), fps=int(round(1.0 / float(base.step_dt))), codec="libx264", quality=8)
    try:
        for step in range(steps):
            if kind == "random":
                action = torch.as_tensor(
                    rng.uniform(-1.0, 1.0, size=(base.num_envs, base.action_manager.total_action_dim)).astype(
                        np.float32
                    ),
                    device=base.device,
                )
            else:
                action = torch.zeros((base.num_envs, base.action_manager.total_action_dim), device=base.device)
            base.step(action)
            frame = _tile_frame(
                camera, base.scene, f"WUJI Hand 2 Reorient - {kind} action", (step + 1) * float(base.step_dt)
            )
            writer.append_data(frame)
    finally:
        writer.close()
    print(f"[smoke-videos] wrote {output_path} frames={steps}", flush=True)


def main() -> None:
    args = _parse_args()
    if args.mode in ("static", "diagnostic"):
        num_envs = args.num_envs or 64
    else:
        num_envs = args.num_envs or 16
    if num_envs <= 0:
        raise ValueError("--num_envs must be positive")

    from isaaclab.app import AppLauncher

    launch_args = vars(args).copy()
    for key in (
        "mode",
        "static_case",
        "diagnostic_case",
        "video_kind",
        "num_envs",
        "static_steps",
        "diagnostic_seconds",
        "random_seconds",
        "zero_seconds",
        "seed",
        "output_dir",
        "assets_dir",
    ):
        launch_args.pop(key, None)
    app_launcher = AppLauncher(argparse.Namespace(**launch_args))
    simulation_app = app_launcher.app
    env = None
    sim_utils = None
    try:
        import gymnasium as gym
        import isaaclab.sim as sim_utils_module
        import torch

        import wuji_isaaclab.tasks  # noqa: F401

        sim_utils = sim_utils_module
        torch.manual_seed(args.seed)
        if args.mode == "static":
            task, cfg, removed_events = _configure_env(args.static_case, num_envs, args.seed)
            env = gym.make(task, cfg=cfg)
            _static_report(env, args.static_case, args.static_steps, args.output_dir, args.assets_dir, removed_events)
        elif args.mode == "diagnostic":
            task, cfg, removed_events = _configure_env(
                args.diagnostic_case,
                num_envs,
                args.seed,
                remove_object_disturbance=False,
            )
            env = gym.make(task, cfg=cfg)
            diagnostic_steps = int(round(args.diagnostic_seconds / float(env.unwrapped.step_dt)))
            _diagnostic_report(
                env,
                args.diagnostic_case,
                diagnostic_steps,
                args.seed,
                args.output_dir,
                args.assets_dir,
                removed_events,
            )
        else:
            task, cfg, _ = _configure_env("play", num_envs, args.seed)
            cfg.scene.camera = _camera_cfg()
            from isaaclab.assets import AssetBaseCfg

            cfg.scene.light = AssetBaseCfg(
                prim_path="/World/SmokeLight",
                spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9)),
            )
            env = gym.make(task, cfg=cfg, render_mode="rgb_array")
            if args.video_kind in ("random", "all"):
                _record_video(
                    env,
                    "random",
                    args.random_seconds,
                    args.seed,
                    args.assets_dir / f"reorient-random-action-{DATE_TAG}.mp4",
                )
            if args.video_kind in ("zero", "all"):
                _record_video(
                    env,
                    "zero",
                    args.zero_seconds,
                    args.seed + 1,
                    args.assets_dir / f"reorient-zero-action-{DATE_TAG}.mp4",
                )
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if sim_utils is not None:
            sim_utils.SimulationContext.clear_instance()
        os._exit(1)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if sim_utils is not None:
            sim_utils.SimulationContext.clear_instance()
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
