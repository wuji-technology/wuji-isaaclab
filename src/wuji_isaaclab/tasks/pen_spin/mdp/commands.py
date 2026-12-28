# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Reference-clip command: replays one clip frame per control step (negative ``time_steps`` hold the first frame)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, quat_inv, quat_mul, subtract_frame_transforms

from wuji_isaaclab.tasks.pen_spin.constants import (
    AXIS_POINT_RADIUS_M,
    OBJECT_POSITION_TANH_SCALE_M,
    RIGHT_FINGER_JOINT_NAMES,
    RIGHT_FIXED_WRIST_POSE_W,
    RIGHT_HAND_LINK_NAMES,
)
from wuji_isaaclab.tasks.pen_spin.mdp.observations import (
    bounded_object_pose_to_points_wrist_local,
    make_axis_points,
    object_pose_to_points_wrist_local,
    world_points_to_wrist_local,
)
from wuji_isaaclab.tasks.pen_spin.tooling.clip_store import ResolvedClipSet, TrackingClip
from wuji_isaaclab.tasks.pen_spin.tooling.recipe import resolve_recipe

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class SingleHandTrackingCommand(CommandTerm):
    """Current-frame reference: 20 joint angles + 6 bounded pen axis points + 63 wrist-local link positions = 89."""

    cfg: SingleHandTrackingCommandCfg

    def __init__(self, cfg: SingleHandTrackingCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        _validate_cfg(cfg)

        (clip_set,) = resolve_recipe(
            cfg.recipe_path, clips_root=cfg.clips_root or None, verify_clip_hashes=True
        ).clip_sets
        data = read_clip_set(clip_set, device=self.device)
        self.frame_dt = float(data["frame_dt"])
        self._validate_control_frequency()
        lengths = data["trajectory_lengths"]
        self._trajectory_ends = torch.cumsum(lengths, dim=0)
        self._trajectory_starts = torch.cat((self._trajectory_ends.new_zeros(1), self._trajectory_ends[:-1]))
        self._frames: dict[str, torch.Tensor] = {
            k: data[k] for k in ("joint_pos", "joint_vel", "wrist_pose_w", "object_pose", "link_pos")
        }
        self._validate_frames()

        self._configure_fixed_wrist_reference()

        dtype = self._frames["object_pose"].dtype
        self.axis_points = make_axis_points(cfg.axis_point_radius_m, device=self.device, dtype=dtype)
        self._object_axis_points = object_pose_to_points_wrist_local(
            self._frames["object_pose"], self.axis_points
        ).flatten(1)
        self._bounded_object_axis_points = bounded_object_pose_to_points_wrist_local(
            self._frames["object_pose"], self.axis_points, position_tanh_scale_m=cfg.object_position_tanh_scale_m
        ).flatten(1)

        self._configure_adaptive_sampling_bins()

        self.trajectory_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros_like(self.trajectory_ids)
        self._episode_start_steps = torch.zeros_like(self.trajectory_ids)
        self._reset_prepared = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        num_bins = self._bin_trajectory_ids.numel()
        self.bin_failure_scores = torch.zeros(num_bins, dtype=torch.float32, device=self.device)
        # Episode outcomes since the last score update: [trials; failures] per bin.
        self._pending_bin_outcomes = torch.zeros((2, num_bins), dtype=torch.float32, device=self.device)
        self._steps_since_score_update = 0
        self._sampling_probability = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._sampled_bin_failure_score = torch.zeros_like(self._sampling_probability)
        self._sampling_entropy = torch.zeros_like(self._sampling_probability)
        self._sampling_top1_prob = torch.zeros_like(self._sampling_probability)
        self._sampling_top1_bin = torch.zeros_like(self._sampling_probability)
        for name in (
            "sampling_probability",
            "bin_failure_score",
            "sampling_entropy",
            "sampling_top1_prob",
            "sampling_top1_bin",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def _validate_control_frequency(self) -> None:
        control_dt = float(self._env.step_dt)
        if abs(self.frame_dt - control_dt) > 1e-3 * control_dt:
            raise ValueError(
                f"clip fps {1.0 / self.frame_dt:.4g} Hz (frame_dt={self.frame_dt:.6g}s) must match the control "
                f"frequency {1.0 / control_dt:.4g} Hz (step_dt={control_dt:.6g}s): a mismatch time-warps the reference."
            )

    def _validate_frames(self) -> None:
        expected_joints = len(self.cfg.joint_names)
        expected_links = len(self.cfg.link_names)
        if len(set(self.cfg.link_names)) != expected_links:
            raise ValueError("link_names must be unique")
        if self._frames["joint_pos"].shape[1:] != (expected_joints,):
            raise ValueError(
                f"tracking joint width must be {expected_joints}, got {tuple(self._frames['joint_pos'].shape)}"
            )
        if self._frames["link_pos"].shape[1:] != (expected_links, 3):
            raise ValueError(
                f"tracking link shape must be (*, {expected_links}, 3), got {tuple(self._frames['link_pos'].shape)}"
            )

    def _configure_fixed_wrist_reference(self) -> None:
        """Rebase every wrist-local trajectory onto one physical wrist mount (env origin is added when read)."""
        dtype = self._frames["wrist_pose_w"].dtype
        pose = torch.as_tensor(self.cfg.fixed_wrist_pose_w, device=self.device, dtype=dtype)
        if pose.shape != (7,) or not torch.isfinite(pose).all():
            raise ValueError("fixed_wrist_pose_w must contain seven finite values")
        pose = pose.clone()
        pose[3:] = _normalized_quat(pose[3:].unsqueeze(0), "fixed_wrist_pose_w")[0]
        num_frames = self._frames["wrist_pose_w"].shape[0]
        wrist_pose_w = pose.unsqueeze(0).expand(num_frames, -1).clone()

        object_pose = self._frames["object_pose"]
        object_pos_w, object_quat_w = combine_frame_transforms(
            wrist_pose_w[:, :3], wrist_pose_w[:, 3:], object_pose[:, :3], object_pose[:, 3:]
        )
        object_pose_w = torch.cat((object_pos_w, object_quat_w), dim=-1)
        object_linvel_w = torch.zeros_like(object_pos_w)
        object_angvel_w = torch.zeros_like(object_pos_w)
        for start, end in zip(self._trajectory_starts.tolist(), self._trajectory_ends.tolist(), strict=True):
            linear, angular = object_velocity_from_pose(object_pose_w[start:end], frame_dt=self.frame_dt)
            object_linvel_w[start:end] = linear
            object_angvel_w[start:end] = angular
        self._frames.update(wrist_pose_w=wrist_pose_w, object_linvel_w=object_linvel_w, object_angvel_w=object_angvel_w)

    def _configure_adaptive_sampling_bins(self) -> None:
        trajectory_lengths = self._trajectory_ends - self._trajectory_starts
        bin_size_frames = max(1, round(self.cfg.adaptive_sampling_bin_seconds / self.frame_dt))
        self._adaptive_sampling_bin_size_frames = bin_size_frames

        start_slots = (trajectory_lengths - 1).clamp_min(1)
        self._trajectory_bin_counts = torch.div(
            start_slots + bin_size_frames - 1, bin_size_frames, rounding_mode="floor"
        )
        self._trajectory_bin_offsets = torch.cat(
            (self._trajectory_bin_counts.new_zeros(1), self._trajectory_bin_counts.cumsum(0)[:-1])
        )
        trajectory_ids = torch.arange(trajectory_lengths.numel(), device=self.device, dtype=torch.long)
        self._bin_trajectory_ids = torch.repeat_interleave(trajectory_ids, self._trajectory_bin_counts)
        bin_ids = torch.arange(self._bin_trajectory_ids.numel(), device=self.device, dtype=torch.long)
        local_bin_ids = bin_ids - self._trajectory_bin_offsets[self._bin_trajectory_ids]
        self._bin_start_steps = local_bin_ids * bin_size_frames
        self._bin_stop_steps = torch.minimum(
            self._bin_start_steps + bin_size_frames, start_slots[self._bin_trajectory_ids]
        )

        kernel_offsets = torch.arange(self.cfg.adaptive_sampling_kernel_size, device=self.device, dtype=torch.long)
        final_bin_ids = (
            self._trajectory_bin_offsets[self._bin_trajectory_ids]
            + self._trajectory_bin_counts[self._bin_trajectory_ids]
            - 1
        )
        self._bin_kernel_indices = torch.minimum(bin_ids[:, None] + kernel_offsets[None, :], final_bin_ids[:, None])
        kernel = self.cfg.adaptive_sampling_kernel_decay ** kernel_offsets.to(torch.float32)
        self._adaptive_sampling_kernel = kernel / kernel.sum()

    @property
    def command(self) -> torch.Tensor:
        """(N, 89); exactly the deploy runtime's ``motion`` observation term."""
        return torch.cat((self.joint_pos, self.bounded_object_axis_points, self.link_pos.flatten(1)), dim=-1)

    @property
    def num_trajectories(self) -> int:
        return self._trajectory_ends.numel()

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(self.cfg.joint_names)

    @property
    def trajectory_starts(self) -> torch.Tensor:
        return self._trajectory_starts[self.trajectory_ids]

    @property
    def trajectory_ends(self) -> torch.Tensor:
        return self._trajectory_ends[self.trajectory_ids]

    @property
    def trajectory_lengths(self) -> torch.Tensor:
        return self.trajectory_ends - self.trajectory_starts

    @property
    def frame_ids(self) -> torch.Tensor:
        elapsed = self.time_steps.clamp_min(0).minimum(self.trajectory_lengths - 1)
        return self.trajectory_starts + elapsed

    @property
    def holding_first_frame(self) -> torch.Tensor:
        return self.time_steps < 0

    def _current(self, field: str) -> torch.Tensor:
        return self._frames[field][self.frame_ids]

    def _current_velocity(self, field: str) -> torch.Tensor:
        """A held frame does not move, whatever velocity the clip starts with."""
        return self._current(field) * ~self.holding_first_frame.unsqueeze(-1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._current("joint_pos")

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._current_velocity("joint_vel")

    @property
    def wrist_pose_w(self) -> torch.Tensor:
        pose = self._current("wrist_pose_w")
        pose[:, :3] += self._env.scene.env_origins
        return pose

    @property
    def object_pose(self) -> torch.Tensor:
        """(N, 7) wrist-local pen pose."""
        return self._current("object_pose")

    @property
    def object_linvel_w(self) -> torch.Tensor:
        return self._current_velocity("object_linvel_w")

    @property
    def object_angvel_w(self) -> torch.Tensor:
        return self._current_velocity("object_angvel_w")

    @property
    def link_pos(self) -> torch.Tensor:
        """(N, 21, 3) wrist-local."""
        return self._current("link_pos")

    @property
    def object_axis_points(self) -> torch.Tensor:
        return self._object_axis_points[self.frame_ids]

    @property
    def bounded_object_axis_points(self) -> torch.Tensor:
        return self._bounded_object_axis_points[self.frame_ids]

    def _bin_ids_at(self, env_ids: torch.Tensor, local_steps: torch.Tensor) -> torch.Tensor:
        trajectory_ids = self.trajectory_ids[env_ids]
        trajectory_lengths = self._trajectory_ends[trajectory_ids] - self._trajectory_starts[trajectory_ids]
        final_start_steps = (trajectory_lengths - 2).clamp_min(0)
        local_steps = local_steps.clamp_min(0).minimum(final_start_steps)
        local_bin_ids = torch.div(local_steps, self._adaptive_sampling_bin_size_frames, rounding_mode="floor").minimum(
            self._trajectory_bin_counts[trajectory_ids] - 1
        )
        return self._trajectory_bin_offsets[trajectory_ids] + local_bin_ids

    def _record_bin_outcomes(self, env_ids: torch.Tensor) -> None:
        """An episode is one trial in every bin it entered: survived each bin before the last, outcome in the last."""
        if self.cfg.trajectory_sampling_mode != "adaptive":
            return
        termination_manager = self._env.termination_manager
        terminated = termination_manager.terminated[env_ids]
        timed_out = termination_manager.time_outs[env_ids]
        unstable = termination_manager.get_term("unstable")[env_ids]
        failed = terminated & ~unstable
        succeeded = timed_out & ~terminated
        has_outcome = (failed | succeeded) & ~unstable & (self._env.episode_length_buf[env_ids] > 0)
        completed = env_ids[has_outcome]
        if len(completed) == 0:
            return
        final_bin_ids = self._bin_ids_at(completed, self.time_steps[completed])
        first_bin_ids = self._bin_ids_at(completed, self._episode_start_steps[completed])
        outcomes = failed[has_outcome].to(self.bin_failure_scores.dtype)
        num_bins = self.bin_failure_scores.numel()
        entered = torch.bincount(first_bin_ids, minlength=num_bins + 1)
        entered -= torch.bincount(final_bin_ids + 1, minlength=num_bins + 1)
        counts = entered.cumsum(0)[:num_bins]
        failure_sums = torch.bincount(final_bin_ids, weights=outcomes, minlength=num_bins)
        self._pending_bin_outcomes[0] += counts
        self._pending_bin_outcomes[1] += failure_sums

    def _update_bin_failure_scores(self) -> None:
        """Runs on a fixed step count, never on reset: ranks reset at different times and a partial collective hangs."""
        self._steps_since_score_update += 1
        if self._steps_since_score_update < self.cfg.adaptive_sampling_update_steps:
            return
        self._steps_since_score_update = 0
        if dist.is_initialized():
            dist.all_reduce(self._pending_bin_outcomes)
        counts, failure_sums = self._pending_bin_outcomes
        updated = counts > 0
        batch_failure_rates = failure_sums[updated] / counts[updated]
        decay_powers = self.cfg.adaptive_sampling_ema_decay ** counts[updated]
        self.bin_failure_scores[updated] = (
            decay_powers * self.bin_failure_scores[updated] + (1.0 - decay_powers) * batch_failure_rates
        )
        self._pending_bin_outcomes.zero_()

    def _adaptive_sampling_probabilities(self) -> torch.Tensor:
        gathered = self.bin_failure_scores[self._bin_kernel_indices]
        scores = (gathered * self._adaptive_sampling_kernel).sum(dim=-1)
        uniform = torch.full_like(scores, 1.0 / scores.numel())
        score_sum = scores.sum()
        proportional = torch.where(
            score_sum > 0.0, scores / score_sum.clamp_min(torch.finfo(scores.dtype).eps), uniform
        )
        mix = self.cfg.adaptive_sampling_uniform_mix
        return mix * uniform + (1.0 - mix) * proportional

    def _set_sampling_distribution_metrics(
        self, selected: torch.Tensor, probabilities: torch.Tensor, *, adaptive: bool
    ) -> None:
        if probabilities.numel() > 1:
            entropy = -(probabilities * probabilities.clamp_min(1.0e-12).log()).sum() / math.log(probabilities.numel())
        else:
            entropy = probabilities.new_tensor(1.0)
        top_probability, top_index = probabilities.max(dim=0)
        self._sampling_entropy[selected] = entropy
        self._sampling_top1_prob[selected] = top_probability
        self._sampling_top1_bin[selected] = (
            top_index.to(probabilities.dtype) / probabilities.numel() if adaptive else 0.0
        )

    def prepare_reset(self, env_ids: torch.Tensor) -> None:
        """Draw (clip, start frame); the reset event calls this before writing state, ahead of ``_resample_command``."""
        env_ids = self._as_env_ids(env_ids)
        self._record_bin_outcomes(env_ids)
        n = len(env_ids)
        if self.cfg.trajectory_sampling_mode == "adaptive":
            probabilities = self._adaptive_sampling_probabilities()
            sampled_bins = torch.multinomial(probabilities, n, replacement=True)
            self.trajectory_ids[env_ids] = self._bin_trajectory_ids[sampled_bins]
            starts = self._bin_start_steps[sampled_bins]
            widths = self._bin_stop_steps[sampled_bins] - starts
            offsets = (torch.rand((n,), device=self.device) * widths.to(torch.float32)).to(torch.long)
            self.time_steps[env_ids] = starts + offsets
            self._sampling_probability[env_ids] = probabilities[sampled_bins]
            self._sampled_bin_failure_score[env_ids] = self.bin_failure_scores[sampled_bins]
            self._set_sampling_distribution_metrics(env_ids, probabilities, adaptive=True)
        else:
            probabilities = torch.full((self.num_trajectories,), 1.0 / self.num_trajectories, device=self.device)
            sampled = torch.randint(self.num_trajectories, (n,), device=self.device)
            self.trajectory_ids[env_ids] = sampled
            self.time_steps[env_ids] = 0
            self._sampling_probability[env_ids] = probabilities[sampled]
            self._sampled_bin_failure_score[env_ids] = 0.0
            self._set_sampling_distribution_metrics(env_ids, probabilities, adaptive=False)
        self._hold_first_frame(env_ids)
        self._episode_start_steps[env_ids] = self.time_steps[env_ids]
        self._reset_prepared[env_ids] = True

    def _hold_first_frame(self, env_ids: torch.Tensor) -> None:
        if self.cfg.first_frame_hold_prob <= 0.0:
            return
        held = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.first_frame_hold_prob]
        if len(held) == 0:
            return
        hold_min, hold_max = (round(seconds / self.frame_dt) for seconds in self.cfg.first_frame_hold_s)
        self.time_steps[held] = -torch.randint(hold_min, hold_max + 1, (len(held),), device=self.device)

    def _as_env_ids(self, env_ids: Sequence[int] | slice | torch.Tensor) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        env_ids = self._as_env_ids(env_ids)
        pending = env_ids[~self._reset_prepared[env_ids]]
        if len(pending):
            self.prepare_reset(pending)
        self._reset_prepared[env_ids] = False

    def _update_command(self) -> None:
        self.time_steps += 1
        if self.cfg.trajectory_sampling_mode == "adaptive":
            self._update_bin_failure_scores()

    def _update_metrics(self) -> None:
        self.metrics["sampling_probability"].copy_(self._sampling_probability)
        self.metrics["bin_failure_score"].copy_(self._sampled_bin_failure_score)
        self.metrics["sampling_entropy"].copy_(self._sampling_entropy)
        self.metrics["sampling_top1_prob"].copy_(self._sampling_top1_prob)
        self.metrics["sampling_top1_bin"].copy_(self._sampling_top1_bin)

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        pass

    def _debug_vis_callback(self, event) -> None:
        pass


@configclass
class SingleHandTrackingCommandCfg(CommandTermCfg):
    class_type: type = SingleHandTrackingCommand
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    """Never resample on a timer; a new clip/frame is drawn only on reset."""

    recipe_path: str = ""
    clips_root: str = ""
    """Empty = ``tasks/pen_spin/data/rawdata/clips``; a str rather than None so hydra can override it."""
    axis_point_radius_m: float = AXIS_POINT_RADIUS_M
    object_position_tanh_scale_m: float = OBJECT_POSITION_TANH_SCALE_M
    joint_names: tuple[str, ...] = RIGHT_FINGER_JOINT_NAMES
    """Clip joint order, task names; map to USD names with ``constants.finger_joint_usd_names()``."""
    link_names: tuple[str, ...] = RIGHT_HAND_LINK_NAMES
    """Task body names in clip order (21)."""
    fixed_wrist_pose_w: tuple[float, ...] = RIGHT_FIXED_WRIST_POSE_W
    """Every clip's wrist is rebased onto this physical mount pose (env origin added at runtime)."""

    trajectory_sampling_mode: str = "adaptive"
    """``uniform``: frame 0 of a random clip (play/deploy). ``adaptive``: start bin drawn by failure rate."""
    adaptive_sampling_ema_decay: float = 0.99
    adaptive_sampling_uniform_mix: float = 0.20
    adaptive_sampling_bin_seconds: float = 0.5
    adaptive_sampling_update_steps: int = 40
    adaptive_sampling_kernel_size: int = 1
    adaptive_sampling_kernel_decay: float = 0.8

    first_frame_hold_prob: float = 0.15
    """Share of resets that hold the clip's first frame (deploy holds until the operator presses Enter)."""
    first_frame_hold_s: tuple[float, float] = (0.5, 3.0)


def _validate_cfg(cfg: SingleHandTrackingCommandCfg) -> None:
    if not cfg.joint_names or not cfg.link_names:
        raise ValueError("joint_names and link_names must be configured")
    if cfg.axis_point_radius_m <= 0:
        raise ValueError("axis_point_radius_m must be positive")
    if not (math.isfinite(cfg.object_position_tanh_scale_m) and cfg.object_position_tanh_scale_m > 0.0):
        raise ValueError("object_position_tanh_scale_m must be finite and positive")
    if cfg.trajectory_sampling_mode not in ("uniform", "adaptive"):
        raise ValueError(
            f"trajectory_sampling_mode must be 'uniform' or 'adaptive', got {cfg.trajectory_sampling_mode!r}"
        )
    if not (0.0 <= cfg.adaptive_sampling_ema_decay < 1.0):
        raise ValueError("adaptive_sampling_ema_decay must be in [0, 1)")
    if not (0.0 <= cfg.adaptive_sampling_uniform_mix <= 1.0):
        raise ValueError("adaptive_sampling_uniform_mix must be in [0, 1]")
    if not (math.isfinite(cfg.adaptive_sampling_bin_seconds) and cfg.adaptive_sampling_bin_seconds > 0.0):
        raise ValueError("adaptive_sampling_bin_seconds must be finite and positive")
    if cfg.adaptive_sampling_update_steps < 1:
        raise ValueError("adaptive_sampling_update_steps must be at least 1")
    if not isinstance(cfg.adaptive_sampling_kernel_size, int) or cfg.adaptive_sampling_kernel_size <= 0:
        raise ValueError("adaptive_sampling_kernel_size must be a positive integer")
    if not (0.0 <= cfg.adaptive_sampling_kernel_decay <= 1.0):
        raise ValueError("adaptive_sampling_kernel_decay must be in [0, 1]")
    if not (0.0 <= cfg.first_frame_hold_prob <= 1.0):
        raise ValueError("first_frame_hold_prob must be in [0, 1]")
    hold_min_s, hold_max_s = cfg.first_frame_hold_s
    if not (math.isfinite(hold_max_s) and 0.0 <= hold_min_s <= hold_max_s):
        raise ValueError("first_frame_hold_s must be a finite (min, max) with 0 <= min <= max")


_ARRAY_KEYS = ("reference_qpos", "wrist_pose_w", "object_pose_w", "link_pos_w")


def read_clip_set(clip_set: ResolvedClipSet, *, device) -> dict[str, torch.Tensor | float]:
    """Concatenated: joint_pos/vel (F,20), wrist_pose_w (F,7); wrist-local object_pose (F,7), link_pos (F,21,3)."""
    if not clip_set.clips:
        raise ValueError("ResolvedClipSet must contain at least one clip")
    if not np.isfinite(clip_set.frame_dt) or clip_set.frame_dt <= 0:
        raise ValueError("ResolvedClipSet frame_dt must be finite and positive")
    trajectories = [_read_trajectory(clip, clip_set.frame_dt) for clip in clip_set.clips]
    lengths = torch.tensor([t["joint_pos"].shape[0] for t in trajectories], dtype=torch.long, device=device)

    def concatenate(field: str) -> torch.Tensor:
        return torch.cat([t[field] for t in trajectories]).to(device)

    return {
        "frame_dt": clip_set.frame_dt,
        "trajectory_lengths": lengths,
        "joint_pos": concatenate("joint_pos"),
        "joint_vel": concatenate("joint_vel"),
        "wrist_pose_w": concatenate("wrist_pose_w"),
        "object_pose": concatenate("object_pose"),
        "link_pos": concatenate("link_pos"),
    }


def _read_trajectory(clip: TrackingClip, frame_dt: float) -> dict[str, torch.Tensor]:
    """One NPZ -> validated tensors with the object pose and link positions expressed in the clip's own wrist frame."""
    clip_id, path = clip.clip_id, clip.npz_path
    if not path.is_file():
        raise FileNotFoundError(f"clip {clip_id!r} motion does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        for key in _ARRAY_KEYS:
            if key not in data:
                raise KeyError(f"clip {clip_id!r} is missing required array {key!r}")
        joint_pos = torch.as_tensor(data["reference_qpos"], dtype=torch.float32)
        wrist_pose_w = torch.as_tensor(data["wrist_pose_w"], dtype=torch.float32)
        object_pose_w = torch.as_tensor(data["object_pose_w"], dtype=torch.float32)
        link_pos_w = torch.as_tensor(data["link_pos_w"], dtype=torch.float32)

    frames = joint_pos.shape[0] if joint_pos.ndim else 0
    expected = {
        "reference_qpos": (joint_pos, (frames, 20)),
        "wrist_pose_w": (wrist_pose_w, (frames, 7)),
        "object_pose_w": (object_pose_w, (frames, 7)),
        "link_pos_w": (link_pos_w, (frames, 21, 3)),
    }
    for name, (value, shape) in expected.items():
        if tuple(value.shape) != shape:
            raise ValueError(f"{name} in clip {clip_id!r} must have shape {shape}, got {tuple(value.shape)}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} in clip {clip_id!r} contains non-finite values")

    wrist_quat = _normalized_quat(wrist_pose_w[:, 3:], f"wrist_pose_w in clip {clip_id!r}")
    object_quat_w = _normalized_quat(object_pose_w[:, 3:], f"object_pose_w in clip {clip_id!r}")
    wrist_pose_w = torch.cat((wrist_pose_w[:, :3], wrist_quat), dim=-1)
    object_pos, object_quat = subtract_frame_transforms(
        wrist_pose_w[:, :3], wrist_quat, object_pose_w[:, :3], object_quat_w
    )
    link_pos = world_points_to_wrist_local(link_pos_w, wrist_pos=wrist_pose_w[:, :3], wrist_quat=wrist_quat)
    return {
        "joint_pos": joint_pos,
        "joint_vel": _diff(joint_pos, frame_dt),
        "wrist_pose_w": wrist_pose_w,
        "object_pose": torch.cat((object_pos, object_quat), dim=-1),
        "link_pos": link_pos,
    }


def _normalized_quat(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.shape[-1] != 4:
        raise ValueError(f"{name} contains an invalid quaternion")
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    if torch.any(norm <= 0):
        raise ValueError(f"{name} contains a zero-length quaternion")
    return value / norm


def object_velocity_from_pose(object_pose: torch.Tensor, *, frame_dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(T, 7) world pose sequence -> world-frame (linvel, angvel), (T, 3) each; the last row repeats the one before."""
    if frame_dt <= 0 or object_pose.ndim != 2 or object_pose.shape[-1] != 7:
        raise ValueError("object_pose must be rank 2 with last dimension 7 and positive frame_dt")
    quat = object_pose[:, 3:]
    angvel = torch.zeros_like(object_pose[:, :3])
    if len(quat) > 1:
        delta = _normalized_quat(quat_mul(quat[1:], quat_inv(quat[:-1])), "object_delta_quat")
        delta = torch.where(delta[:, :1] < 0, -delta, delta)
        sin_half = torch.linalg.vector_norm(delta[:, 1:], dim=-1)
        axis = delta[:, 1:] / sin_half.clamp_min(1e-8).unsqueeze(-1)
        step = axis * (2 * torch.atan2(sin_half, delta[:, 0].clamp(-1, 1)) / frame_dt).unsqueeze(-1)
        angvel[:-1], angvel[-1] = step, step[-1]
    return _diff(object_pose[:, :3], frame_dt), angvel


def _diff(value: torch.Tensor, dt: float) -> torch.Tensor:
    result = torch.zeros_like(value)
    if len(value) > 1:
        result[:-1] = (value[1:] - value[:-1]) / dt
        result[-1] = result[-2]
    return result


__all__ = ["SingleHandTrackingCommand", "SingleHandTrackingCommandCfg", "object_velocity_from_pose", "read_clip_set"]
