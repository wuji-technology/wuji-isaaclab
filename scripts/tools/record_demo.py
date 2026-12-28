# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Record one Play environment running a checkpoint to an mp4, with a render-only stand, backdrop and lights.

Example:
    pixi run python scripts/tools/record_demo.py --task Wuji-Hand2-Reorient-Play-v0 \
        --checkpoint model.pt --output demo.mp4
"""

from __future__ import annotations

import argparse
import functools
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
JIG_VISUAL_USD = REPO_ROOT / "src/wuji_isaaclab/assets/objects/jig/jig_visual.usda"

# Camera, relative to the environment origin (metres).
CAMERA_EYE = (-0.388, 0.328, 0.707)
CAMERA_LOOKAT = (-0.06, 0.0, 0.52)
# Set: one floor on the stand's base plane and one back wall whose foot crosses the frame level at this height
# (fraction of the frame height from the top).
WALL_LINE_ROW = 0.26
WALL_HEIGHT_M = 5.0
FLOOR_SIZE_M = 14.0
SLAB_THICKNESS_M = 0.02
STAND_COLOR = (0.36, 0.015, 0.02)
FLOOR_COLOR = (0.15, 0.145, 0.137)
WALL_COLOR = (0.13, 0.125, 0.118)
# Lights, in the stand's frame seen from the camera: (forward, left, up).
DOME_INTENSITY = 700.0
KEY_INTENSITY = 1400.0
KEY_ANGLE_DEG = 25.0
KEY_DIRECTION = (0.4, -0.15, -1.0)
LAMP_INTENSITY = 20000.0
LAMP_RADIUS_M = 0.25
LAMP_OFFSET_M = (-0.35, 0.35, 1.2)
LAMP_COLOR = (1.0, 0.98, 0.95)
# Reorient goal and status markers: world-frame shifts that keep the scaled-down goal close above the hand.
GOAL_MARKER_SHIFT_M = (0.034, 0.029, -0.06)
STATUS_MARKER_SHIFT_M = (0.009, 0.029, -0.06)


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    from isaaclab.app import AppLauncher

    sys.path.insert(0, str(REPO_ROOT / "scripts" / "rsl_rl"))
    import cli_args

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=str, required=True, help="Name of a Play task.")
    parser.add_argument("--output", type=Path, required=True, help="Path of the mp4 to write.")
    parser.add_argument("--seconds", type=float, default=12.0, help="Length of the recording.")
    parser.add_argument("--resolution", type=int, nargs=2, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
    parser.add_argument("--goal_scale", type=float, default=0.5, help="Scale of the reorient goal marker.")
    parser.add_argument(
        "--base_pitch_deg",
        type=str,
        default="upright",
        help="Hand base pitch where the task randomizes it at reset: 'upright' (the pitch at which the stand is"
        " vertical) or a value in degrees.",
    )
    parser.add_argument(
        "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
    )
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args, hydra_args = parser.parse_known_args()
    args.headless = True
    args.enable_cameras = True
    return args, hydra_args


def _pin_base_pitch(env_cfg, choice: str) -> None:
    """Replace the reset event's base pitch range by one value, so every reset returns the hand to the stand."""
    import math

    import isaaclab.utils.math as math_utils
    import torch

    from wuji_isaaclab.assets.objects.jig_cfg import JIG_IN_MOUNT_QUAT

    events = env_cfg.events
    term = events.get("reset_robot_pose") if isinstance(events, dict) else getattr(events, "reset_robot_pose", None)
    if term is None:
        return
    pose_range = term.params["pose_range"]
    if pose_range.keys() - {"pitch"}:
        raise ValueError(f"The stand is placed once; expected only a pitch range at reset, got {sorted(pose_range)}")
    if choice == "upright":
        # The event pitches the default root pose about world Y; undo the stand's lean in that pose.
        stand_quat = math_utils.quat_mul(
            torch.tensor([env_cfg.scene.robot.init_state.rot]), torch.tensor([JIG_IN_MOUNT_QUAT])
        )
        up = math_utils.quat_apply(stand_quat, torch.tensor([[0.0, 0.0, 1.0]]))[0]
        pitch = -math.atan2(float(up[0]), float(up[2]))
    else:
        pitch = math.radians(float(choice))
    pose_range["pitch"] = (pitch, pitch)
    print(f"[INFO] Hand base pitch pinned to {math.degrees(pitch):.3f} deg")


def _matte_tags(stage) -> None:
    """Render the tag faces without a specular lobe, which washes out their colours under the lamp."""
    from pxr import Sdf, UsdShade

    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if prim.GetParent().GetName() == "TagMaterial" and shader.GetIdAttr().Get() == "UsdPreviewSurface":
            shader.GetInput("roughness").Set(1.0)
            shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)


def _hide(stage, path: str) -> None:
    """Stop rendering a prim subtree; collision does not depend on visibility."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(child).MakeInvisible()


def _visualize_scaled(visualize, shift, scale, translations, orientations=None, marker_indices=None):
    import torch

    translations = translations + torch.tensor(shift, device=translations.device)
    visualize(translations, orientations, torch.full_like(translations, scale), marker_indices)


def _scale_goal_markers(env, scale: float) -> None:
    for name in env.command_manager.active_terms:
        term = env.command_manager.get_term(name)
        if not hasattr(term, "goal_visualizer"):
            continue
        term.frame_visualizer.set_visibility(False)
        # The command term draws its markers at unit scale every step, so the scale goes in through its calls.
        for marker, shift in (
            (term.goal_visualizer, GOAL_MARKER_SHIFT_M),
            (term.status_visualizer, STATUS_MARKER_SHIFT_M),
        ):
            marker.visualize = functools.partial(_visualize_scaled, marker.visualize, shift, scale)


def _dress(env, goal_scale: float) -> None:
    """Add the stand, the set and the lights around environment 0. Nothing added here has a physics schema."""
    import isaaclab.sim as sim_utils
    import isaaclab.utils.math as math_utils
    import torch

    from wuji_isaaclab.assets.objects.jig_cfg import JIG_IN_MOUNT_POS, JIG_IN_MOUNT_QUAT

    stage = env.scene.stage
    robot = env.scene["robot"]
    device = robot.data.root_pos_w.device

    def vec(values) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=device)

    def unit(vector: torch.Tensor) -> torch.Tensor:
        return vector / torch.linalg.norm(vector)

    def quat(x_axis, y_axis, z_axis) -> tuple[float, ...]:
        return tuple(math_utils.quat_from_matrix(torch.stack((x_axis, y_axis, z_axis), dim=1)).tolist())

    def material(color, roughness: float = 0.9):
        return sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness, metallic=0.0)

    def spawn(name: str, cfg, position: torch.Tensor, orientation=None) -> None:
        cfg.func(f"/World/Demo{name}", cfg, translation=tuple(position.tolist()), orientation=orientation)

    _hide(stage, "/World/ground")
    _matte_tags(stage)
    _hide(stage, f"{env.scene.env_prim_paths[0]}/Jig")

    # The stand sits where the jig colliders are defined: at the hand's root pose after reset.
    stand_pos, stand_quat = math_utils.combine_frame_transforms(
        robot.data.root_pos_w[:1], robot.data.root_quat_w[:1], vec([JIG_IN_MOUNT_POS]), vec([JIG_IN_MOUNT_QUAT])
    )
    stand_pos, stand_quat = stand_pos[0], stand_quat[0]
    up = math_utils.matrix_from_quat(stand_quat)[:, 2]
    print(f"[INFO] Stand is {torch.rad2deg(torch.acos(up[2].clamp(-1.0, 1.0))).item():.2f} deg off vertical")
    stand_wxyz = tuple(stand_quat.tolist())
    stand_cfg = sim_utils.UsdFileCfg(usd_path=str(JIG_VISUAL_USD), visual_material=material(STAND_COLOR, 0.45))
    spawn("Stand", stand_cfg, stand_pos, stand_wxyz)

    origin = env.scene.env_origins[0]
    eye = origin + vec(CAMERA_EYE)
    lookat = origin + vec(CAMERA_LOOKAT)
    forward = unit(lookat - eye)
    right = unit(torch.linalg.cross(forward, vec((0.0, 0.0, 1.0))))
    camera_up = torch.linalg.cross(right, forward)
    width, height = env.cfg.viewer.resolution
    camera = stage.GetPrimAtPath(env.cfg.viewer.cam_prim_path)
    focal_px = camera.GetAttribute("focalLength").Get() / camera.GetAttribute("horizontalAperture").Get() * width

    def floor_point(pixel_right: torch.Tensor, pixel_up: torch.Tensor) -> torch.Tensor:
        """Where the camera ray through a pixel (offsets from the frame centre) meets the stand's base plane."""
        ray = focal_px * forward + pixel_right * right + pixel_up * camera_up
        return eye + ray * torch.dot(stand_pos - eye, up) / torch.dot(ray, up)

    floor_cfg = sim_utils.CuboidCfg(
        size=(FLOOR_SIZE_M, FLOOR_SIZE_M, SLAB_THICKNESS_M), visual_material=material(FLOOR_COLOR)
    )
    spawn("Floor", floor_cfg, stand_pos - 0.5 * SLAB_THICKNESS_M * up, stand_wxyz)

    foot_up = vec((0.5 - WALL_LINE_ROW) * height)
    left_end = floor_point(vec(-3.0 * width), foot_up)
    right_end = floor_point(vec(3.0 * width), foot_up)
    wall_y = unit(right_end - left_end)
    wall_x = torch.linalg.cross(wall_y, up)
    middle = 0.5 * (left_end + right_end)
    behind = -torch.sign(torch.dot(wall_x, eye - middle)) * wall_x
    wall_cfg = sim_utils.CuboidCfg(
        size=(SLAB_THICKNESS_M, float(torch.linalg.norm(right_end - left_end)), WALL_HEIGHT_M),
        visual_material=material(WALL_COLOR),
    )
    spawn(
        "Wall", wall_cfg, middle + 0.5 * WALL_HEIGHT_M * up + 0.5 * SLAB_THICKNESS_M * behind, quat(wall_x, wall_y, up)
    )

    forward_flat = unit(forward - torch.dot(forward, up) * up)
    left_flat = torch.linalg.cross(up, forward_flat)

    def in_view_frame(offset) -> torch.Tensor:
        return offset[0] * forward_flat + offset[1] * left_flat + offset[2] * up

    dome_cfg = sim_utils.DomeLightCfg(intensity=DOME_INTENSITY)
    dome_cfg.func("/World/DemoDome", dome_cfg)
    # A distant light shines along its local -Z.
    key_z = -unit(in_view_frame(KEY_DIRECTION))
    key_x = unit(torch.linalg.cross(up, key_z))
    key_cfg = sim_utils.DistantLightCfg(intensity=KEY_INTENSITY, angle=KEY_ANGLE_DEG)
    spawn("Key", key_cfg, stand_pos, quat(key_x, torch.linalg.cross(key_z, key_x), key_z))
    lamp_cfg = sim_utils.SphereLightCfg(intensity=LAMP_INTENSITY, radius=LAMP_RADIUS_M, color=LAMP_COLOR)
    under_lookat = lookat - torch.dot(lookat - stand_pos, up) * up
    spawn("Lamp", lamp_cfg, under_lookat + in_view_frame(LAMP_OFFSET_M))

    if goal_scale != 1.0:
        _scale_goal_markers(env, goal_scale)


def _record(args: argparse.Namespace) -> None:
    import cli_args
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab.utils.assets import retrieve_file_path
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import get_checkpoint_path
    from isaaclab_tasks.utils.hydra import hydra_task_config

    import wuji_isaaclab.tasks  # noqa: F401
    from wuji_isaaclab.assets.play_view import PLAY_LIGHT_NAMES
    from wuji_isaaclab.rl.runner import WujiOnPolicyRunner

    @hydra_task_config(args.task, args.agent)
    def run(env_cfg, agent_cfg) -> None:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args)
        env_cfg.scene.num_envs = 1
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
        env_cfg.viewer.eye = CAMERA_EYE
        env_cfg.viewer.lookat = CAMERA_LOOKAT
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.resolution = tuple(args.resolution)
        # The recording brings its own lights.
        for name in PLAY_LIGHT_NAMES:
            vars(env_cfg.scene).pop(name, None)
        _pin_base_pitch(env_cfg, args.base_pitch_deg)

        if args.checkpoint:
            resume_path = retrieve_file_path(args.checkpoint)
        else:
            log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        env_cfg.log_dir = os.path.dirname(resume_path)

        env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
        base_env = env.unwrapped
        steps = round(args.seconds / base_env.step_dt)
        with tempfile.TemporaryDirectory() as video_dir:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=video_dir,
                name_prefix="demo",
                step_trigger=lambda step: step == 0,
                video_length=steps,
                disable_logger=True,
            )
            # The wrapper resets the environment; the stand goes at the root pose the hand has after that reset.
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            _dress(base_env, args.goal_scale)
            runner = WujiOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=base_env.device)

            obs = env.get_observations()
            for _ in range(steps):
                with torch.inference_mode():
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
            env.close()

            args.output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(os.path.join(video_dir, "demo-step-0.mp4"), args.output)
        print(f"[INFO] Wrote {args.output} ({steps} steps at {1.0 / base_env.step_dt:.0f} fps)")

    run()


def main() -> None:
    from isaaclab.app import AppLauncher

    from wuji_isaaclab.rl.distributed import validate_single_process_play

    args, hydra_args = _parse_args()
    validate_single_process_play()
    # Hydra reads the remaining arguments (config overrides such as env.commands.motion.clips_root=...).
    sys.argv = [sys.argv[0], *hydra_args]
    simulation_app = AppLauncher(args).app
    _record(args)
    simulation_app.close()


if __name__ == "__main__":
    main()
