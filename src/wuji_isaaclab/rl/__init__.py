# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""RSL-RL integration.

Kept free of eager imports: ``rsl_rl_cfg`` needs Isaac Lab's ``configclass`` (importable only after
``AppLauncher`` has started Kit) while ``runner`` must stay usable without Kit, so callers import the
submodules directly (``wuji_isaaclab.rl.rsl_rl_cfg`` / ``wuji_isaaclab.rl.runner``).
"""
