# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

_KIT_MODULE_PREFIXES = ("isaaclab", "isaacsim", "omni")

try:
    from isaaclab.envs.mdp import *  # noqa: F401, F403
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith(_KIT_MODULE_PREFIXES):
        raise
else:
    from .actions import *  # noqa: F401, F403
    from .commands import *  # noqa: F401, F403
    from .curriculums import *  # noqa: F401, F403
    from .events import *  # noqa: F401, F403
    from .metrics import *  # noqa: F401, F403
    from .observations import *  # noqa: F401, F403
    from .rewards import *  # noqa: F401, F403
    from .runtime_state import *  # noqa: F401, F403
    from .terminations import *  # noqa: F401, F403
