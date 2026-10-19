# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Package containing task implementations; importing it under Kit registers every task sub-package with gymnasium.

Without Kit the sub-packages are not registered, but the package
stays importable so stdlib-only modules below it (``...config.wuji_hand2.hand2_constants``) can be used.
"""

_KIT_MODULE_PREFIXES = ("isaaclab", "isaacsim", "omni")

try:
    from isaaclab_tasks.utils import import_packages
except ModuleNotFoundError as exc:
    # Only the Kit stack itself may be absent; any other missing module is a real error.
    if not (exc.name or "").startswith(_KIT_MODULE_PREFIXES):
        raise
    import_packages = None

if import_packages is not None:
    # Same convention as isaaclab_tasks: .mdp holds MDP terms, not gym registrations, so the package walk skips it.
    _BLACKLIST_PKGS = [".mdp"]
    import_packages(__name__, _BLACKLIST_PKGS)
