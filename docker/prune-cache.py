# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

import shutil
from pathlib import Path

cache = Path("/root/.cache")
rattler = cache / "rattler"
rattler_cache = rattler / "cache"
if rattler_cache.exists():
    for child in rattler_cache.iterdir():
        if child.name != "uv-cache":
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
if cache.exists():
    for child in cache.iterdir():
        if child.name != "rattler":
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
