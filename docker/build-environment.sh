#!/usr/bin/env bash
set -euo pipefail

MAIN_SHA="$1"
SOURCE_BUNDLE=/build-inputs/source.bundle

[[ -f "${SOURCE_BUNDLE}" ]]
git clone --no-checkout "${SOURCE_BUNDLE}" /app
git -C /app checkout --detach "${MAIN_SHA}"
test "$(git -C /app rev-parse HEAD)" = "${MAIN_SHA}"
git -C /app submodule update --init --recursive

cd /app
printf '\n== PIXI INSTALL default %s ==\n' "${MAIN_SHA}"
pixi install --locked -v

test -x /app/.pixi/envs/default/bin/python
