#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
SHA="$(git -C "$ROOT" rev-parse HEAD)"
TAG="${1:-localhost/wuji-isaaclab:hand2-${SHA:0:7}-$(date +%Y%m%d)}"
RUN_DIR="$(mktemp -d -t wuji-isaaclab-hand2-image-"$(date +%Y%m%d)"-XXXXXXXX)"
printf 'BUILD_DIRECTORY %s\n' "$RUN_DIR"
if podman image exists "$TAG"; then
    printf 'Refusing to replace existing image %s\n' "$TAG" >&2
    exit 1
fi

git -C "$ROOT" bundle create "$RUN_DIR/source.bundle" HEAD
git -C "$ROOT" bundle verify "$RUN_DIR/source.bundle"
git -C "$ROOT" cat-file -e "${SHA}^{commit}"
SECONDS=0
set +e
podman build --format docker --memory 8g --memory-swap 8g \
    --volume "$RUN_DIR/source.bundle:/build-inputs/source.bundle:ro" \
    --file "$ROOT/docker/Containerfile" --build-arg "MAIN_SHA=$SHA" \
    --tag "$TAG" "$ROOT/docker" 2>&1 | tee "$RUN_DIR/build.log"
rc=${PIPESTATUS[0]}
set -e
printf 'BUILD_SECONDS %s\nBUILD_RC %s\n' "$SECONDS" "$rc" | tee -a "$RUN_DIR/build.log"
if [[ "$rc" == 0 ]]; then
    podman image inspect "$TAG" --format 'ID={{.Id}} Size={{.Size}}'
fi
exit "$rc"
