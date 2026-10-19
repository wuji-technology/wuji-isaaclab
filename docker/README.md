# Container image

`docker/build-image.sh` builds an image of the current committed revision with Podman:

    bash docker/build-image.sh [IMAGE_TAG]

The script bundles `HEAD`, clones it inside the build, initializes the pinned `third_party/wuji-description`
submodule and runs `pixi install --locked`. Uncommitted changes are not included. The default tag is
`localhost/wuji-isaaclab:hand2-<short-sha>-<yyyymmdd>`; an existing tag is never overwritten.

`prune-cache.py` runs at the end of the build and removes the package caches under `/root/.cache` (keeping
pixi's uv cache) to shrink the image.

Run the image with the NVIDIA container runtime and expose all GPU capabilities (Isaac Sim needs graphics
and compute). Training writes to `/app/logs`; mount a host directory there so checkpoints and TensorBoard logs
outlive the `--rm` container, for example:

    mkdir -p logs
    podman run --rm -it --device nvidia.com/gpu=all -v "$PWD/logs:/app/logs" localhost/wuji-isaaclab:<tag> \
        .pixi/envs/default/bin/python scripts/rsl_rl/train.py --task Wuji-Hand2-Reorient-v0 --headless
