# pen_spin data

```
data/
├── recipe/<group>.json       # clip selection per motion group (schema wuji_pen_spin_recipe:1), tracked
└── rawdata/clips/<group>/    # reference trajectories, not tracked (*.npz is ignored)
    ├── index.json            # schema wuji_pen_spin_clips:1: frame_dt = 0.02 s and the sha256 of every clip
    └── clip_NNN.npz          # reference_qpos (T, 20), wrist_pose_w (T, 7), object_pose_w (T, 7), link_pos_w (T, 21, 3)
```

The clips are in the [release asset bundle](../../../../../README.md#release-assets)
(`pen_spin/data/rawdata/clips/`, five groups, 40 clips; the same files as in the wuji-mjlab asset bundle). Copy
that directory here or point
`env.commands.motion.clips_root` at it. `tooling/recipe.py` resolves the groups a recipe selects through
`tooling/clip_store.py`, which verifies the sha256 of every clip against `index.json`.
