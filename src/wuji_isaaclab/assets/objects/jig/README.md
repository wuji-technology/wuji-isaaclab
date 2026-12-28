# jig.usda

Wrist jig of the pen-spin bench as three static convex colliders (`base`, `neck`, `head`) in the jig frame, the
convex hulls of three slabs of the wuji-mjlab jig mesh (`jig_table.STL`). `assets/objects/jig_cfg.py` places it under the
pen-spin hand. It collides with the pen and the fingers; its contacts with the hand's mount and wrist, which it
overlaps, are filtered by the `jig_hand_base_filter` event.

# jig_visual.usda

The same jig as a render-only triangle mesh in the jig frame, converted from the wuji-mjlab jig mesh
(`jig_table.STL`). It has no physics schemas. `scripts/tools/record_demo.py` shows it in place of the colliders.
