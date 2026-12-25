# pen.usda

Hand-written USD of the 250 mm tagged pen: one rigid body (`PhysicsRigidBodyAPI`) with three colliders, a capsule
shaft along X and the two 18 x 18 x 36 mm tag heads at x = +-107 mm, and its physics material (friction 0.3,
combine mode max) bound inside the file. Mass (30 g) and principal inertia (uniform density over the colliders) are
authored explicitly; `assets/objects/pen_cfg.py` spawns it, and the pen-spin task's dimension and mass randomization
rewrites the inertia per environment at startup.

`A_bottom_tags` and `A_top_tags` are visual-only meshes, one quad per end-block face 0.1 mm outside it, textured from
`textures/pen_tags.png`: the wuji-mjlab `aruco_pen250` tag images baked into one atlas, each tile oriented as the face
is seen from outside. They carry no collider and do not change the pen's mass or inertia.
