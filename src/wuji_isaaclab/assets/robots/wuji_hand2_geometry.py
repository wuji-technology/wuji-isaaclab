# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Contact slots (per-body physics-material bindings) of the WUJI Hand 2 collision geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_BODY_USD_NAMES, HAND_COLLIDER_BODIES, WUJI_HAND2_USD_PATH

__all__ = ["CONTACT_GROUPS", "HAND2_GEOMETRY", "ContactSlot", "HandGeometry"]

CONTACT_GROUPS: tuple[str, ...] = ("cover", "pad", "skeleton")


class ContactSlot(NamedTuple):
    path: str
    """Binding prim path relative to the asset root."""
    body: str
    """Task name of the rigid body carrying the collider."""
    group: int
    """Index into ``CONTACT_GROUPS``."""


@dataclass(frozen=True)
class HandGeometry:
    usd_path: str
    collider_bodies: tuple[str, ...]
    """Task names of the bodies carrying colliders, in cube contact sensor filter order."""
    slots: tuple[ContactSlot, ...]

    @property
    def slot_paths(self) -> tuple[str, ...]:
        return tuple(slot.path for slot in self.slots)

    @property
    def slot_groups(self) -> tuple[int, ...]:
        return tuple(slot.group for slot in self.slots)

    def link_slots(self) -> dict[str, tuple[int, ...]]:
        """Slot indices of every USD link name in PhysX shape order (USD child order within a link)."""
        by_link: dict[str, list[int]] = {}
        for index, slot in enumerate(self.slots):
            by_link.setdefault(HAND2_BODY_USD_NAMES[slot.body], []).append(index)
        return {link: tuple(indices) for link, indices in by_link.items()}


def _group_of_usd_body(usd_name: str) -> int:
    if usd_name.endswith("_cover"):
        return CONTACT_GROUPS.index("cover")
    if usd_name.endswith("_tip_sensor_frame"):
        return CONTACT_GROUPS.index("pad")
    return CONTACT_GROUPS.index("skeleton")


HAND2_GEOMETRY = HandGeometry(
    usd_path=WUJI_HAND2_USD_PATH,
    collider_bodies=HAND_COLLIDER_BODIES,
    slots=tuple(
        ContactSlot(HAND2_BODY_USD_NAMES[body], body, _group_of_usd_body(HAND2_BODY_USD_NAMES[body]))
        for body in HAND_COLLIDER_BODIES
    ),
)
