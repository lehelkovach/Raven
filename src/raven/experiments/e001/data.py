"""Observations for E001, drawn from seeded worlds.

Seed ranges for the sender, the recipient, the validator and the test set are
disjoint, so no world is ever shared between roles or between training and test.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from raven.protocol import Box, ObservationMeta
from raven.world import World, WorldConfig

CAMERA = "cam"
SEEDS_PER_ROLE = 20_000
ROLE_OFFSETS = {
    "sender_train": 0,
    "recipient_train": 1,
    "validator_train": 2,
    "validation": 3,
    "test": 4,
}


def first_seed(run_seed: int, role: str) -> int:
    return run_seed * SEEDS_PER_ROLE * len(ROLE_OFFSETS) + ROLE_OFFSETS[role] * SEEDS_PER_ROLE


def split_categories(
    categories: tuple[str, ...], run_seed: int, known: int, distractors: int
) -> dict[str, tuple[str, ...]]:
    """Which shapes are known, novel and never taught, rotated by run seed."""
    order = [categories[i] for i in np.random.default_rng(run_seed).permutation(len(categories))]
    return {
        "known": tuple(order[:known]),
        "novel": (order[known],),
        "distractors": tuple(order[known + 1 : known + 1 + distractors]),
    }


@dataclass(frozen=True)
class Example:
    world_seed: int
    region: int
    category: str  # ground truth: only supervision and evaluation code may read it
    box: Box
    image: np.ndarray
    meta: ObservationMeta


def _world(image_size: int, objects: int, pool: tuple[str, ...]) -> World:
    return World(
        WorldConfig(image_size=image_size, objects=objects, categories=pool, agent_ids=(CAMERA,))
    )


def collect_scenes(
    image_size: int, objects: int, pool: tuple[str, ...], start: int, scenes: int
) -> list[Example]:
    """Every visible region of ``scenes`` consecutive worlds."""
    world = _world(image_size, objects, pool)
    out: list[Example] = []
    try:
        for seed in range(start, start + scenes):
            obs = world.reset(seed)[CAMERA]
            truth = world.truth()
            for region, (box, index) in enumerate(
                zip(obs.meta.regions, truth.visible[CAMERA], strict=True)
            ):
                out.append(
                    Example(seed, region, truth.objects[index].category, box, obs.image, obs.meta)
                )
    finally:
        world.close()
    return out


def collect_budget(
    image_size: int,
    objects: int,
    pool: tuple[str, ...],
    start: int,
    budget: dict[str, int],
    max_scenes: int = SEEDS_PER_ROLE,
) -> list[Example]:
    """The first ``budget[c]`` examples of each category, in world order."""
    world = _world(image_size, objects, pool)
    remaining = dict(budget)
    out: list[Example] = []
    try:
        for seed in range(start, start + max_scenes):
            if not any(remaining.values()):
                break
            obs = world.reset(seed)[CAMERA]
            truth = world.truth()
            for region, (box, index) in enumerate(
                zip(obs.meta.regions, truth.visible[CAMERA], strict=True)
            ):
                category = truth.objects[index].category
                if remaining.get(category, 0) > 0:
                    remaining[category] -= 1
                    out.append(Example(seed, region, category, box, obs.image, obs.meta))
        else:
            raise RuntimeError("budget could not be filled within the role's seed range")
    finally:
        world.close()
    return out


def teaching_order(examples: list[Example]) -> list[Example]:
    """Round-robin over categories so no class is taught in one block."""
    by_category: dict[str, list[Example]] = {}
    for example in examples:
        by_category.setdefault(example.category, []).append(example)
    out: list[Example] = []
    for i in range(max(len(v) for v in by_category.values())):
        for category in sorted(by_category):
            if i < len(by_category[category]):
                out.append(by_category[category][i])
    return out


def crop_png(example: Example, margin: int) -> tuple[bytes, Box]:
    """The region with a margin, as PNG bytes, and the region's box inside that crop."""
    height, width = example.image.shape[:2]
    x0, y0 = max(0, example.box.x0 - margin), max(0, example.box.y0 - margin)
    x1, y1 = min(width, example.box.x1 + margin), min(height, example.box.y1 + margin)
    buffer = io.BytesIO()
    Image.fromarray(example.image[y0:y1, x0:x1]).save(buffer, format="PNG", optimize=True)
    inner = Box(
        x0=example.box.x0 - x0,
        y0=example.box.y0 - y0,
        x1=example.box.x1 - x0,
        y1=example.box.y1 - y0,
    )
    return buffer.getvalue(), inner


def read_png(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
