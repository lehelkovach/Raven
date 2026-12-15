"""What is in a scene: pure data sampled from a seed, no simulator involved.

Shape is what defines a category. Colour, size, pose, floor and light are sampled
independently of it, so nothing but shape predicts the category.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Each category is a list of primitive parts: (primitive, size multipliers, offset).
# Sizes and offsets are in units of the object's scale.
_PARTS: dict[str, list[tuple[str, tuple[float, ...], tuple[float, float, float]]]] = {
    "sphere": [("sphere", (1.0,), (0, 0, 0))],
    "cube": [("box", (1.0, 1.0, 1.0), (0, 0, 0))],
    "cylinder": [("cylinder", (0.8, 2.2), (0, 0, 0))],
    "slab": [("box", (1.5, 1.5, 0.3), (0, 0, -0.7))],
    "dumbbell": [
        ("sphere", (0.6,), (-1.0, 0, -0.4)),
        ("sphere", (0.6,), (1.0, 0, -0.4)),
        ("box", (1.0, 0.2, 0.2), (0, 0, -0.4)),
    ],
    "tee": [
        ("box", (1.4, 0.35, 0.35), (0, 0, 0.65)),
        ("box", (0.35, 0.35, 1.0), (0, 0, 0)),
    ],
    "ell": [
        ("box", (0.35, 0.35, 1.0), (0, 0, 0)),
        ("box", (1.0, 0.35, 0.35), (0.8, 0, -0.65)),
    ],
    "arch": [
        ("box", (0.3, 0.4, 1.0), (-1.0, 0, 0)),
        ("box", (0.3, 0.4, 1.0), (1.0, 0, 0)),
        ("box", (1.3, 0.4, 0.3), (0, 0, 0.7)),
    ],
    "cross": [
        ("box", (1.3, 0.3, 0.3), (0, 0, -0.7)),
        ("box", (0.3, 1.3, 0.3), (0, 0, -0.7)),
    ],
    "post": [("box", (0.3, 0.3, 1.6), (0, 0, 0.6))],
}
CATEGORIES: tuple[str, ...] = tuple(_PARTS)


def parts(category: str):
    return _PARTS[category]


@dataclass(frozen=True)
class SceneObject:
    index: int
    category: str
    scale: float
    rgb: tuple[float, float, float]
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class AgentPose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class SceneSpec:
    seed: int
    floor_rgb: tuple[float, float, float]
    light: tuple[float, float, float]
    objects: tuple[SceneObject, ...]
    agents: tuple[tuple[str, AgentPose], ...]


def sample_scene(
    seed: int,
    *,
    objects: int,
    categories: tuple[str, ...] = CATEGORIES,
    agent_ids: tuple[str, ...] = ("agent-a", "agent-b"),
    spread: float = 0.55,
    min_gap: float = 0.36,
    camera_distance: tuple[float, float] = (1.3, 1.7),
) -> SceneSpec:
    unknown = set(categories) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown categories: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    floor = tuple(float(v) for v in rng.uniform(0.45, 0.9, 3))
    light = (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)), 1.0)
    placed: list[SceneObject] = []
    attempts = 0
    while len(placed) < objects:
        attempts += 1
        if attempts > 10_000:
            raise ValueError("cannot place that many objects without overlap")
        radius = spread * math.sqrt(float(rng.uniform(0, 1)))
        angle = float(rng.uniform(0, 2 * math.pi))
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        if any(math.hypot(x - o.x, y - o.y) < min_gap for o in placed):
            continue
        placed.append(
            SceneObject(
                index=len(placed),
                category=str(categories[int(rng.integers(len(categories)))]),
                scale=float(rng.uniform(0.07, 0.11)),
                rgb=tuple(float(v) for v in rng.uniform(0.05, 1.0, 3)),
                x=x,
                y=y,
                yaw=float(rng.uniform(0, 2 * math.pi)),
            )
        )
    agents = []
    for agent_id in agent_ids:
        azimuth = float(rng.uniform(0, 2 * math.pi))
        distance = float(rng.uniform(*camera_distance))
        ax, ay = distance * math.cos(azimuth), distance * math.sin(azimuth)
        yaw = math.atan2(-ay, -ax) + float(rng.uniform(-0.08, 0.08))
        agents.append((agent_id, AgentPose(ax, ay, yaw)))
    return SceneSpec(seed, floor, light, tuple(placed), tuple(agents))
