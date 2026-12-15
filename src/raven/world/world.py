"""PyBullet rendering of a scene for camera-equipped mobile agents.

Headless (DIRECT mode, software renderer), CPU only. A world owns one physics client,
so several worlds can live in one process and each agent process can own its own.

Ground-truth categories never appear in an observation. Observations carry anonymous
regions ("there is a thing here"); the evaluator reads ``World.truth()`` separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pybullet as pb

from raven.protocol import Box, ObservationMeta, sha256_hex
from raven.world.scene import (
    CATEGORIES,
    AgentPose,
    SceneObject,
    SceneSpec,
    parts,
    sample_scene,
)

OBSERVATION_SCHEMA = "rgb-v1"
_DT = 0.1
_CAMERA_HEIGHT = 0.5
_LOOK_AHEAD = 1.4
_LOOK_HEIGHT = 0.08


@dataclass(frozen=True)
class WorldConfig:
    image_size: int = 256
    objects: int = 4
    categories: tuple[str, ...] = CATEGORIES
    agent_ids: tuple[str, ...] = ("agent-a", "agent-b")
    fov_degrees: float = 50.0
    min_region_pixels_fraction: float = 0.004
    world_prefix: str = "world"


@dataclass(frozen=True)
class Action:
    """Kinematic move: turn (radians), then drive forward (metres)."""

    forward: float = 0.0
    turn: float = 0.0


@dataclass(frozen=True)
class Observation:
    meta: ObservationMeta
    image: np.ndarray  # H x W x 3, uint8, RGB


@dataclass(frozen=True)
class Truth:
    """For the evaluator and the budgeted supervision channel only."""

    world_id: str
    objects: tuple[SceneObject, ...]
    # agent id -> object index of each region in that agent's last observation, in order
    visible: dict[str, tuple[int, ...]] = field(default_factory=dict)


class World:
    def __init__(self, config: WorldConfig | None = None) -> None:
        self.config = config or WorldConfig()
        self._client = pb.connect(pb.DIRECT)
        self._spec: SceneSpec | None = None
        self._poses: dict[str, AgentPose] = {}
        self._bodies: dict[int, int] = {}
        self._step = 0
        self._visible: dict[str, tuple[int, ...]] = {}

    @property
    def agent_ids(self) -> tuple[str, ...]:
        return self.config.agent_ids

    @property
    def world_id(self) -> str:
        if self._spec is None:
            raise RuntimeError("reset the world first")
        return f"{self.config.world_prefix}-{self._spec.seed}"

    def close(self) -> None:
        if self._client is not None and pb.isConnected(self._client):
            pb.disconnect(self._client)
        self._client = None

    # ----- lifecycle ----------------------------------------------------------------
    def reset(self, seed: int) -> dict[str, Observation]:
        spec = sample_scene(
            seed,
            objects=self.config.objects,
            categories=self.config.categories,
            agent_ids=self.config.agent_ids,
        )
        return self.load(spec)

    def load(self, spec: SceneSpec) -> dict[str, Observation]:
        """Build exactly this scene (used when a scene is specified, not sampled)."""
        c = self._client
        pb.resetSimulation(physicsClientId=c)
        pb.setTimeStep(_DT, physicsClientId=c)
        floor = pb.createVisualShape(
            pb.GEOM_BOX,
            halfExtents=[4, 4, 0.01],
            rgbaColor=[*spec.floor_rgb, 1],
            physicsClientId=c,
        )
        pb.createMultiBody(0, -1, floor, [0, 0, -0.01], physicsClientId=c)
        self._bodies = {}
        for obj in spec.objects:
            self._bodies[self._spawn(obj)] = obj.index
        self._spec = spec
        self._poses = dict(spec.agents)
        self._step = 0
        return self._observe_all()

    def step(self, actions: dict[str, Action]) -> dict[str, Observation]:
        if self._spec is None:
            raise RuntimeError("reset the world first")
        for agent_id in self.agent_ids:
            action = actions.get(agent_id, Action())
            pose = self._poses[agent_id]
            yaw = pose.yaw + action.turn
            self._poses[agent_id] = AgentPose(
                pose.x + action.forward * math.cos(yaw),
                pose.y + action.forward * math.sin(yaw),
                yaw,
            )
        pb.stepSimulation(physicsClientId=self._client)
        self._step += 1
        return self._observe_all()

    def truth(self) -> Truth:
        if self._spec is None:
            raise RuntimeError("reset the world first")
        return Truth(self.world_id, self._spec.objects, dict(self._visible))

    # ----- internals ----------------------------------------------------------------
    def _spawn(self, obj: SceneObject) -> int:
        c = self._client
        s = obj.scale
        types, half, radii, lengths, offsets = [], [], [], [], []
        lowest = 0.0
        for primitive, size, offset in parts(obj.category):
            position = [offset[0] * s, offset[1] * s, offset[2] * s]
            if primitive == "sphere":
                types.append(pb.GEOM_SPHERE)
                half.append([0, 0, 0])
                radii.append(size[0] * s)
                lengths.append(0)
                bottom = position[2] - size[0] * s
            elif primitive == "cylinder":
                types.append(pb.GEOM_CYLINDER)
                half.append([0, 0, 0])
                radii.append(size[0] * s)
                lengths.append(size[1] * s)
                bottom = position[2] - size[1] * s / 2
            else:
                types.append(pb.GEOM_BOX)
                half.append([size[0] * s, size[1] * s, size[2] * s])
                radii.append(0)
                lengths.append(0)
                bottom = position[2] - size[2] * s
            offsets.append(position)
            lowest = min(lowest, bottom)
        visual = pb.createVisualShapeArray(
            shapeTypes=types,
            halfExtents=half,
            radii=radii,
            lengths=lengths,
            rgbaColors=[[*obj.rgb, 1]] * len(types),
            visualFramePositions=offsets,
            physicsClientId=c,
        )
        return pb.createMultiBody(
            0,
            -1,
            visual,
            [obj.x, obj.y, -lowest],
            pb.getQuaternionFromEuler([0, 0, obj.yaw]),
            physicsClientId=c,
        )

    def _observe_all(self) -> dict[str, Observation]:
        return {agent_id: self._observe(agent_id) for agent_id in self.agent_ids}

    def _observe(self, agent_id: str) -> Observation:
        assert self._spec is not None
        size = self.config.image_size
        pose = self._poses[agent_id]
        eye = [pose.x, pose.y, _CAMERA_HEIGHT]
        target = [
            pose.x + _LOOK_AHEAD * math.cos(pose.yaw),
            pose.y + _LOOK_AHEAD * math.sin(pose.yaw),
            _LOOK_HEIGHT,
        ]
        view = pb.computeViewMatrix(eye, target, [0, 0, 1])
        projection = pb.computeProjectionMatrixFOV(self.config.fov_degrees, 1.0, 0.05, 12.0)
        _, _, rgba, _, segmentation = pb.getCameraImage(
            size,
            size,
            view,
            projection,
            lightDirection=list(self._spec.light),
            shadow=1,
            renderer=pb.ER_TINY_RENDERER,
            physicsClientId=self._client,
        )
        image = np.ascontiguousarray(
            np.asarray(rgba, dtype=np.uint8).reshape(size, size, 4)[..., :3]
        )
        mask = np.asarray(segmentation).reshape(size, size)
        regions: list[Box] = []
        visible: list[int] = []
        minimum = self.config.min_region_pixels_fraction * size * size
        for body, index in sorted(self._bodies.items()):
            ys, xs = np.nonzero(mask == body)
            if len(xs) < minimum:
                continue
            regions.append(
                Box(x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()) + 1, y1=int(ys.max()) + 1)
            )
            visible.append(index)
        self._visible[agent_id] = tuple(visible)
        meta = ObservationMeta(
            observation_schema=OBSERVATION_SCHEMA,
            agent_id=agent_id,
            world_id=self.world_id,
            step=self._step,
            timestamp_s=round(self._step * _DT, 6),
            frame="world",
            height=size,
            width=size,
            channels=3,
            image_sha256=sha256_hex(image.tobytes()),
            regions=tuple(regions),
        )
        return Observation(meta=meta, image=image)
