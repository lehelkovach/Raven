"""Stage 1: seeded headless 3D world with two camera agents."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pybullet")

from raven.world import Action, World, WorldConfig  # noqa: E402

CFG = WorldConfig(image_size=96, objects=4)


def digest(frames) -> str:
    h = hashlib.sha256()
    for frame in frames:
        h.update(frame.tobytes())
    return h.hexdigest()


def rollout(seed: int, steps: int = 3) -> str:
    world = World(CFG)
    try:
        observations = world.reset(seed)
        frames = [o.image for o in observations.values()]
        for step in range(steps):
            actions = {
                agent: Action(forward=0.05, turn=0.2 if step % 2 else -0.1)
                for agent in world.agent_ids
            }
            frames += [o.image for o in world.step(actions).values()]
        return digest(frames)
    finally:
        world.close()


def test_two_agents_get_rgb_observations():
    world = World(CFG)
    try:
        observations = world.reset(7)
        assert set(observations) == {"agent-a", "agent-b"}
        for agent_id, obs in observations.items():
            assert obs.image.shape == (96, 96, 3) and obs.image.dtype == np.uint8
            assert obs.meta.agent_id == agent_id
            assert obs.meta.observation_schema == "rgb-v1"
            assert obs.meta.image_sha256 == hashlib.sha256(obs.image.tobytes()).hexdigest()
            assert obs.image.std() > 1.0  # not a blank frame
        a, b = observations["agent-a"], observations["agent-b"]
        assert a.meta.image_sha256 != b.meta.image_sha256  # different viewpoints
    finally:
        world.close()


def test_same_seed_reproduces_and_seeds_differ():
    assert rollout(11) == rollout(11)
    assert rollout(11) != rollout(12)


def test_reset_is_independent_of_history():
    world = World(CFG)
    try:
        world.reset(3)
        world.step({a: Action(forward=0.2, turn=1.0) for a in world.agent_ids})
        again = digest(o.image for o in world.reset(5).values())
    finally:
        world.close()
    fresh = World(CFG)
    try:
        assert again == digest(o.image for o in fresh.reset(5).values())
    finally:
        fresh.close()


def test_determinism_across_processes():
    code = (
        "import hashlib\n"
        "from raven.world import Action, World, WorldConfig\n"
        "w = World(WorldConfig(image_size=96, objects=4)); o = w.reset(21)\n"
        "h = hashlib.sha256()\n"
        "[h.update(x.image.tobytes()) for x in o.values()]\n"
        "o = w.step({a: Action(forward=0.05, turn=0.2) for a in w.agent_ids})\n"
        "[h.update(x.image.tobytes()) for x in o.values()]\n"
        "print(h.hexdigest())"
    )
    runs = [
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        for _ in range(2)
    ]
    assert runs[0].stdout.strip() == runs[1].stdout.strip() != ""


def test_stepping_moves_the_agent():
    world = World(CFG)
    try:
        before = world.reset(4)["agent-a"]
        after = world.step({"agent-a": Action(forward=0.0, turn=0.6), "agent-b": Action()})[
            "agent-a"
        ]
        assert after.meta.step == before.meta.step + 1
        assert after.meta.image_sha256 != before.meta.image_sha256
        assert after.meta.timestamp_s > before.meta.timestamp_s
    finally:
        world.close()


def test_observations_carry_regions_but_no_labels():
    world = World(CFG)
    try:
        observations = world.reset(9)
        dumped = json.dumps([o.meta.model_dump(mode="json") for o in observations.values()])
        truth = world.truth()
        assert truth.objects, "the evaluator can see what is in the scene"
        for obj in truth.objects:
            assert obj.category not in dumped
        assert any(o.meta.regions for o in observations.values())
        # Regions and the evaluator's truth line up one to one, in the same order.
        for agent_id, obs in observations.items():
            assert len(truth.visible[agent_id]) == len(obs.meta.regions)
    finally:
        world.close()


def test_scene_content_is_controlled_by_the_spec():
    world = World(WorldConfig(image_size=96, objects=3, categories=("cube", "sphere")))
    try:
        world.reset(2)
        assert {o.category for o in world.truth().objects} <= {"cube", "sphere"}
        assert len(world.truth().objects) == 3
    finally:
        world.close()
