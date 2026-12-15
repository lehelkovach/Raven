"""Two agents exchanging a concept through the hive (FAKE perception and memory)."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from raven.adapters.fake_memory import FakeMemoryIndex
from raven.agent import Agent
from raven.hive.app import create_app
from raven.hive.client import HiveClient
from raven.hive.registry import Credential, Registry, Role
from raven.hive.validator import Validator, Verdict
from raven.perception.fake import FakeBackend
from raven.protocol import Box

TOKENS = {
    "tok-a": Credential("agent-a", "tenant-1", Role.AGENT),
    "tok-b": Credential("agent-b", "tenant-1", Role.AGENT),
    "tok-c": Credential("agent-c", "tenant-1", Role.AGENT),
    "tok-v": Credential("validator-1", "tenant-1", Role.VALIDATOR),
}
BOX = Box(x0=4, y0=4, x1=40, y1=40)


def image(kind: int, jitter: int = 0) -> np.ndarray:
    base = np.random.default_rng(kind).integers(0, 255, size=(8, 8, 3))
    img = np.kron(base, np.ones((6, 6, 1))).astype(np.int64)
    img += np.random.default_rng(1000 + jitter).integers(-6, 6, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def vectors(backend, kind, n):
    return np.stack([backend.encode(image(kind, i), BOX) for i in range(n)])


@pytest.fixture
def http(tmp_path):
    registry = Registry(tmp_path / "hive.sqlite", tmp_path / "payloads")
    with TestClient(create_app(registry, TOKENS, FakeMemoryIndex())) as client:
        yield client


def agent(http, tmp_path, name, token, version="1"):
    made = Agent(
        name, "tenant-1", FakeBackend(version=version), HiveClient(http, token), tmp_path / name
    )
    assert made.register()
    return made


def validator(http, passed=True):
    return Validator(HiveClient(http, "tok-v"), "suite-1", lambda env, payload: Verdict(passed, {}))


def knows_dax(who) -> bool:
    return who.backend.classify(who.backend.encode(image(1, 77), BOX)).label == "dax"


def learn_and_propose(a):
    a.backend.teach("dax", vectors(a.backend, 1, 5))
    return a.propose_concept("dax", concept_id="concept:dax", evidence_count=5, run_id="run-1")


def test_concept_travels_from_a_to_b_only_after_validation(http, tmp_path):
    a, b = agent(http, tmp_path, "agent-a", "tok-a"), agent(http, tmp_path, "agent-b", "tok-b")
    envelope = learn_and_propose(a)
    assert a.flush() == {"sent": 1, "refused": 0, "waiting": 0}
    assert b.sync() == [] and not knows_dax(b)
    assert validator(http).run_once()[0]["status"] == "approved"
    done = b.sync()
    assert done == [
        {"artifact_id": envelope.artifact_id, "status": "approved", "action": "activated"}
    ]
    assert knows_dax(b)
    assert b.sync() == []


def test_rejected_candidates_never_reach_other_agents(http, tmp_path):
    a, b = agent(http, tmp_path, "agent-a", "tok-a"), agent(http, tmp_path, "agent-b", "tok-b")
    learn_and_propose(a)
    a.flush()
    assert validator(http, passed=False).run_once()[0]["status"] == "rejected"
    assert b.sync() == [] and not knows_dax(b)


def test_incompatible_agents_are_not_offered_the_artifact(http, tmp_path):
    a = agent(http, tmp_path, "agent-a", "tok-a")
    c = agent(http, tmp_path, "agent-c", "tok-c", version="2")
    envelope = learn_and_propose(a)
    a.flush()
    validator(http).run_once()
    assert c.sync() == []
    assert c.fetch_and_import(envelope.artifact_id).startswith("rejected")
    assert c.active() == {}


def test_revocation_rolls_the_concept_back(http, tmp_path):
    a, b = agent(http, tmp_path, "agent-a", "tok-a"), agent(http, tmp_path, "agent-b", "tok-b")
    envelope = learn_and_propose(a)
    a.flush()
    validator(http).run_once()
    b.sync()
    assert knows_dax(b)
    HiveClient(http, "tok-v").revoke(envelope.artifact_id, "regression")
    assert b.sync()[0]["action"] == "rolled_back"
    assert not knows_dax(b) and b.active() == {}


def test_failed_local_check_rejects_the_update(http, tmp_path):
    a, b = agent(http, tmp_path, "agent-a", "tok-a"), agent(http, tmp_path, "agent-b", "tok-b")
    learn_and_propose(a)
    a.flush()
    validator(http).run_once()
    done = b.sync(local_check=lambda backend, envelope, payload: False)
    assert done[0]["action"] == "rejected: local check failed"
    assert not knows_dax(b) and b.active() == {}


def test_hive_outage_does_not_stop_the_agent_and_the_outbox_retries(http, tmp_path):
    def down(request):
        raise httpx.ConnectError("down")

    offline = HiveClient(
        httpx.Client(transport=httpx.MockTransport(down), base_url="http://hive"), "tok-a"
    )
    a = Agent("agent-a", "tenant-1", FakeBackend(), offline, tmp_path / "agent-a")
    assert a.register() is False
    envelope = learn_and_propose(a)
    assert a.flush() == {"sent": 0, "refused": 0, "waiting": 1}
    assert a.sync() == []
    assert knows_dax(a)  # local learning is unaffected
    a.close()
    # The agent restarts with the hive back; the candidate is still in its outbox.
    again = Agent(
        "agent-a", "tenant-1", FakeBackend(), HiveClient(http, "tok-a"), tmp_path / "agent-a"
    )
    assert again.outbox.pending() == 1
    assert again.flush()["sent"] == 1
    assert again.flush() == {"sent": 0, "refused": 0, "waiting": 0}
    seen = HiveClient(http, "tok-v").updates(0)[0]
    assert [u.artifact_id for u in seen] == [envelope.artifact_id]


def test_percepts_are_logged_with_identity_and_concept(http, tmp_path):
    from raven.protocol import ObservationMeta, sha256_hex

    a = agent(http, tmp_path, "agent-a", "tok-a")
    a.backend.teach("dax", vectors(a.backend, 1, 5))
    img = image(1, 3)
    meta = ObservationMeta(
        observation_schema="rgb-v1",
        agent_id="agent-a",
        world_id="w-1",
        step=0,
        timestamp_s=0.0,
        frame="world",
        height=48,
        width=48,
        channels=3,
        image_sha256=sha256_hex(img.tobytes()),
        regions=(BOX,),
    )
    a.perceive(img, meta)
    lines = [
        json.loads(x) for x in (tmp_path / "agent-a" / "events.jsonl").read_text().splitlines()
    ]
    percept = [x for x in lines if x["event"] == "percept"][0]
    assert percept["concept"] == "dax" and percept["unit"] == "own:dax"
    assert percept["outcome"] == "recognised" and percept["observation"] == meta.image_sha256
