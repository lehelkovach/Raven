"""The real memory adapter against a running KnowShowGo server.

Skipped unless RAVEN_KSG_URL and RAVEN_KSG_ADMIN_SECRET point at a local server that
has token authentication enforced. Nothing here uses a fake.
"""

from __future__ import annotations

import base64
import os
import uuid

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from raven.adapters.ksg import KsgMemoryIndex, owner_id
from raven.adapters.memory import MemoryIndexError
from raven.hive.app import create_app
from raven.hive.registry import Credential, Registry, Role
from raven.protocol import ArtifactEnvelope, ConceptPayload, Provenance, payload_uri, sha256_hex

URL = os.environ.get("RAVEN_KSG_URL")
ADMIN = os.environ.get("RAVEN_KSG_ADMIN_SECRET")
pytestmark = [
    pytest.mark.ksg,
    pytest.mark.skipif(not (URL and ADMIN), reason="no local KnowShowGo server configured"),
]


def mint(tenant: str) -> str:
    response = httpx.post(
        f"{URL}/api/auth/tokens",
        json={"ownerUserId": owner_id(tenant)},
        headers={"X-KSG-Admin": ADMIN},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["token"]


@pytest.fixture
def tenants():
    # Fresh tenant names per test: the server keeps state for as long as it runs.
    suffix = uuid.uuid4().hex[:8]
    return f"t1-{suffix}", f"t2-{suffix}"


@pytest.fixture
def index(tenants):
    memory = KsgMemoryIndex(URL, {t: mint(t) for t in tenants})
    yield memory
    memory.close()


def envelope(tenant: str, **overrides) -> tuple[ArtifactEnvelope, bytes]:
    vectors = np.random.default_rng(0).normal(size=(2, 8)).astype(np.float32)
    data = ConceptPayload.from_vectors("dax", "enc@1", vectors, [3, 2]).to_bytes()
    digest = sha256_hex(data)
    fields = dict(
        artifact_id="art-1",
        kind="concept",
        source_agent="agent-a",
        tenant_id=tenant,
        scope="fleet",
        concept_id="concept:dax",
        version=1,
        encoder_id="enc@1",
        observation_schema="rgb-v1",
        evidence_count=5,
        payload_uri=payload_uri(digest),
        payload_sha256=digest,
        payload_bytes=len(data),
        provenance=Provenance(run_id="run-1"),
    )
    fields.update(overrides)
    return ArtifactEnvelope(**fields), data


def test_anonymous_calls_are_refused_by_the_server():
    assert httpx.get(f"{URL}/api/objects", timeout=10).status_code == 401


def test_record_is_idempotent_and_status_changes_are_versions(index, tenants):
    tenant, _ = tenants
    env, _ = envelope(tenant, validation_status="quarantined")
    first = index.record(env)
    assert index.record(env) == first
    approved = index.record(env.with_status("approved"))
    assert approved != first
    found = index.concept(tenant, "concept:dax")
    assert found["remote_id"] == approved
    assert found["head"]["validation_status"] == "approved"
    assert found["head"]["artifact_id"] == "art-1"
    assert found["head"]["version"] == 1
    assert found["head"]["payload_sha256"] == env.payload_sha256
    assert [h["remote_id"] for h in found["history"]] == [approved, first]


def test_revocation_is_a_new_head_and_history_is_kept(index, tenants):
    tenant, _ = tenants
    env, _ = envelope(tenant, validation_status="approved")
    index.record(env)
    index.record(env.with_status("revoked"))
    found = index.concept(tenant, "concept:dax")
    assert found["head"]["validation_status"] == "revoked"
    assert len(found["history"]) == 2


def test_tenants_are_isolated_by_the_server(index, tenants):
    tenant, other = tenants
    env, _ = envelope(tenant)
    remote_id = index.record(env)
    assert index.concept(other, "concept:dax") is None
    other_token = mint(other)
    direct = httpx.get(
        f"{URL}/api/objects/{remote_id}",
        headers={"Authorization": f"Bearer {other_token}"},
        timeout=10,
    )
    assert direct.status_code in (403, 404)
    with pytest.raises(MemoryIndexError):
        index.concept("tenant-without-token", "concept:dax")


def test_no_vectors_reach_the_memory_service(index, tenants):
    tenant, _ = tenants
    env, data = envelope(tenant)
    remote_id = index.record(env)
    stored = httpx.get(
        f"{URL}/api/objects/{remote_id}",
        headers={"Authorization": f"Bearer {mint(tenant)}"},
        timeout=10,
    )
    assert stored.status_code == 200
    text = stored.text
    payload = ConceptPayload.from_bytes(data)
    assert all(entry.vector_b64 not in text for entry in payload.prototypes)


def test_hive_flow_with_the_real_memory_index(tmp_path, index, tenants):
    tenant, other = tenants
    tokens = {
        "tok-a": Credential("agent-a", tenant, Role.AGENT),
        "tok-b": Credential("agent-b", tenant, Role.AGENT),
        "tok-x": Credential("agent-x", other, Role.AGENT),
        "tok-v": Credential("validator-1", tenant, Role.VALIDATOR),
    }
    registry = Registry(tmp_path / "hive.sqlite", tmp_path / "payloads")
    env, data = envelope(tenant)
    body = {
        "envelope": env.model_dump(mode="json"),
        "payload_b64": base64.b64encode(data).decode("ascii"),
    }

    def auth(token):
        return {"Authorization": f"Bearer {token}"}

    with TestClient(create_app(registry, tokens, index)) as hive:
        published = hive.post("/v1/artifacts", json=body, headers=auth("tok-a"))
        assert published.status_code == 201 and published.json()["memory_indexed"] is True
        assert hive.post("/v1/artifacts", json=body, headers=auth("tok-a")).status_code == 200
        hive.post(
            "/v1/evaluations",
            json={"artifact_id": "art-1", "suite_id": "s", "passed": True, "metrics": {}},
            headers=auth("tok-v"),
        )
        promoted = hive.post("/v1/promotions", json={"artifact_id": "art-1"}, headers=auth("tok-v"))
        assert promoted.json()["memory_indexed"] is True
        concept = hive.get("/v1/concepts/concept:dax", headers=auth("tok-b"))
        assert concept.status_code == 200
        assert concept.json()["source"] == "knowshowgo"
        assert concept.json()["head"]["validation_status"] == "approved"
        assert hive.get("/v1/concepts/concept:dax", headers=auth("tok-x")).status_code == 404
        hive.post(
            "/v1/revocations",
            json={"artifact_id": "art-1", "reason": "regression"},
            headers=auth("tok-v"),
        )
        after = hive.get("/v1/concepts/concept:dax", headers=auth("tok-v")).json()
        assert after["head"]["validation_status"] == "revoked"
        assert len(after["history"]) == 3
