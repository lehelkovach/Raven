"""Hive service: publication, isolation, validation gates, updates and revocation.

The memory index used here is the in-memory FAKE (tests only). Interoperability with
a real memory service is covered by the integration tests, not by this file.
"""

from __future__ import annotations

import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from raven.adapters.fake_memory import FakeMemoryIndex
from raven.hive.app import create_app
from raven.hive.registry import Credential, Registry, Role
from raven.protocol import (
    ArtifactEnvelope,
    CapabilityManifest,
    ConceptPayload,
    Provenance,
    payload_uri,
    sha256_hex,
)

TOKENS = {
    "tok-a": Credential("agent-a", "tenant-1", Role.AGENT),
    "tok-b": Credential("agent-b", "tenant-1", Role.AGENT),
    "tok-x": Credential("agent-x", "tenant-2", Role.AGENT),
    "tok-v": Credential("validator-1", "tenant-1", Role.VALIDATOR),
    "tok-v2": Credential("validator-2", "tenant-2", Role.VALIDATOR),
}


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def memory():
    return FakeMemoryIndex()


@pytest.fixture
def client(tmp_path, memory):
    registry = Registry(tmp_path / "hive.sqlite", tmp_path / "payloads")
    app = create_app(registry, TOKENS, memory)
    with TestClient(app) as test_client:
        yield test_client


def concept(label="dax", encoder="enc@1", seed=0) -> ConceptPayload:
    vectors = np.random.default_rng(seed).normal(size=(2, 8)).astype(np.float32)
    return ConceptPayload.from_vectors(label, encoder, vectors, [3, 2])


def submission(payload: ConceptPayload | bytes, **overrides) -> dict:
    data = payload if isinstance(payload, bytes) else payload.to_bytes()
    digest = sha256_hex(data)
    fields = dict(
        artifact_id="art-1",
        kind="concept",
        source_agent="agent-a",
        tenant_id="tenant-1",
        scope="fleet",
        concept_id="concept:dax",
        version=1,
        encoder_id="enc@1",
        embodiment_requirements=("rgb_camera",),
        observation_schema="rgb-v1",
        evidence_count=5,
        payload_uri=payload_uri(digest),
        payload_sha256=digest,
        payload_bytes=len(data),
        provenance=Provenance(run_id="run-1"),
    )
    fields.update(overrides)
    envelope = ArtifactEnvelope(**fields)
    return {
        "envelope": envelope.model_dump(mode="json"),
        "payload_b64": base64.b64encode(data).decode("ascii"),
    }


def register(client, token, agent_id, tenant, encoders=("enc@1",)):
    manifest = CapabilityManifest(
        agent_id=agent_id,
        tenant_id=tenant,
        embodiment="rover",
        capabilities=("rgb_camera",),
        encoder_ids=encoders,
        observation_schemas=("rgb-v1",),
    )
    response = client.post(
        "/v1/agents/register", json=manifest.model_dump(mode="json"), headers=auth(token)
    )
    assert response.status_code == 200, response.text


def publish(client, body=None, token="tok-a"):
    return client.post("/v1/artifacts", json=body or submission(concept()), headers=auth(token))


def approve(client, artifact_id="art-1", token="tok-v", passed=True):
    evaluation = client.post(
        "/v1/evaluations",
        json={
            "artifact_id": artifact_id,
            "suite_id": "suite-1",
            "passed": passed,
            "metrics": {"accuracy": 0.9},
        },
        headers=auth(token),
    )
    assert evaluation.status_code == 200, evaluation.text
    return client.post("/v1/promotions", json={"artifact_id": artifact_id}, headers=auth(token))


# ----- authentication ---------------------------------------------------------------


def test_requests_without_a_valid_token_are_refused(client):
    assert client.get("/v1/artifacts/art-1").status_code == 401
    assert client.get("/v1/artifacts/art-1", headers=auth("nope")).status_code == 401


def test_agent_cannot_register_as_someone_else(client):
    manifest = CapabilityManifest(
        agent_id="agent-b",
        tenant_id="tenant-1",
        embodiment="rover",
        capabilities=(),
        encoder_ids=("enc@1",),
        observation_schemas=("rgb-v1",),
    )
    response = client.post(
        "/v1/agents/register", json=manifest.model_dump(mode="json"), headers=auth("tok-a")
    )
    assert response.status_code == 403


# ----- publication ------------------------------------------------------------------


def test_publication_is_quarantined_whatever_the_client_claims(client):
    body = submission(concept(), validation_status="approved")
    response = publish(client, body)
    assert response.status_code == 201
    assert response.json()["envelope"]["validation_status"] == "quarantined"


def test_publication_is_idempotent(client):
    first = publish(client)
    second = publish(client)
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["envelope"] == first.json()["envelope"]
    updates = client.get("/v1/updates", params={"cursor": 0}, headers=auth("tok-v")).json()
    assert [e["artifact_id"] for e in updates["events"]] == ["art-1"]


def test_versions_are_immutable(client):
    publish(client)
    changed = submission(concept(seed=1))
    assert publish(client, changed).status_code == 409
    same_version_new_id = submission(concept(seed=1), artifact_id="art-other")
    assert publish(client, same_version_new_id).status_code == 409


def test_a_new_version_must_name_its_parent(client):
    publish(client)
    orphan = submission(concept(seed=1), artifact_id="art-2", version=2)
    assert publish(client, orphan).status_code == 422
    child = submission(concept(seed=1), artifact_id="art-2", version=2, parent_versions=("art-1",))
    assert publish(client, child).status_code == 201


def test_agent_cannot_publish_for_another_agent_or_tenant(client):
    assert publish(client, token="tok-b").status_code == 403
    assert publish(client, token="tok-x").status_code == 403


def test_payload_hash_must_match(client):
    body = submission(concept())
    body["payload_b64"] = base64.b64encode(concept(seed=9).to_bytes()).decode("ascii")
    assert publish(client, body).status_code == 422


def test_unsafe_or_malformed_payload_is_refused(client):
    import pickle

    assert publish(client, submission(pickle.dumps({"a": 1}))).status_code == 422


def test_payload_must_match_the_envelope_encoder(client):
    body = submission(concept(encoder="enc@2"))
    assert publish(client, body).status_code == 422


def test_only_concept_payloads_are_accepted_for_now(client):
    body = submission(concept(), kind="policy")
    assert publish(client, body).status_code == 422


# ----- retrieval and isolation ------------------------------------------------------


def test_quarantined_artifact_is_hidden_from_other_agents(client):
    publish(client)
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-a")).status_code == 200
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-v")).status_code == 200
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-b")).status_code == 404


def test_approved_fleet_artifact_is_visible_inside_the_tenant_only(client):
    publish(client)
    assert approve(client).status_code == 200
    inside = client.get("/v1/artifacts/art-1", headers=auth("tok-b"))
    assert inside.status_code == 200
    assert inside.json()["envelope"]["validation_status"] == "approved"
    data = base64.b64decode(inside.json()["payload_b64"])
    assert sha256_hex(data) == inside.json()["envelope"]["payload_sha256"]
    outside = client.get("/v1/artifacts/art-1", headers=auth("tok-x"))
    missing = client.get("/v1/artifacts/no-such", headers=auth("tok-x"))
    assert outside.status_code == missing.status_code == 404
    assert outside.json() == missing.json()


def test_individual_scope_stays_with_its_author(client):
    publish(client, submission(concept(), scope="individual"))
    approve(client)
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-a")).status_code == 200
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-b")).status_code == 404


def test_collective_scope_crosses_tenants_only_once_approved(client):
    publish(client, submission(concept(), scope="collective"))
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-x")).status_code == 404
    approve(client)
    assert client.get("/v1/artifacts/art-1", headers=auth("tok-x")).status_code == 200


# ----- validation -------------------------------------------------------------------


def test_promotion_needs_a_passing_evaluation(client):
    publish(client)
    no_evidence = client.post(
        "/v1/promotions", json={"artifact_id": "art-1"}, headers=auth("tok-v")
    )
    assert no_evidence.status_code == 409
    assert approve(client, passed=False).status_code == 409
    rejected = client.get("/v1/artifacts/art-1", headers=auth("tok-a")).json()
    assert rejected["envelope"]["validation_status"] == "rejected"


def test_agents_cannot_evaluate_or_promote(client):
    publish(client)
    body = {"artifact_id": "art-1", "suite_id": "s", "passed": True, "metrics": {}}
    assert client.post("/v1/evaluations", json=body, headers=auth("tok-a")).status_code == 403
    assert (
        client.post(
            "/v1/promotions", json={"artifact_id": "art-1"}, headers=auth("tok-a")
        ).status_code
        == 403
    )


def test_validator_of_another_tenant_cannot_promote(client):
    publish(client)
    body = {"artifact_id": "art-1", "suite_id": "s", "passed": True, "metrics": {}}
    assert client.post("/v1/evaluations", json=body, headers=auth("tok-v2")).status_code == 404


# ----- updates, compatibility, revocation -------------------------------------------


def test_updates_stream_is_incremental_and_compatibility_filtered(client):
    register(client, "tok-b", "agent-b", "tenant-1")
    publish(client)
    publish(
        client,
        submission(
            concept("wug", encoder="enc@2"),
            artifact_id="art-2",
            concept_id="concept:wug",
            encoder_id="enc@2",
        ),
    )
    first = client.get("/v1/updates", params={"cursor": 0}, headers=auth("tok-b")).json()
    assert first["events"] == []
    approve(client, "art-1")
    approve(client, "art-2")
    second = client.get(
        "/v1/updates", params={"cursor": first["cursor"]}, headers=auth("tok-b")
    ).json()
    assert [(e["artifact_id"], e["status"]) for e in second["events"]] == [("art-1", "approved")]
    third = client.get(
        "/v1/updates", params={"cursor": second["cursor"]}, headers=auth("tok-b")
    ).json()
    assert third["events"] == [] and third["cursor"] == second["cursor"]


def test_updates_need_a_registered_manifest(client):
    assert client.get("/v1/updates", params={"cursor": 0}, headers=auth("tok-b")).status_code == 409


def test_updates_never_cross_tenants(client):
    register(client, "tok-x", "agent-x", "tenant-2")
    publish(client)
    approve(client)
    updates = client.get("/v1/updates", params={"cursor": 0}, headers=auth("tok-x")).json()
    assert updates["events"] == []


def test_revocation_is_a_tombstone_and_reaches_recipients(client):
    register(client, "tok-b", "agent-b", "tenant-1")
    publish(client)
    approve(client)
    cursor = client.get("/v1/updates", params={"cursor": 0}, headers=auth("tok-b")).json()["cursor"]
    not_allowed = client.post(
        "/v1/revocations", json={"artifact_id": "art-1", "reason": "x"}, headers=auth("tok-b")
    )
    assert not_allowed.status_code == 403
    revoked = client.post(
        "/v1/revocations",
        json={"artifact_id": "art-1", "reason": "regression"},
        headers=auth("tok-v"),
    )
    assert revoked.status_code == 200
    after = client.get("/v1/updates", params={"cursor": cursor}, headers=auth("tok-b")).json()
    assert [(e["artifact_id"], e["status"]) for e in after["events"]] == [("art-1", "revoked")]
    gone = client.get("/v1/artifacts/art-1", headers=auth("tok-b"))
    assert gone.status_code == 410
    assert "payload_b64" not in gone.json()
    assert (
        client.post(
            "/v1/promotions", json={"artifact_id": "art-1"}, headers=auth("tok-v")
        ).status_code
        == 409
    )


def test_registry_survives_restart(tmp_path, memory):
    registry = Registry(tmp_path / "hive.sqlite", tmp_path / "payloads")
    with TestClient(create_app(registry, TOKENS, memory)) as first:
        publish(first)
        approve(first)
    registry.close()
    reopened = Registry(tmp_path / "hive.sqlite", tmp_path / "payloads")
    with TestClient(create_app(reopened, TOKENS, memory)) as second:
        response = second.get("/v1/artifacts/art-1", headers=auth("tok-b"))
        assert response.status_code == 200
        assert response.json()["envelope"]["validation_status"] == "approved"


# ----- memory index -----------------------------------------------------------------


def test_concept_metadata_is_served_through_the_memory_index(client, memory):
    publish(client)
    approve(client)
    response = client.get("/v1/concepts/concept:dax", headers=auth("tok-b"))
    assert response.status_code == 200
    body = response.json()
    assert body["concept_id"] == "concept:dax"
    assert body["head"]["artifact_id"] == "art-1"
    assert body["head"]["validation_status"] == "approved"
    assert client.get("/v1/concepts/concept:dax", headers=auth("tok-x")).status_code == 404
    # Vectors are never sent to the memory index.
    assert all("vector" not in str(record).lower() for record in memory.records())


def test_memory_index_failure_does_not_lose_the_artifact(tmp_path):
    class Broken(FakeMemoryIndex):
        def record(self, envelope):
            raise RuntimeError("memory service down")

    registry = Registry(tmp_path / "hive.sqlite", tmp_path / "payloads")
    with TestClient(create_app(registry, TOKENS, Broken())) as broken:
        response = publish(broken)
        assert response.status_code == 201
        assert response.json()["memory_indexed"] is False
        assert broken.get("/v1/artifacts/art-1", headers=auth("tok-a")).status_code == 200
