"""Serialisation and validation of the wire contracts."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from pydantic import ValidationError

from raven.protocol import (
    ArtifactEnvelope,
    Box,
    CapabilityManifest,
    ConceptPayload,
    PayloadError,
    Percept,
    Provenance,
    ValidationStatus,
    payload_uri,
    sha256_hex,
)


def make_envelope(**overrides) -> ArtifactEnvelope:
    digest = sha256_hex(b"payload")
    fields = dict(
        artifact_id="a-1",
        kind="concept",
        source_agent="agent-a",
        tenant_id="tenant-1",
        scope="fleet",
        concept_id="concept:dax",
        version=1,
        encoder_id="enc@1",
        embodiment_requirements=("rgb_camera",),
        observation_schema="rgb-v1",
        evidence_count=32,
        payload_uri=payload_uri(digest),
        payload_sha256=digest,
        payload_bytes=7,
        provenance=Provenance(run_id="run-1"),
    )
    fields.update(overrides)
    return ArtifactEnvelope(**fields)


def test_envelope_round_trips_through_json():
    envelope = make_envelope()
    again = ArtifactEnvelope.model_validate_json(envelope.model_dump_json())
    assert again == envelope
    assert again.canonical_bytes() == envelope.canonical_bytes()


def test_canonical_bytes_do_not_depend_on_field_order():
    envelope = make_envelope()
    shuffled = dict(reversed(list(envelope.model_dump(mode="json").items())))
    assert ArtifactEnvelope.model_validate(shuffled).canonical_bytes() == envelope.canonical_bytes()


def test_unknown_fields_are_rejected():
    data = make_envelope().model_dump(mode="json")
    data["surprise"] = 1
    with pytest.raises(ValidationError):
        ArtifactEnvelope.model_validate(data)


def test_envelope_is_immutable():
    envelope = make_envelope()
    with pytest.raises(ValidationError):
        envelope.version = 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"payload_sha256": "abc"},
        {"payload_uri": "artifact://sha256/" + "0" * 64},
        {"encoder_id": "no-version"},
        {"version": 0},
        {"confidence": 1.5},
        {"scope": "everyone"},
        {"kind": "executable"},
    ],
)
def test_invalid_envelopes_are_rejected(overrides):
    with pytest.raises(ValidationError):
        make_envelope(**overrides)


def test_idempotency_key_ignores_server_status_only():
    envelope = make_envelope()
    assert (
        envelope.with_status(ValidationStatus.APPROVED).idempotency_key()
        == envelope.idempotency_key()
    )
    assert make_envelope(evidence_count=33).idempotency_key() != envelope.idempotency_key()


def manifest(**overrides) -> CapabilityManifest:
    fields = dict(
        agent_id="agent-b",
        tenant_id="tenant-1",
        embodiment="rover",
        capabilities=("rgb_camera",),
        encoder_ids=("enc@1",),
        observation_schemas=("rgb-v1",),
    )
    fields.update(overrides)
    return CapabilityManifest(**fields)


def test_manifest_accepts_only_compatible_artifacts():
    envelope = make_envelope()
    assert manifest().accepts(envelope)
    assert not manifest(encoder_ids=("enc@2",)).accepts(envelope)
    assert not manifest(observation_schemas=("depth-v1",)).accepts(envelope)
    assert not manifest(capabilities=()).accepts(envelope)
    assert not manifest().accepts(make_envelope(action_schema="twist-v1"))


def test_box_must_have_area():
    with pytest.raises(ValidationError):
        Box(x0=3, y0=0, x1=3, y1=5)


def test_percept_rejects_non_finite_embedding():
    with pytest.raises(ValidationError):
        Percept(
            observation_sha256="0" * 64,
            box=Box(x0=0, y0=0, x1=1, y1=1),
            encoder_id="enc@1",
            embedding=(0.1, float("nan")),
        )


def test_concept_payload_round_trips_exactly():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(3, 8)).astype(np.float32)
    payload = ConceptPayload.from_vectors("dax", "enc@1", vectors, [4, 2, 1], 0.5)
    data = payload.to_bytes()
    again = ConceptPayload.from_bytes(data)
    assert again == payload
    assert np.array_equal(again.vectors(), vectors)
    assert again.counts() == [4, 2, 1]
    assert again.to_bytes() == data


def test_concept_payload_is_plain_json():
    payload = ConceptPayload.from_vectors("dax", "enc@1", np.ones((1, 4), np.float32), [1])
    assert isinstance(json.loads(payload.to_bytes()), dict)


@pytest.mark.parametrize(
    "data",
    [
        b"not json",
        pickle.dumps({"label": "dax"}),
        b'{"format":"raven.concept-prototypes.v1","label":"x","encoder_id":"e@1","dim":4,'
        b'"prototypes":[{"vector_b64":"AAAA","count":1}]}',
        b'{"format":"something.else","label":"x","encoder_id":"e@1","dim":1,"prototypes":[]}',
    ],
)
def test_malformed_payloads_are_rejected(data):
    with pytest.raises(PayloadError):
        ConceptPayload.from_bytes(data)


def test_non_finite_vectors_are_rejected():
    bad = np.array([[np.inf, 0.0]], dtype=np.float32)
    with pytest.raises((PayloadError, ValidationError)):
        ConceptPayload.from_vectors("dax", "enc@1", bad, [1])
