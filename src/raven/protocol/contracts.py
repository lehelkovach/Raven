"""Typed contracts shared by agents, the hive and experiments.

These are Raven's own schemas (white paper section 6.1 and 14). They describe no
external system: adapters translate to and from whatever a learner or a memory
service actually speaks.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1
_SHA256_HEX = 64


def canonical_json(data: Any) -> bytes:
    """Deterministic JSON bytes: sorted keys, no spaces, UTF-8, no NaN."""
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.model_dump(mode="json"))


class ArtifactKind(StrEnum):
    CONCEPT = "concept"
    PROTOTYPE = "prototype"
    TRAJECTORY = "trajectory"
    SKILL = "skill"
    POLICY = "policy"
    ADAPTER = "adapter"
    RELATION = "relation"


class Scope(StrEnum):
    """Access-control boundary, not a label (white paper section 6)."""

    INDIVIDUAL = "individual"
    FLEET = "fleet"
    COLLECTIVE = "collective"


class ValidationStatus(StrEnum):
    PENDING = "pending"
    QUARANTINED = "quarantined"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVOKED = "revoked"


class Provenance(_Contract):
    run_id: str
    dataset_license: str = "recorded"
    notes: dict[str, str] = Field(default_factory=dict)


class ArtifactEnvelope(_Contract):
    """Metadata for one immutable artifact version.

    ``validation_status`` is carried for transport only. A client may submit nothing but
    ``pending``; the hive assigns every other value and ignores a client's claim.
    """

    schema_version: Literal[1] = SCHEMA_VERSION
    artifact_id: str
    kind: ArtifactKind
    source_agent: str
    tenant_id: str
    scope: Scope
    concept_id: str | None = None
    version: int = Field(ge=1)
    parent_versions: tuple[str, ...] = ()
    encoder_id: str
    embodiment_requirements: tuple[str, ...] = ()
    observation_schema: str
    action_schema: str | None = None
    evidence_count: int = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    payload_uri: str
    payload_sha256: str
    payload_bytes: int = Field(ge=0)
    validation_status: ValidationStatus = ValidationStatus.PENDING
    provenance: Provenance

    @field_validator("payload_sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        if len(value) != _SHA256_HEX or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("payload_sha256 must be 64 lowercase hex characters")
        return value

    @field_validator("encoder_id")
    @classmethod
    def _encoder_has_version(cls, value: str) -> str:
        name, sep, version = value.partition("@")
        if not sep or not name or not version:
            raise ValueError("encoder_id must be 'name@version'")
        return value

    @model_validator(mode="after")
    def _uri_matches_hash(self) -> ArtifactEnvelope:
        if self.payload_uri != payload_uri(self.payload_sha256):
            raise ValueError("payload_uri must be artifact://sha256/<payload_sha256>")
        return self

    def idempotency_key(self) -> str:
        """Same content, same key: everything except the server-assigned status."""
        body = self.model_dump(mode="json", exclude={"validation_status"})
        return sha256_hex(canonical_json(body))

    def with_status(self, status: ValidationStatus | str) -> ArtifactEnvelope:
        return self.model_copy(update={"validation_status": ValidationStatus(status)})


def payload_uri(sha256: str) -> str:
    return f"artifact://sha256/{sha256}"


class CapabilityManifest(_Contract):
    """What an agent is and can use; the hive filters updates against it."""

    schema_version: Literal[1] = SCHEMA_VERSION
    agent_id: str
    tenant_id: str
    embodiment: str
    capabilities: tuple[str, ...]
    encoder_ids: tuple[str, ...]
    observation_schemas: tuple[str, ...]
    action_schemas: tuple[str, ...] = ()

    def accepts(self, envelope: ArtifactEnvelope) -> bool:
        """Compatibility only; authorisation is the hive's separate check."""
        return (
            envelope.encoder_id in self.encoder_ids
            and envelope.observation_schema in self.observation_schemas
            and set(envelope.embodiment_requirements) <= set(self.capabilities)
            and (envelope.action_schema is None or envelope.action_schema in self.action_schemas)
        )


class Box(_Contract):
    """Pixel box, half-open: x0 <= x < x1, y0 <= y < y1."""

    x0: int = Field(ge=0)
    y0: int = Field(ge=0)
    x1: int
    y1: int

    @model_validator(mode="after")
    def _non_empty(self) -> Box:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("box must have positive area")
        return self


class ObservationMeta(_Contract):
    """Everything about an observation except its pixels.

    Pixels travel as an array next to this record. Ground-truth labels are deliberately
    absent: they reach a learner only through an explicit, budgeted supervision channel.
    """

    schema_version: Literal[1] = SCHEMA_VERSION
    observation_schema: str
    agent_id: str
    world_id: str
    step: int = Field(ge=0)
    timestamp_s: float
    frame: str
    height: int = Field(gt=0)
    width: int = Field(gt=0)
    channels: int = Field(gt=0)
    image_sha256: str
    regions: tuple[Box, ...] = ()


class Percept(_Contract):
    """One encoded region of one observation."""

    schema_version: Literal[1] = SCHEMA_VERSION
    observation_sha256: str
    box: Box
    encoder_id: str
    embedding: tuple[float, ...]

    @field_validator("embedding")
    @classmethod
    def _finite(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value:
            raise ValueError("embedding must not be empty")
        if any(v != v or v in (float("inf"), float("-inf")) for v in value):
            raise ValueError("embedding must be finite")
        return value


class Experience(_Contract):
    """One step of an agent's history, as the learner and the log see it."""

    schema_version: Literal[1] = SCHEMA_VERSION
    agent_id: str
    run_id: str
    step: int = Field(ge=0)
    observation_sha256: str
    action: dict[str, Any] | None = None
    outcome: dict[str, Any] = Field(default_factory=dict)
    supervision: dict[str, Any] | None = None
