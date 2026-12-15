"""The memory-index interface the hive depends on.

The hive's registry is the source of truth for artifacts. A memory index records what
each artifact *means* (concept, lineage, provenance, status) in a semantic memory
service so it can be found and related there. It never receives embedding vectors or
payload bytes: vectors from a perceptual encoder are meaningless in a text memory's
own embedding space.
"""

from __future__ import annotations

from typing import Any, Protocol

from raven.protocol import ArtifactEnvelope


class MemoryIndexError(RuntimeError):
    """The memory service refused or could not be reached."""


class MemoryIndex(Protocol):
    name: str

    def record(self, envelope: ArtifactEnvelope) -> str:
        """Record this version (and its current status) of the concept; return a remote id.

        Must be idempotent for an unchanged envelope.
        """

    def concept(self, tenant_id: str, concept_id: str) -> dict[str, Any] | None:
        """Metadata of the concept's current head for this tenant, or None."""


def concept_record(envelope: ArtifactEnvelope) -> dict[str, Any]:
    """What an index is allowed to know about an artifact version (no vectors)."""
    return {
        "concept_id": envelope.concept_id,
        "artifact_id": envelope.artifact_id,
        "kind": envelope.kind.value,
        "version": envelope.version,
        "parent_versions": list(envelope.parent_versions),
        "tenant_id": envelope.tenant_id,
        "scope": envelope.scope.value,
        "source_agent": envelope.source_agent,
        "encoder_id": envelope.encoder_id,
        "observation_schema": envelope.observation_schema,
        "evidence_count": envelope.evidence_count,
        "payload_sha256": envelope.payload_sha256,
        "payload_bytes": envelope.payload_bytes,
        "validation_status": envelope.validation_status.value,
        "run_id": envelope.provenance.run_id,
    }
