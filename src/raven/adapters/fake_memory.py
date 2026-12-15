"""FAKE memory index. For tests only.

This is an in-process stand-in. It proves nothing about interoperability with
KnowShowGo or any other memory service; the real adapter has its own integration
tests against a running server.
"""

from __future__ import annotations

from typing import Any

from raven.adapters.memory import concept_record
from raven.protocol import ArtifactEnvelope


class FakeMemoryIndex:
    name = "fake-memory (tests only)"

    def __init__(self) -> None:
        self._heads: dict[tuple[str, str], dict[str, Any]] = {}
        self._log: list[dict[str, Any]] = []

    def record(self, envelope: ArtifactEnvelope) -> str:
        if envelope.concept_id is None:
            return ""
        record = concept_record(envelope)
        key = (envelope.tenant_id, envelope.concept_id)
        if self._heads.get(key) != record:
            self._heads[key] = record
            self._log.append(record)
        return f"fake:{envelope.artifact_id}"

    def concept(self, tenant_id: str, concept_id: str) -> dict[str, Any] | None:
        head = self._heads.get((tenant_id, concept_id))
        if head is None:
            return None
        return {"concept_id": concept_id, "head": dict(head), "source": self.name}

    def records(self) -> list[dict[str, Any]]:
        return list(self._log)
