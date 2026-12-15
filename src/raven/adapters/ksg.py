"""KnowShowGo (KSG) memory index: the real adapter.

It speaks to a running KSG server over HTTP, using the object routes that the public
``knowshowgo-client`` package wraps (``upsert_object``, ``resolve_object``). Nothing
is imported from KSG and nothing in KSG is modified.

Mapping:
- one KSG owner per Raven tenant, with that tenant's own bearer token;
- one object lineage per (tenant, concept); every Raven artifact version and every
  status change (approved, revoked ...) is a new version on that lineage, so the
  lineage head is the concept's current state and its history is the audit trail;
- KSG has no delete: a revocation is a head version whose status is ``revoked``;
- only metadata is sent. Embedding vectors and payload bytes never leave the hive.

KSG does not enforce who may set a status, and it has no tenant or scope concept
beyond the owner. The hive's registry remains the authority for both.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from raven.adapters.memory import MemoryIndexError, concept_record
from raven.protocol import ArtifactEnvelope

CATEGORY = "RavenConceptArtifact"
SOURCE = "raven-hive"
_NUMBERS = {"version", "evidence_count", "payload_bytes"}


def owner_id(tenant_id: str) -> str:
    return f"raven-tenant:{tenant_id}"


def lineage_key(tenant_id: str, concept_id: str) -> str:
    return f"raven:concept:{tenant_id}:{concept_id}"


def object_body(envelope: ArtifactEnvelope) -> dict[str, Any]:
    """The upsert body for one artifact version (no vectors, by construction)."""
    record = concept_record(envelope)
    record["parent_versions"] = ",".join(record["parent_versions"])
    properties = [
        {"name": name, "type": "number" if name in _NUMBERS else "string", "value": value}
        for name, value in sorted(record.items())
        # An empty value defeats the server's "unchanged write" check (measured against
        # 0.2.76: a repeat upsert then creates a version instead of being reused).
        if value not in ("", None)
    ]
    return {
        "title": str(envelope.concept_id),
        "categoryName": CATEGORY,
        "summary": (
            f"Concept {envelope.concept_id}, version {envelope.version}, learned by "
            f"{envelope.source_agent} with encoder {envelope.encoder_id}; "
            f"status {envelope.validation_status.value}."
        ),
        "tags": ["raven", envelope.kind.value],
        "properties": properties,
        "objectLineageKey": lineage_key(envelope.tenant_id, str(envelope.concept_id)),
        "provenance": {
            "source": SOURCE,
            "reason": envelope.validation_status.value,
            "traceId": envelope.artifact_id,
        },
        "private": True,
        "ownerUserId": owner_id(envelope.tenant_id),
    }


class KsgMemoryIndex:
    name = "knowshowgo"

    def __init__(
        self,
        base_url: str,
        tenant_tokens: Mapping[str, str],
        *,
        timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("the KSG adapter needs an explicit base URL")
        self._tokens = dict(tenant_tokens)
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    def _post(self, tenant_id: str, path: str, body: dict[str, Any]) -> httpx.Response:
        token = self._tokens.get(tenant_id)
        if token is None:
            raise MemoryIndexError(f"no memory-service credential for tenant '{tenant_id}'")
        try:
            return self._http.post(path, json=body, headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            raise MemoryIndexError(f"POST {path} failed: {type(exc).__name__}") from None

    def record(self, envelope: ArtifactEnvelope) -> str:
        if envelope.concept_id is None:
            return ""
        response = self._post(envelope.tenant_id, "/api/objects/upsert", object_body(envelope))
        if response.status_code not in (200, 201):
            raise MemoryIndexError(f"upsert -> HTTP {response.status_code}")
        uuid = response.json().get("objectUuid")
        if not uuid:
            raise MemoryIndexError("upsert returned no objectUuid")
        return str(uuid)

    def concept(self, tenant_id: str, concept_id: str) -> dict[str, Any] | None:
        response = self._post(
            tenant_id,
            "/api/objects/resolve",
            {
                "objectLineageKey": lineage_key(tenant_id, concept_id),
                "private": True,
                "ownerUserId": owner_id(tenant_id),
            },
        )
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise MemoryIndexError(f"resolve -> HTTP {response.status_code}")
        body = response.json()
        head: dict[str, Any] = {}
        for name, prop in (body.get("propertiesByName") or {}).items():
            head[name] = prop.get("value") if isinstance(prop, dict) else prop
        if isinstance(head.get("parent_versions"), str):
            head["parent_versions"] = [p for p in head["parent_versions"].split(",") if p]
        for name in _NUMBERS & set(head):
            head[name] = int(head[name])
        return {
            "concept_id": concept_id,
            "head": head,
            "source": self.name,
            "remote_id": body.get("selectedObjectUuid"),
            "history": [
                {"remote_id": v.get("uuid"), "remote_version": v.get("version")}
                for v in body.get("versions") or []
            ],
        }
