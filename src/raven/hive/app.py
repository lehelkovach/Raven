"""HTTP surface of the hive (white paper section 6.2), one deployable service."""

from __future__ import annotations

import base64
import binascii
import hmac
import logging
from collections.abc import Mapping
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from raven.adapters.memory import MemoryIndex
from raven.hive.registry import Credential, Registry, RegistryError, Role
from raven.protocol import ArtifactEnvelope, CapabilityManifest

log = logging.getLogger("raven.hive")


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Submission(_Body):
    envelope: ArtifactEnvelope
    payload_b64: str


class EvaluationIn(_Body):
    artifact_id: str
    suite_id: str
    passed: bool
    metrics: dict[str, Any]


class ArtifactRef(_Body):
    artifact_id: str


class Revocation(_Body):
    artifact_id: str
    reason: str


def create_app(
    registry: Registry, credentials: Mapping[str, Credential], memory: MemoryIndex
) -> FastAPI:
    app = FastAPI(title="Raven hive", version="0.1")

    def caller(authorization: str | None = Header(default=None)) -> Credential:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() == "bearer" and token:
            for known, credential in credentials.items():
                if hmac.compare_digest(known.encode(), token.encode()):
                    return credential
        raise HTTPException(status_code=401, detail="missing or invalid credential")

    @app.exception_handler(RegistryError)
    async def refused(_, exc: RegistryError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    def index(envelope: ArtifactEnvelope) -> bool:
        """Mirror an artifact's meaning to the memory service; never fail the request."""
        try:
            memory.record(envelope)
            return True
        except Exception as exc:  # noqa: BLE001 - the registry stays authoritative
            log.warning("memory index '%s' failed: %s", getattr(memory, "name", "?"), exc)
            return False

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "memory_index": getattr(memory, "name", "unknown")}

    @app.post("/v1/agents/register")
    def register(manifest: CapabilityManifest, who: Credential = Depends(caller)):
        registry.register(who, manifest)
        return {"agent_id": manifest.agent_id}

    @app.post("/v1/artifacts")
    def publish(body: Submission, who: Credential = Depends(caller)):
        try:
            payload = base64.b64decode(body.payload_b64.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise HTTPException(status_code=422, detail="payload is not valid base64") from exc
        stored, created = registry.publish(who, body.envelope, payload)
        indexed = index(stored) if created else True
        return JSONResponse(
            status_code=201 if created else 200,
            content={
                "envelope": stored.model_dump(mode="json"),
                "created": created,
                "memory_indexed": indexed,
            },
        )

    @app.get("/v1/artifacts/{artifact_id}")
    def retrieve(artifact_id: str, who: Credential = Depends(caller)):
        envelope, payload = registry.get(who, artifact_id)
        return {
            "envelope": envelope.model_dump(mode="json"),
            "payload_b64": base64.b64encode(payload).decode("ascii"),
        }

    @app.get("/v1/updates")
    def updates(cursor: int = 0, limit: int = 100, who: Credential = Depends(caller)):
        events, last = registry.updates(who, cursor, max(1, min(limit, 500)))
        return {
            "cursor": last,
            "events": [
                {
                    "seq": e.seq,
                    "artifact_id": e.artifact_id,
                    "status": e.status.value,
                    "envelope": e.envelope.model_dump(mode="json"),
                }
                for e in events
            ],
        }

    @app.post("/v1/evaluations")
    def evaluate(body: EvaluationIn, who: Credential = Depends(caller)):
        envelope = registry.evaluate(
            who, body.artifact_id, body.suite_id, body.passed, body.metrics
        )
        index(envelope)
        return {"envelope": envelope.model_dump(mode="json")}

    @app.get("/v1/evaluations/{artifact_id}")
    def evaluations(artifact_id: str, who: Credential = Depends(caller)):
        return {"evaluations": registry.evaluations(who, artifact_id)}

    @app.post("/v1/promotions")
    def promote(body: ArtifactRef, who: Credential = Depends(caller)):
        envelope = registry.promote(who, body.artifact_id)
        return {"envelope": envelope.model_dump(mode="json"), "memory_indexed": index(envelope)}

    @app.post("/v1/revocations")
    def revoke(body: Revocation, who: Credential = Depends(caller)):
        envelope = registry.revoke(who, body.artifact_id, body.reason)
        return {"envelope": envelope.model_dump(mode="json"), "memory_indexed": index(envelope)}

    @app.get("/v1/concepts/{concept_id:path}")
    def concept(concept_id: str, who: Credential = Depends(caller)):
        try:
            found = memory.concept(who.tenant_id, concept_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail="memory index unavailable") from exc
        if found is None:
            raise HTTPException(status_code=404, detail="no such concept")
        head = found.get("head") or {}
        if who.role is Role.AGENT and head.get("artifact_id"):
            registry.envelope(who, head["artifact_id"])  # 404 unless the caller may read it
        return found

    return app
