"""One agent: perceive, learn locally, propose to the hive, stage what the hive approves.

The agent never trusts an update just because the hive approved it: an artifact is
staged, checked locally if a check is supplied, and only then activated. A revocation
removes it again. A hive that is down costs the agent nothing but the update.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from raven.hive.client import HiveClient, HiveRefused, HiveUnavailable, Outbox
from raven.perception import Classification, EncoderMismatchError, PerceptionBackend
from raven.protocol import (
    ArtifactEnvelope,
    ArtifactKind,
    CapabilityManifest,
    ConceptPayload,
    PayloadError,
    Provenance,
    payload_uri,
    sha256_hex,
)

LocalCheck = Callable[[PerceptionBackend, ArtifactEnvelope, ConceptPayload], bool]


class Agent:
    def __init__(
        self,
        agent_id: str,
        tenant_id: str,
        backend: PerceptionBackend,
        hive: HiveClient,
        state_dir: Path | str,
        *,
        embodiment: str = "camera-rover",
        capabilities: tuple[str, ...] = ("rgb_camera",),
        observation_schema: str = "rgb-v1",
    ) -> None:
        self.agent_id = agent_id
        self.tenant_id = tenant_id
        self.backend = backend
        self.hive = hive
        self._dir = Path(state_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self.outbox = Outbox(self._dir / "outbox.sqlite")
        self._embodiment = embodiment
        self._capabilities = capabilities
        self._observation_schema = observation_schema
        self._state_path = self._dir / "sync.json"
        state = json.loads(self._state_path.read_text()) if self._state_path.exists() else {}
        self._cursor = int(state.get("cursor", 0))
        self._active: dict[str, str] = dict(state.get("active", {}))  # artifact_id -> label
        self._log = (self._dir / "events.jsonl").open("a", encoding="utf-8")

    def close(self) -> None:
        self.outbox.close()
        self._log.close()

    # ----- identity -------------------------------------------------------------------
    def manifest(self) -> CapabilityManifest:
        return CapabilityManifest(
            agent_id=self.agent_id,
            tenant_id=self.tenant_id,
            embodiment=self._embodiment,
            capabilities=self._capabilities,
            encoder_ids=(self.backend.encoder_id,),
            observation_schemas=(self._observation_schema,),
        )

    def register(self) -> bool:
        try:
            self.hive.register(self.manifest())
            return True
        except (HiveUnavailable, HiveRefused) as exc:
            self.log("register_failed", error=str(exc))
            return False

    # ----- perception -----------------------------------------------------------------
    def perceive(self, image: np.ndarray, meta) -> list[tuple[np.ndarray | None, Classification]]:
        """Encode and classify every region of an observation; log what was decided."""
        out = []
        for index, box in enumerate(meta.regions):
            vector = self.backend.encode(image, box)
            decision = (
                Classification("unknown", None, None, None)
                if vector is None
                else self.backend.classify(vector)
            )
            self.log(
                "percept",
                world_id=meta.world_id,
                step=meta.step,
                observation=meta.image_sha256,
                region=index,
                box=[box.x0, box.y0, box.x1, box.y1],
                outcome=decision.outcome,
                concept=decision.label,
                unit=decision.unit,
                score=None if decision.score is None else round(float(decision.score), 6),
            )
            out.append((vector, decision))
        return out

    # ----- publication ----------------------------------------------------------------
    def propose_concept(
        self,
        label: str,
        *,
        concept_id: str,
        evidence_count: int,
        run_id: str,
        scope: str = "fleet",
        version: int = 1,
        parent_versions: tuple[str, ...] = (),
        artifact_id: str | None = None,
    ) -> ArtifactEnvelope:
        payload = self.backend.export_concept(label).to_bytes()
        digest = sha256_hex(payload)
        envelope = ArtifactEnvelope(
            artifact_id=artifact_id or str(uuid.uuid4()),
            kind=ArtifactKind.CONCEPT,
            source_agent=self.agent_id,
            tenant_id=self.tenant_id,
            scope=scope,
            concept_id=concept_id,
            version=version,
            parent_versions=parent_versions,
            encoder_id=self.backend.encoder_id,
            embodiment_requirements=self._capabilities,
            observation_schema=self._observation_schema,
            evidence_count=evidence_count,
            payload_uri=payload_uri(digest),
            payload_sha256=digest,
            payload_bytes=len(payload),
            provenance=Provenance(run_id=run_id),
        )
        self.outbox.enqueue(envelope, payload)
        self.log("proposed", artifact_id=envelope.artifact_id, concept=label, bytes=len(payload))
        return envelope

    def flush(self) -> dict[str, int]:
        result = self.outbox.flush(self.hive)
        self.log("outbox_flush", **result)
        return result

    # ----- updates --------------------------------------------------------------------
    def sync(self, local_check: LocalCheck | None = None) -> list[dict[str, Any]]:
        """Apply approved and revoked updates. Returns what was done; never raises for
        an unreachable hive."""
        try:
            updates, cursor = self.hive.updates(self._cursor)
        except (HiveUnavailable, HiveRefused) as exc:
            self.log("sync_failed", error=str(exc))
            return []
        done = []
        for update in updates:
            if update.status == "revoked":
                action = self._rollback(update.artifact_id)
            elif update.status == "approved":
                action = self._stage(update.artifact_id, local_check)
            else:
                continue
            record = {"artifact_id": update.artifact_id, "status": update.status, "action": action}
            self.log("update", **record)
            done.append(record)
        self._cursor = cursor
        self._save()
        return done

    def fetch_and_import(self, artifact_id: str, *, force: bool = False) -> str:
        """Fetch one artifact by id and activate it (``force`` is for experiments)."""
        return self._stage(artifact_id, None, force=force)

    def active(self) -> dict[str, str]:
        return dict(self._active)

    def _stage(self, artifact_id: str, local_check: LocalCheck | None, force: bool = False) -> str:
        if artifact_id in self._active:
            return "already_active"
        try:
            envelope, data = self.hive.get(artifact_id)
            payload = ConceptPayload.from_bytes(data)
        except (HiveUnavailable, HiveRefused, PayloadError) as exc:
            return f"rejected: {exc}"
        if envelope.validation_status.value != "approved":
            return "rejected: not approved"
        if payload.encoder_id != envelope.encoder_id:
            return "rejected: payload and envelope disagree"
        try:
            self.backend.import_concept(payload, key=artifact_id, force=force)
        except EncoderMismatchError as exc:
            return f"rejected: {exc}"
        if local_check is not None and not local_check(self.backend, envelope, payload):
            self.backend.remove_import(artifact_id)
            return "rejected: local check failed"
        self._active[artifact_id] = payload.label
        self._save()
        return "activated"

    def _rollback(self, artifact_id: str) -> str:
        removed = self.backend.remove_import(artifact_id)
        self._active.pop(artifact_id, None)
        self._save()
        return "rolled_back" if removed else "not_active"

    # ----- state ----------------------------------------------------------------------
    def _save(self) -> None:
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"cursor": self._cursor, "active": self._active}))
        tmp.replace(self._state_path)

    def log(self, event: str, **fields: Any) -> None:
        self._log.write(json.dumps({"event": event, "agent": self.agent_id, **fields}) + "\n")
        self._log.flush()
