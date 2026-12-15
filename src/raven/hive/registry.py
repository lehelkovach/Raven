"""Durable artifact registry: SQLite metadata, content-addressed payload files.

Every artifact version is immutable. Status changes are appended to an event log whose
sequence number is the cursor of the update stream; nothing is ever deleted, a
revocation is a tombstone.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from raven.protocol import (
    ArtifactEnvelope,
    ArtifactKind,
    CapabilityManifest,
    ConceptPayload,
    PayloadError,
    Scope,
    ValidationStatus,
    sha256_hex,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    source_agent TEXT NOT NULL,
    concept_id TEXT,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    envelope TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS concept_version
    ON artifacts (tenant_id, concept_id, version) WHERE concept_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_id TEXT NOT NULL,
    status TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT,
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_id TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    validator TEXT NOT NULL,
    passed INTEGER NOT NULL,
    metrics TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    manifest TEXT NOT NULL
);
"""


class Role(StrEnum):
    AGENT = "agent"
    VALIDATOR = "validator"


@dataclass(frozen=True)
class Credential:
    """Who a bearer token is. Scoped to one tenant."""

    principal: str
    tenant_id: str
    role: Role


class RegistryError(Exception):
    """Base for registry refusals; ``status`` is the HTTP status the service returns."""

    status = 400


class Conflict(RegistryError):
    status = 409


class Invalid(RegistryError):
    status = 422


class Forbidden(RegistryError):
    status = 403


class NotFound(RegistryError):
    status = 404


class Gone(RegistryError):
    status = 410


@dataclass(frozen=True)
class Event:
    seq: int
    artifact_id: str
    status: ValidationStatus
    envelope: ArtifactEnvelope


class Registry:
    def __init__(self, db_path: Path | str, payload_dir: Path | str) -> None:
        self._payload_dir = Path(payload_dir)
        self._payload_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ----- agents -------------------------------------------------------------------
    def register(self, who: Credential, manifest: CapabilityManifest) -> None:
        if manifest.agent_id != who.principal or manifest.tenant_id != who.tenant_id:
            raise Forbidden("a manifest can only be registered by its own agent")
        with self._lock:
            self._db.execute(
                "INSERT INTO agents VALUES (?, ?, ?) ON CONFLICT(agent_id) DO UPDATE SET "
                "tenant_id = excluded.tenant_id, manifest = excluded.manifest",
                (manifest.agent_id, manifest.tenant_id, manifest.model_dump_json()),
            )

    def manifest(self, agent_id: str) -> CapabilityManifest | None:
        row = self._db.execute(
            "SELECT manifest FROM agents WHERE agent_id = ?", (agent_id,)
        ).fetchone()
        return None if row is None else CapabilityManifest.model_validate_json(row["manifest"])

    # ----- publication --------------------------------------------------------------
    def publish(
        self, who: Credential, envelope: ArtifactEnvelope, payload: bytes
    ) -> tuple[ArtifactEnvelope, bool]:
        """Store a candidate in quarantine. Returns (stored envelope, created)."""
        if who.role is not Role.AGENT:
            raise Forbidden("only agents publish")
        if envelope.source_agent != who.principal or envelope.tenant_id != who.tenant_id:
            raise Forbidden("an agent publishes only as itself, in its own tenant")
        self._check_payload(envelope, payload)
        key = envelope.idempotency_key()
        with self._lock:
            existing = self._row_by_key(key)
            if existing is not None:
                return self._envelope(existing), False
            if self._row(envelope.artifact_id) is not None:
                raise Conflict("artifact_id exists with different content; versions are immutable")
            self._check_lineage(envelope)
            stored = envelope.with_status(ValidationStatus.QUARANTINED)
            self._write_payload(envelope.payload_sha256, payload)
            try:
                self._db.execute("BEGIN IMMEDIATE")
                self._db.execute(
                    "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        stored.artifact_id,
                        key,
                        stored.tenant_id,
                        stored.scope.value,
                        stored.source_agent,
                        stored.concept_id,
                        stored.version,
                        stored.validation_status.value,
                        stored.model_dump_json(),
                    ),
                )
                self._append_event(stored.artifact_id, stored.validation_status, who.principal)
                self._db.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                self._db.execute("ROLLBACK")
                raise Conflict(
                    "this concept version already exists; versions are immutable"
                ) from exc
            return stored, True

    def _check_payload(self, envelope: ArtifactEnvelope, payload: bytes) -> None:
        if len(payload) != envelope.payload_bytes:
            raise Invalid("payload length does not match the envelope")
        if sha256_hex(payload) != envelope.payload_sha256:
            raise Invalid("payload hash does not match the envelope")
        if envelope.kind is not ArtifactKind.CONCEPT:
            raise Invalid(f"artifact kind '{envelope.kind.value}' is not accepted yet")
        if envelope.concept_id is None:
            raise Invalid("a concept artifact needs a concept_id")
        try:
            concept = ConceptPayload.from_bytes(payload)
        except PayloadError as exc:
            raise Invalid(f"payload refused: {exc}") from exc
        if concept.encoder_id != envelope.encoder_id:
            raise Invalid("payload and envelope name different encoders")

    def _check_lineage(self, envelope: ArtifactEnvelope) -> None:
        if envelope.version == 1:
            if envelope.parent_versions:
                raise Invalid("version 1 has no parents")
            return
        if not envelope.parent_versions:
            raise Invalid("a later version must name its parent version(s)")
        for parent_id in envelope.parent_versions:
            parent = self._row(parent_id)
            if (
                parent is None
                or parent["tenant_id"] != envelope.tenant_id
                or parent["concept_id"] != envelope.concept_id
                or parent["version"] >= envelope.version
            ):
                raise Invalid(
                    f"parent version '{parent_id}' is not an earlier version of this concept"
                )

    # ----- retrieval ----------------------------------------------------------------
    def get(self, who: Credential, artifact_id: str) -> tuple[ArtifactEnvelope, bytes]:
        row = self._row(artifact_id)
        if row is None or not self._may_read(who, row):
            raise NotFound("no such artifact")
        envelope = self._envelope(row)
        if envelope.validation_status is ValidationStatus.REVOKED:
            raise Gone("artifact was revoked")
        return envelope, self._read_payload(envelope.payload_sha256)

    def envelope(self, who: Credential, artifact_id: str) -> ArtifactEnvelope:
        row = self._row(artifact_id)
        if row is None or not self._may_read(who, row):
            raise NotFound("no such artifact")
        return self._envelope(row)

    @staticmethod
    def _may_read(who: Credential, row: sqlite3.Row) -> bool:
        """Scopes are access boundaries. A refusal looks exactly like absence."""
        same_tenant = row["tenant_id"] == who.tenant_id
        if who.role is Role.VALIDATOR:
            return same_tenant
        if row["source_agent"] == who.principal and same_tenant:
            return True
        if row["status"] not in (ValidationStatus.APPROVED.value, ValidationStatus.REVOKED.value):
            return False
        scope = Scope(row["scope"])
        if scope is Scope.INDIVIDUAL:
            return False
        if scope is Scope.FLEET:
            return same_tenant
        return True

    def updates(self, who: Credential, cursor: int, limit: int = 100) -> tuple[list[Event], int]:
        """Status events after ``cursor`` this caller may see and can use."""
        manifest = None
        if who.role is Role.AGENT:
            manifest = self.manifest(who.principal)
            if manifest is None:
                raise Conflict("register a capability manifest before polling for updates")
        rows = self._db.execute(
            "SELECT e.seq, e.status AS event_status, a.* FROM events e "
            "JOIN artifacts a ON a.artifact_id = e.artifact_id WHERE e.seq > ? ORDER BY e.seq "
            "LIMIT ?",
            (cursor, limit),
        ).fetchall()
        events: list[Event] = []
        last = cursor
        for row in rows:
            last = row["seq"]
            status = ValidationStatus(row["event_status"])
            if manifest is not None and status not in (
                ValidationStatus.APPROVED,
                ValidationStatus.REVOKED,
            ):
                continue
            if not self._may_read(who, row):
                continue
            envelope = self._envelope(row)
            if manifest is not None and not manifest.accepts(envelope):
                continue
            events.append(Event(row["seq"], row["artifact_id"], status, envelope))
        return events, last

    # ----- validation ---------------------------------------------------------------
    def evaluate(
        self,
        who: Credential,
        artifact_id: str,
        suite_id: str,
        passed: bool,
        metrics: dict[str, Any],
    ) -> ArtifactEnvelope:
        row = self._validator_row(who, artifact_id)
        with self._lock:
            self._db.execute(
                "INSERT INTO evaluations (artifact_id, suite_id, validator, passed, metrics, at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    artifact_id,
                    suite_id,
                    who.principal,
                    int(passed),
                    json.dumps(metrics),
                    time.time(),
                ),
            )
            if not passed and row["status"] == ValidationStatus.QUARANTINED.value:
                return self._set_status(row, ValidationStatus.REJECTED, who.principal, suite_id)
        return self._envelope(row)

    def evaluations(self, who: Credential, artifact_id: str) -> list[dict[str, Any]]:
        self._validator_row(who, artifact_id)
        rows = self._db.execute(
            "SELECT suite_id, validator, passed, metrics FROM evaluations WHERE artifact_id = ? "
            "ORDER BY id",
            (artifact_id,),
        ).fetchall()
        return [
            {
                "suite_id": r["suite_id"],
                "validator": r["validator"],
                "passed": bool(r["passed"]),
                "metrics": json.loads(r["metrics"]),
            }
            for r in rows
        ]

    def promote(self, who: Credential, artifact_id: str) -> ArtifactEnvelope:
        row = self._validator_row(who, artifact_id)
        with self._lock:
            if row["status"] != ValidationStatus.QUARANTINED.value:
                raise Conflict(f"only a quarantined artifact can be promoted (is {row['status']})")
            verdicts = self._db.execute(
                "SELECT passed FROM evaluations WHERE artifact_id = ?", (artifact_id,)
            ).fetchall()
            if not verdicts or not all(v["passed"] for v in verdicts):
                raise Conflict("promotion needs recorded evaluations, all passing")
            return self._set_status(row, ValidationStatus.APPROVED, who.principal, None)

    def revoke(self, who: Credential, artifact_id: str, reason: str) -> ArtifactEnvelope:
        row = self._validator_row(who, artifact_id)
        with self._lock:
            if row["status"] == ValidationStatus.REVOKED.value:
                return self._envelope(row)
            return self._set_status(row, ValidationStatus.REVOKED, who.principal, reason)

    def _validator_row(self, who: Credential, artifact_id: str) -> sqlite3.Row:
        if who.role is not Role.VALIDATOR:
            raise Forbidden("validator role required")
        row = self._row(artifact_id)
        if row is None or row["tenant_id"] != who.tenant_id:
            raise NotFound("no such artifact")
        return row

    def _set_status(
        self, row: sqlite3.Row, status: ValidationStatus, actor: str, reason: str | None
    ) -> ArtifactEnvelope:
        envelope = self._envelope(row).with_status(status)
        self._db.execute("BEGIN IMMEDIATE")
        self._db.execute(
            "UPDATE artifacts SET status = ?, envelope = ? WHERE artifact_id = ?",
            (status.value, envelope.model_dump_json(), envelope.artifact_id),
        )
        self._append_event(envelope.artifact_id, status, actor, reason)
        self._db.execute("COMMIT")
        return envelope

    # ----- storage ------------------------------------------------------------------
    def _append_event(
        self, artifact_id: str, status: ValidationStatus, actor: str, reason: str | None = None
    ) -> None:
        self._db.execute(
            "INSERT INTO events (artifact_id, status, actor, reason, at) VALUES (?, ?, ?, ?, ?)",
            (artifact_id, status.value, actor, reason, time.time()),
        )

    def _row(self, artifact_id: str) -> sqlite3.Row | None:
        return self._db.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchone()

    def _row_by_key(self, key: str) -> sqlite3.Row | None:
        return self._db.execute(
            "SELECT * FROM artifacts WHERE idempotency_key = ?", (key,)
        ).fetchone()

    @staticmethod
    def _envelope(row: sqlite3.Row) -> ArtifactEnvelope:
        return ArtifactEnvelope.model_validate_json(row["envelope"])

    def _write_payload(self, digest: str, payload: bytes) -> None:
        path = self._payload_dir / digest
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(path)

    def _read_payload(self, digest: str) -> bytes:
        data = (self._payload_dir / digest).read_bytes()
        if sha256_hex(data) != digest:
            raise RegistryError("stored payload failed its integrity check")
        return data
