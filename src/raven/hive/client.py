"""Agent-side access to the hive: a thin HTTP client and a durable outbox."""

from __future__ import annotations

import base64
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from raven.protocol import ArtifactEnvelope, CapabilityManifest, sha256_hex


class HiveUnavailable(RuntimeError):
    """The hive could not be reached or answered with a server error."""


class HiveRefused(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"hive refused ({status}): {detail}")
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class Update:
    seq: int
    artifact_id: str
    status: str
    envelope: ArtifactEnvelope


class HiveClient:
    def __init__(self, http: httpx.Client, token: str) -> None:
        self._http = http
        self._headers = {"Authorization": f"Bearer {token}"}

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, headers=self._headers, **kwargs)
        except httpx.HTTPError as exc:
            raise HiveUnavailable(type(exc).__name__) from None
        if response.status_code >= 500:
            raise HiveUnavailable(f"HTTP {response.status_code}")
        if response.status_code >= 400:
            try:
                detail = str(response.json().get("detail"))
            except ValueError:
                detail = response.text[:200]
            raise HiveRefused(response.status_code, detail)
        return response.json()

    def register(self, manifest: CapabilityManifest) -> None:
        self._call("POST", "/v1/agents/register", json=manifest.model_dump(mode="json"))

    def publish(self, envelope: ArtifactEnvelope, payload: bytes) -> dict[str, Any]:
        body = {
            "envelope": envelope.model_dump(mode="json"),
            "payload_b64": base64.b64encode(payload).decode("ascii"),
        }
        return self._call("POST", "/v1/artifacts", json=body)

    def get(self, artifact_id: str) -> tuple[ArtifactEnvelope, bytes]:
        body = self._call("GET", f"/v1/artifacts/{artifact_id}")
        envelope = ArtifactEnvelope.model_validate(body["envelope"])
        payload = base64.b64decode(body["payload_b64"].encode("ascii"), validate=True)
        if sha256_hex(payload) != envelope.payload_sha256 or len(payload) != envelope.payload_bytes:
            raise HiveRefused(502, "payload does not match its envelope hash")
        return envelope, payload

    def updates(self, cursor: int) -> tuple[list[Update], int]:
        body = self._call("GET", "/v1/updates", params={"cursor": cursor})
        events = [
            Update(
                e["seq"],
                e["artifact_id"],
                e["status"],
                ArtifactEnvelope.model_validate(e["envelope"]),
            )
            for e in body["events"]
        ]
        return events, int(body["cursor"])

    def evaluate(self, artifact_id: str, suite_id: str, passed: bool, metrics: dict[str, Any]):
        body = {
            "artifact_id": artifact_id,
            "suite_id": suite_id,
            "passed": passed,
            "metrics": metrics,
        }
        return self._call("POST", "/v1/evaluations", json=body)

    def promote(self, artifact_id: str) -> dict[str, Any]:
        return self._call("POST", "/v1/promotions", json={"artifact_id": artifact_id})

    def revoke(self, artifact_id: str, reason: str) -> dict[str, Any]:
        return self._call(
            "POST", "/v1/revocations", json={"artifact_id": artifact_id, "reason": reason}
        )

    def concept(self, concept_id: str) -> dict[str, Any]:
        return self._call("GET", f"/v1/concepts/{concept_id}")


class Outbox:
    """Candidates wait here until the hive has them. Survives restarts.

    Publication is idempotent on the hive, so resending after a lost reply is safe.
    """

    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(str(path), isolation_level=None)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS outbox (key TEXT PRIMARY KEY, envelope TEXT NOT NULL, "
            "payload BLOB NOT NULL, state TEXT NOT NULL, detail TEXT)"
        )

    def close(self) -> None:
        self._db.close()

    def enqueue(self, envelope: ArtifactEnvelope, payload: bytes) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO outbox VALUES (?, ?, ?, 'pending', NULL)",
            (envelope.idempotency_key(), envelope.model_dump_json(), payload),
        )

    def pending(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM outbox WHERE state = 'pending'").fetchone()[0]

    def states(self) -> dict[str, str]:
        rows = self._db.execute("SELECT envelope, state FROM outbox").fetchall()
        return {json.loads(envelope)["artifact_id"]: state for envelope, state in rows}

    def flush(self, hive: HiveClient) -> dict[str, int]:
        """Try to send everything pending. Never raises for an unreachable hive."""
        result = {"sent": 0, "refused": 0, "waiting": 0}
        rows = self._db.execute(
            "SELECT key, envelope, payload FROM outbox WHERE state = 'pending' ORDER BY rowid"
        ).fetchall()
        for key, envelope_json, payload in rows:
            try:
                hive.publish(ArtifactEnvelope.model_validate_json(envelope_json), bytes(payload))
            except HiveUnavailable:
                result["waiting"] += 1
                continue
            except HiveRefused as exc:
                self._db.execute(
                    "UPDATE outbox SET state = 'refused', detail = ? WHERE key = ?", (str(exc), key)
                )
                result["refused"] += 1
                continue
            self._db.execute("UPDATE outbox SET state = 'sent' WHERE key = ?", (key,))
            result["sent"] += 1
        return result
