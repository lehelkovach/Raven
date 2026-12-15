"""Validation worker: takes candidates out of quarantine by evidence, never by trust."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from raven.hive.client import HiveClient, HiveRefused
from raven.protocol import ArtifactEnvelope, ConceptPayload, PayloadError


@dataclass(frozen=True)
class Verdict:
    passed: bool
    metrics: dict[str, Any]


Evaluator = Callable[[ArtifactEnvelope, ConceptPayload], Verdict]


class Validator:
    def __init__(self, hive: HiveClient, suite_id: str, evaluator: Evaluator) -> None:
        self._hive = hive
        self._suite = suite_id
        self._evaluate = evaluator
        self._cursor = 0

    def run_once(self) -> list[dict[str, Any]]:
        """Evaluate every newly quarantined artifact; promote those that pass the gates."""
        updates, self._cursor = self._hive.updates(self._cursor)
        results = []
        for update in updates:
            if update.status != "quarantined":
                continue
            try:
                envelope, data = self._hive.get(update.artifact_id)
                verdict = self._evaluate(envelope, ConceptPayload.from_bytes(data))
            except (PayloadError, HiveRefused) as exc:
                verdict = Verdict(False, {"error": str(exc)})
            self._hive.evaluate(update.artifact_id, self._suite, verdict.passed, verdict.metrics)
            status = "rejected"
            if verdict.passed:
                self._hive.promote(update.artifact_id)
                status = "approved"
            results.append(
                {"artifact_id": update.artifact_id, "status": status, "metrics": verdict.metrics}
            )
        return results
