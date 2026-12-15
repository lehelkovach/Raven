"""The perception interface Raven's agents depend on.

A backend owns a frozen encoder and an incremental concept learner. Raven never
reaches inside it: a real learner is wrapped by a plug-in that lives outside this
repository and is named in configuration as ``module:factory``.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from raven.protocol import Box, ConceptPayload

Outcome = Literal["recognised", "uncertain", "unknown"]


class EncoderMismatchError(ValueError):
    """Vectors from one encoder were offered to a learner that uses another."""


@dataclass(frozen=True)
class Classification:
    """What the backend says about one region. ``label`` is None unless recognised."""

    outcome: Outcome
    label: str | None
    unit: str | None
    score: float | None


@runtime_checkable
class PerceptionBackend(Protocol):
    encoder_id: str

    def describe(self) -> dict[str, Any]:
        """Versions, hashes and settings, for the run manifest."""

    def encode(self, image_rgb: np.ndarray, box: Box) -> np.ndarray | None:
        """Embedding of one region, or None if the region cannot be encoded."""

    def teach(self, label: str, vectors: np.ndarray) -> None:
        """Learn from labelled embeddings (the budgeted supervision channel)."""

    def classify(self, vector: np.ndarray) -> Classification: ...

    def labels(self) -> tuple[str, ...]: ...

    def export_concept(self, label: str) -> ConceptPayload:
        """The concept as prototypes in this backend's embedding space."""

    def import_concept(self, payload: ConceptPayload, *, key: str, force: bool = False) -> None:
        """Add a concept received from elsewhere under ``key`` (for later removal).

        Raises EncoderMismatchError unless the payload's encoder is this backend's, or
        ``force`` is set (experiments only: it measures what a mismatch costs).
        """

    def remove_import(self, key: str) -> bool:
        """Undo one import (rollback after a revocation or a failed local check)."""


def load_backend(spec: str, *, plugin_paths: tuple[str, ...] = (), **options: Any):
    """Instantiate ``module:factory(**options)``; plug-in directories go on sys.path."""
    module_name, sep, factory_name = spec.partition(":")
    if not sep or not module_name or not factory_name:
        raise ValueError("backend must be given as 'module:factory'")
    for path in plugin_paths:
        resolved = str(Path(path).resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
    factory = getattr(importlib.import_module(module_name), factory_name)
    backend = factory(**options)
    if not isinstance(backend, PerceptionBackend):
        raise TypeError(f"{spec} did not return a PerceptionBackend")
    return backend
