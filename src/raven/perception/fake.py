"""FAKE perception backend. For tests only; never for a reported result.

The "encoder" is a fixed random projection of a downsampled crop, and the "learner"
is a mean prototype per label with a cosine threshold. It exists so that hive, agent
and experiment plumbing can be tested without model weights. It says nothing about
perceptual learning.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from raven.perception.backend import Classification, EncoderMismatchError
from raven.protocol import Box, ConceptPayload

_SIDE = 8


class FakeBackend:
    def __init__(self, version: str = "1", dim: int = 16, threshold: float = 0.9) -> None:
        self.encoder_id = f"fake-encoder@{version}"
        self._dim = dim
        self._threshold = threshold
        seed = int.from_bytes(version.encode("utf-8")[:4].ljust(4, b"\0"), "little")
        self._projection = np.random.default_rng(seed).normal(size=(dim, _SIDE * _SIDE * 3))
        self._own: dict[str, tuple[np.ndarray, int]] = {}
        self._imports: dict[str, tuple[str, np.ndarray, list[int]]] = {}

    def describe(self) -> dict[str, Any]:
        return {"backend": "FAKE (tests only)", "encoder_id": self.encoder_id, "dim": self._dim}

    def encode(self, image_rgb: np.ndarray, box: Box) -> np.ndarray | None:
        crop = image_rgb[box.y0 : box.y1, box.x0 : box.x1]
        if crop.shape[0] < 2 or crop.shape[1] < 2:
            return None
        ys = np.linspace(0, crop.shape[0] - 1, _SIDE).astype(int)
        xs = np.linspace(0, crop.shape[1] - 1, _SIDE).astype(int)
        small = crop[np.ix_(ys, xs)].astype(np.float64).reshape(-1) / 255.0
        vector = self._projection @ (small - small.mean())
        norm = float(np.linalg.norm(vector))
        return None if norm == 0 else (vector / norm).astype(np.float32)

    def teach(self, label: str, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float64).reshape(-1, self._dim)
        total, count = self._own.get(label, (np.zeros(self._dim), 0))
        self._own[label] = (total + vectors.sum(axis=0), count + len(vectors))

    def _prototypes(self) -> list[tuple[str, str, np.ndarray]]:
        rows = [
            (label, f"own:{label}", total / count) for label, (total, count) in self._own.items()
        ]
        for key, (label, vectors, _) in self._imports.items():
            rows += [(label, f"{key}:{i}", v) for i, v in enumerate(vectors)]
        return rows

    def classify(self, vector: np.ndarray) -> Classification:
        rows = self._prototypes()
        if not rows:
            return Classification("unknown", None, None, None)
        x = np.asarray(vector, dtype=np.float64)
        scores = [
            float(p @ x / (np.linalg.norm(p) * np.linalg.norm(x) + 1e-12)) for _, _, p in rows
        ]
        best = int(np.argmax(scores))
        if scores[best] < self._threshold:
            return Classification("unknown", None, rows[best][1], scores[best])
        return Classification("recognised", rows[best][0], rows[best][1], scores[best])

    def labels(self) -> tuple[str, ...]:
        return tuple(sorted(set(self._own) | {label for label, _, _ in self._imports.values()}))

    def export_concept(self, label: str) -> ConceptPayload:
        total, count = self._own[label]
        return ConceptPayload.from_vectors(
            label, self.encoder_id, (total / count)[None, :], [count], self._threshold
        )

    def import_concept(self, payload: ConceptPayload, *, key: str, force: bool = False) -> None:
        if payload.encoder_id != self.encoder_id and not force:
            raise EncoderMismatchError(
                f"payload is in {payload.encoder_id}, this backend uses {self.encoder_id}"
            )
        if payload.dim != self._dim:
            raise EncoderMismatchError("payload dimension differs from this backend's")
        self._imports[key] = (payload.label, payload.vectors().astype(np.float64), payload.counts())

    def remove_import(self, key: str) -> bool:
        return self._imports.pop(key, None) is not None


def make_fake_backend(**options: Any) -> FakeBackend:
    return FakeBackend(**options)
