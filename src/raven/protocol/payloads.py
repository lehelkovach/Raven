"""Payload formats that are safe to accept from another agent.

A payload is plain JSON with base64 little-endian float32 arrays. Nothing here can
execute code on load: no pickle, no object arrays, no importable names.
"""

from __future__ import annotations

import base64
import json
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from raven.protocol.contracts import canonical_json

MAX_PAYLOAD_BYTES = 8 * 1024 * 1024
MAX_DIM = 16384
MAX_VECTORS = 4096


class PayloadError(ValueError):
    """The payload is malformed, oversized or not what it claims to be."""


def encode_vector(vector: np.ndarray) -> str:
    array = np.ascontiguousarray(vector, dtype="<f4")
    if array.ndim != 1:
        raise PayloadError("vector must be one-dimensional")
    return base64.b64encode(array.tobytes()).decode("ascii")


def decode_vector(text: str, dim: int) -> np.ndarray:
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise PayloadError("vector is not valid base64") from exc
    if len(raw) != 4 * dim:
        raise PayloadError(f"vector has {len(raw)} bytes, expected {4 * dim}")
    vector = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if not np.all(np.isfinite(vector)):
        raise PayloadError("vector contains non-finite values")
    return vector


class PrototypeEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vector_b64: str
    count: int = Field(ge=1)


class ConceptPayload(BaseModel):
    """A labelled concept as a set of prototypes in one encoder's embedding space.

    Several prototypes per concept are allowed because averaging a multimodal category
    into one vector can destroy it (white paper section 7.1).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal["raven.concept-prototypes.v1"] = "raven.concept-prototypes.v1"
    label: str
    encoder_id: str
    dim: int = Field(gt=0, le=MAX_DIM)
    prototypes: tuple[PrototypeEntry, ...] = Field(min_length=1, max_length=MAX_VECTORS)
    accept_threshold: float | None = None

    @model_validator(mode="after")
    def _vectors_decode(self) -> ConceptPayload:
        for entry in self.prototypes:
            decode_vector(entry.vector_b64, self.dim)
        return self

    @classmethod
    def from_vectors(
        cls,
        label: str,
        encoder_id: str,
        vectors: np.ndarray,
        counts: list[int],
        accept_threshold: float | None = None,
    ) -> ConceptPayload:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(counts):
            raise PayloadError("need one count per prototype vector")
        return cls(
            label=label,
            encoder_id=encoder_id,
            dim=int(vectors.shape[1]),
            prototypes=tuple(
                PrototypeEntry(vector_b64=encode_vector(v), count=c)
                for v, c in zip(vectors, counts, strict=True)
            ),
            accept_threshold=accept_threshold,
        )

    def vectors(self) -> np.ndarray:
        return np.stack([decode_vector(e.vector_b64, self.dim) for e in self.prototypes])

    def counts(self) -> list[int]:
        return [e.count for e in self.prototypes]

    def to_bytes(self) -> bytes:
        return canonical_json(self.model_dump(mode="json"))

    @classmethod
    def from_bytes(cls, data: bytes) -> ConceptPayload:
        if len(data) > MAX_PAYLOAD_BYTES:
            raise PayloadError("payload exceeds size limit")
        try:
            return cls.model_validate(json.loads(data.decode("utf-8")))
        except PayloadError:
            raise
        except (ValueError, UnicodeDecodeError) as exc:
            raise PayloadError(f"not a valid concept payload: {exc}") from exc
