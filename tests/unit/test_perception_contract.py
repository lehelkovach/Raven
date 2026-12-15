"""The contract every perception backend must meet, run against the FAKE backend.

The same checks are run against the real learner by the plug-in's own tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from raven.perception import EncoderMismatchError, PerceptionBackend, load_backend
from raven.protocol import Box, ConceptPayload

BOX = Box(x0=4, y0=4, x1=40, y1=40)


def image(kind: int, jitter: int = 0) -> np.ndarray:
    rng = np.random.default_rng(kind)
    base = rng.integers(0, 255, size=(8, 8, 3))
    img = np.kron(base, np.ones((6, 6, 1))).astype(np.int64)
    img += np.random.default_rng(1000 + jitter).integers(-6, 6, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def vectors(backend, kind: int, n: int, start: int = 0) -> np.ndarray:
    return np.stack([backend.encode(image(kind, start + i), BOX) for i in range(n)])


@pytest.fixture
def make():
    return lambda **kw: load_backend("raven.perception.fake:make_fake_backend", **kw)


def test_loader_checks_the_spec_and_the_interface(make):
    assert isinstance(make(), PerceptionBackend)
    with pytest.raises(ValueError):
        load_backend("no_colon")
    with pytest.raises(TypeError):
        load_backend("builtins:dict")


def test_encoding_is_deterministic_and_normalised(make):
    a, b = make(), make()
    va, vb = a.encode(image(1), BOX), b.encode(image(1), BOX)
    assert np.array_equal(va, vb)
    assert abs(float(np.linalg.norm(va)) - 1.0) < 1e-5
    assert a.encode(image(1), Box(x0=0, y0=0, x1=1, y1=1)) is None


def test_teach_then_classify_with_an_unknown_outcome(make):
    backend = make()
    assert backend.classify(backend.encode(image(1), BOX)).outcome == "unknown"
    backend.teach("dax", vectors(backend, 1, 5))
    backend.teach("wug", vectors(backend, 2, 5))
    assert backend.classify(backend.encode(image(1, 50), BOX)).label == "dax"
    assert backend.classify(backend.encode(image(2, 50), BOX)).label == "wug"
    stranger = backend.classify(backend.encode(image(3, 50), BOX))
    assert stranger.outcome == "unknown" and stranger.label is None
    assert backend.labels() == ("dax", "wug")


def test_a_concept_moves_between_instances_as_a_plain_payload(make):
    sender, recipient = make(), make()
    sender.teach("dax", vectors(sender, 1, 5))
    payload = ConceptPayload.from_bytes(sender.export_concept("dax").to_bytes())
    assert payload.encoder_id == sender.encoder_id
    probe = recipient.encode(image(1, 77), BOX)
    assert recipient.classify(probe).label is None
    recipient.import_concept(payload, key="art-1")
    assert recipient.classify(probe).label == "dax"
    assert "dax" in recipient.labels()


def test_import_can_be_rolled_back(make):
    sender, recipient = make(), make()
    sender.teach("dax", vectors(sender, 1, 5))
    recipient.teach("wug", vectors(recipient, 2, 5))
    recipient.import_concept(sender.export_concept("dax"), key="art-1")
    assert recipient.remove_import("art-1") is True
    assert recipient.remove_import("art-1") is False
    assert recipient.classify(recipient.encode(image(1, 77), BOX)).label is None
    assert recipient.classify(recipient.encode(image(2, 77), BOX)).label == "wug"


def test_other_encoder_versions_are_refused_unless_forced(make):
    sender, recipient = make(version="1"), make(version="2")
    sender.teach("dax", vectors(sender, 1, 5))
    payload = sender.export_concept("dax")
    with pytest.raises(EncoderMismatchError):
        recipient.import_concept(payload, key="art-1")
    recipient.import_concept(payload, key="art-1", force=True)
    # Forced import "works" mechanically; the vectors are simply not comparable.
    assert recipient.classify(recipient.encode(image(1, 77), BOX)).label is None
