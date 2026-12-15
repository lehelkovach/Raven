"""The three roles of E001, each run as its own operating-system process.

    python -m raven.experiments.e001.role <role-config.json>

A role talks to the others only through the hive's HTTP API. The single exception is
the raw-example baseline, whose crops are handed over as files by the orchestrator;
that channel is a control condition, not part of Raven.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from raven.agent import Agent
from raven.experiments.e001 import data
from raven.hive.client import HiveClient
from raven.hive.validator import Validator, Verdict
from raven.perception import PerceptionBackend, load_backend
from raven.protocol import ArtifactEnvelope, Box, ConceptPayload


def _backend(config: dict[str, Any]) -> PerceptionBackend:
    backend = config["backend"]
    return load_backend(
        backend["spec"], plugin_paths=tuple(backend.get("plugin_paths", ())), **backend["options"]
    )


def _hive(config: dict[str, Any]) -> HiveClient:
    return HiveClient(httpx.Client(base_url=config["hive_url"], timeout=30.0), config["token"])


def _encode(backend: PerceptionBackend, examples: list[data.Example]) -> list[np.ndarray | None]:
    return [backend.encode(e.image, e.box) for e in examples]


def _teach(backend: PerceptionBackend, examples, vectors) -> int:
    taught = 0
    for example, vector in zip(examples, vectors, strict=True):
        if vector is not None:
            backend.teach(example.category, vector[None, :])
            taught += 1
    return taught


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


# ----- sender ------------------------------------------------------------------------


def sender(config: dict[str, Any]) -> dict[str, Any]:
    work = Path(config["workdir"])
    started = time.process_time()
    backend = _backend(config)
    novel = config["novel"]
    budget = {c: config["known_budget"] for c in config["known"]} | {novel: config["novel_budget"]}
    examples = data.teaching_order(
        data.collect_budget(
            config["image_size"],
            config["objects_per_scene"],
            tuple(config["known"]) + (novel,),
            config["seeds"]["sender_train"],
            budget,
        )
    )
    agent = Agent(config["agent_id"], config["tenant_id"], backend, _hive(config), work / "state")
    registered = agent.register()
    vectors = _encode(backend, examples)
    taught = _teach(backend, examples, vectors)
    seen = set()
    for example in examples[-6:]:  # log what the learner now says about recent frames
        if example.meta.image_sha256 not in seen:
            seen.add(example.meta.image_sha256)
            agent.perceive(example.image, example.meta)

    raw_dir = Path(config["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_index = []
    for i, example in enumerate(e for e in examples if e.category == novel):
        png, inner = data.crop_png(example, config["crop_margin"])
        name = f"{i:04d}.png"
        (raw_dir / name).write_bytes(png)
        raw_index.append(
            {"file": name, "bytes": len(png), "box": [inner.x0, inner.y0, inner.x1, inner.y1]}
        )
    _write(raw_dir / "index.json", {"label": novel, "examples": raw_index})

    result: dict[str, Any] = {
        "role": "sender",
        "registered": registered,
        "taught": taught,
        "labels": list(backend.labels()),
        "backend": backend.describe(),
        "raw_examples": len(raw_index),
        "raw_bytes": sum(r["bytes"] for r in raw_index),
    }
    if novel in backend.labels():
        envelope = agent.propose_concept(
            novel,
            concept_id=f"concept:{novel}",
            evidence_count=config["novel_budget"],
            run_id=config["run_id"],
            artifact_id=config["artifact_id"],
        )
        result.update(
            proposed=True,
            artifact_id=envelope.artifact_id,
            payload_bytes=envelope.payload_bytes,
            envelope_bytes=len(envelope.canonical_bytes()),
            prototypes=len(
                ConceptPayload.from_bytes(backend.export_concept(novel).to_bytes()).prototypes
            ),
            outbox=agent.flush(),
        )
    else:
        result.update(proposed=False, reason="the learner formed no unit for the novel concept")
    result["cpu_seconds"] = round(time.process_time() - started, 3)
    agent.close()
    return result


# ----- validator ---------------------------------------------------------------------


def validator(config: dict[str, Any]) -> dict[str, Any]:
    started = time.process_time()
    backend = _backend(config)
    known = tuple(config["known"])
    pool = known + (config["novel"],) + tuple(config["distractors"])
    reference = data.teaching_order(
        data.collect_budget(
            config["image_size"],
            config["objects_per_scene"],
            known,
            config["seeds"]["validator_train"],
            {c: config["known_budget"] for c in known},
        )
    )
    _teach(backend, reference, _encode(backend, reference))
    held_out = data.collect_scenes(
        config["image_size"],
        config["objects_per_scene"],
        pool,
        config["seeds"]["validation"],
        config["validation_scenes"],
    )
    pairs = [
        (e, v) for e, v in zip(held_out, _encode(backend, held_out), strict=True) if v is not None
    ]
    gates = config["gates"]

    def known_accuracy() -> float:
        rows = [(e, v) for e, v in pairs if e.category in known]
        return sum(backend.classify(v).label == e.category for e, v in rows) / max(1, len(rows))

    def evaluate(envelope: ArtifactEnvelope, payload: ConceptPayload) -> Verdict:
        if payload.encoder_id != backend.encoder_id:
            return Verdict(False, {"reason": "validator has no compatible encoder"})
        before = known_accuracy()
        backend.import_concept(payload, key="candidate")
        try:
            target = [(e, v) for e, v in pairs if e.category == payload.label]
            others = [(e, v) for e, v in pairs if e.category != payload.label]
            recall = sum(backend.classify(v).label == payload.label for _, v in target) / max(
                1, len(target)
            )
            false_novel = sum(backend.classify(v).label == payload.label for _, v in others) / max(
                1, len(others)
            )
            after = known_accuracy()
        finally:
            backend.remove_import("candidate")
        metrics = {
            "novel_recall": round(recall, 6),
            "false_novel": round(false_novel, 6),
            "retention_drop": round(before - after, 6),
            "n_target": len(target),
            "n_other": len(others),
            "gates": gates,
        }
        passed = (
            len(target) > 0
            and recall >= gates["min_novel_recall"]
            and false_novel <= gates["max_false_novel"]
            and before - after <= gates["max_retention_drop"]
        )
        return Verdict(passed, metrics)

    results = Validator(_hive(config), config["suite_id"], evaluate).run_once()
    return {
        "role": "validator",
        "results": results,
        "backend": backend.describe(),
        "cpu_seconds": round(time.process_time() - started, 3),
    }


# ----- recipient ---------------------------------------------------------------------


def recipient(config: dict[str, Any]) -> dict[str, Any]:
    work = Path(config["workdir"])
    known = tuple(config["known"])
    pool = known + (config["novel"],) + tuple(config["distractors"])
    encoder = _backend(config)  # used only to encode; every condition gets a fresh learner
    own = data.teaching_order(
        data.collect_budget(
            config["image_size"],
            config["objects_per_scene"],
            known,
            config["seeds"]["recipient_train"],
            {c: config["known_budget"] for c in known},
        )
    )
    own_vectors = _encode(encoder, own)
    test = data.collect_scenes(
        config["image_size"],
        config["objects_per_scene"],
        pool,
        config["seeds"]["test"],
        config["test_scenes"],
    )
    test_vectors = _encode(encoder, test)
    raw_dir = Path(config["raw_dir"])
    raw = json.loads((raw_dir / "index.json").read_text())

    conditions: dict[str, Any] = {}
    for condition in config["conditions"]:
        backend = _backend(config)
        _teach(backend, own, own_vectors)  # identical initialisation in every condition
        info: dict[str, Any] = {"bytes_received": 0, "examples_received": 0, "artifacts_active": 0}
        started = time.process_time()
        if condition in ("artifact", "artifact_forced"):
            agent = Agent(
                config["agent_id"], config["tenant_id"], backend, _hive(config), work / condition
            )
            info["registered"] = agent.register()
            if condition == "artifact":
                info["updates"] = agent.sync()
            elif config.get("artifact_id"):
                info["updates"] = [
                    {"action": agent.fetch_and_import(config["artifact_id"], force=True)}
                ]
            info["artifacts_active"] = len(agent.active())
            if info["artifacts_active"]:
                info["bytes_received"] = config["artifact_bytes"]
            agent.close()
        elif condition in ("raw_matched", "raw_all"):
            limit = config["artifact_bytes"] if condition == "raw_matched" else None
            used = 0
            for item in raw["examples"]:
                if limit is not None and used + item["bytes"] > limit:
                    break
                image = data.read_png((raw_dir / item["file"]).read_bytes())
                x0, y0, x1, y1 = item["box"]
                vector = encoder.encode(image, Box(x0=x0, y0=y0, x1=x1, y1=y1))
                used += item["bytes"]
                info["examples_received"] += 1
                if vector is not None:
                    backend.teach(raw["label"], vector[None, :])
            info["bytes_received"] = used
        elif condition != "none":
            raise ValueError(f"unknown condition '{condition}'")
        info["cpu_seconds"] = round(time.process_time() - started, 3)
        info["labels"] = list(backend.labels())
        with (work / f"predictions-{condition}.jsonl").open("w", encoding="utf-8") as out:
            for example, vector in zip(test, test_vectors, strict=True):
                decision = None if vector is None else backend.classify(vector)
                out.write(
                    json.dumps(
                        {
                            "world_seed": example.world_seed,
                            "region": example.region,
                            "box": [example.box.x0, example.box.y0, example.box.x1, example.box.y1],
                            "label": None if decision is None else decision.label,
                            "outcome": "unencodable" if decision is None else decision.outcome,
                            "score": None
                            if decision is None or decision.score is None
                            else round(float(decision.score), 6),
                        }
                    )
                    + "\n"
                )
        conditions[condition] = info
    return {"role": "recipient", "conditions": conditions, "backend": encoder.describe()}


ROLES = {"sender": sender, "validator": validator, "recipient": recipient}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    config = json.loads(Path(args[0]).read_text())
    work = Path(config["workdir"])
    work.mkdir(parents=True, exist_ok=True)
    _write(work / "result.json", ROLES[config["role"]](config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
