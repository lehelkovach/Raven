"""E001 orchestrator.

    python -m raven.experiments.e001 --config configs/e001.yaml --seed 42

For each seed it starts a hive process, runs the sender, the validator and the
recipient as separate processes, scores the recipient's predictions against truth it
alone holds, and writes ``manifest.json`` and ``metrics.jsonl`` under
``<out>/seed-NNNN/``. A summary over all seeds found in ``<out>`` follows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
import uuid
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx

from raven.experiments.e001 import data
from raven.experiments.e001.config import E001Config, load_config
from raven.experiments.e001.report import render, summarise
from raven.protocol import canonical_json, sha256_hex

REPO = Path(__file__).resolve().parents[4]
SAME = ("none", "artifact", "raw_matched", "raw_all")
DIFFERENT = ("none", "artifact", "artifact_forced", "raw_matched", "raw_all")
DETERMINISTIC = (
    "seed",
    "encoders",
    "condition",
    "n_novel",
    "n_known",
    "n_distractor",
    "novel_accuracy",
    "known_accuracy",
    "distractor_labelled",
    "false_novel",
    "bytes_received",
    "examples_received",
    "artifacts_active",
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _environment() -> dict[str, Any]:
    packages = {}
    for name in (
        "numpy",
        "pybullet",
        "pydantic",
        "fastapi",
        "httpx",
        "pillow",
        "torch",
        "ultralytics",
        "opencv-python-headless",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    lock = REPO / "uv.lock"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "uv_lock_sha256": sha256_hex(lock.read_bytes()) if lock.exists() else None,
        "raven_revision": _git("rev-parse", "HEAD"),
        "raven_dirty": bool(_git("status", "--porcelain")),
    }


def _run_role(config: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    work = Path(config["workdir"])
    work.mkdir(parents=True, exist_ok=True)
    path = work / "role.json"
    path.write_text(json.dumps(config, indent=2))
    path.chmod(0o600)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    with (work / "stdout.log").open("w") as log:
        done = subprocess.run(
            [sys.executable, "-m", "raven.experiments.e001.role", str(path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=run_dir,
        )
    path.unlink()  # it held a bearer token
    if done.returncode != 0:
        tail = (work / "stdout.log").read_text()[-600:]
        raise RuntimeError(f"role {config['role']} failed: {tail}")
    return json.loads((work / "result.json").read_text())


def _score(predictions: Path, truth: dict[tuple[int, int], tuple[str, list[int]]], split) -> dict:
    novel = split["novel"][0]
    counts = {"novel": [0, 0], "known": [0, 0], "distractor": [0, 0], "false_novel": [0, 0]}
    seen = 0
    for line in predictions.read_text().splitlines():
        row = json.loads(line)
        category, box = truth[(row["world_seed"], row["region"])]
        if box != row["box"]:
            raise RuntimeError("recipient and evaluator disagree about a test region")
        seen += 1
        if category == novel:
            counts["novel"][0] += row["label"] == novel
            counts["novel"][1] += 1
        else:
            counts["false_novel"][0] += row["label"] == novel
            counts["false_novel"][1] += 1
            if category in split["known"]:
                counts["known"][0] += row["label"] == category
                counts["known"][1] += 1
            else:
                counts["distractor"][0] += row["label"] is not None
                counts["distractor"][1] += 1
    if seen != len(truth):
        raise RuntimeError("recipient did not predict every test region")

    def rate(key: str) -> float | None:
        hit, total = counts[key]
        return round(hit / total, 6) if total else None

    return {
        "n_novel": counts["novel"][1],
        "n_known": counts["known"][1],
        "n_distractor": counts["distractor"][1],
        "novel_accuracy": rate("novel"),
        "known_accuracy": rate("known"),
        "distractor_labelled": rate("distractor"),
        "false_novel": rate("false_novel"),
    }


def run_seed(cfg: E001Config, seed: int, out: Path, config_path: Path) -> dict[str, Any]:
    run_dir = out / f"seed-{seed:04d}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    split = data.split_categories(cfg.categories, seed, cfg.known, cfg.distractors)
    seeds = {role: data.first_seed(seed, role) for role in data.ROLE_OFFSETS}
    run_id = f"e001-seed-{seed}"
    tenant = f"e001-s{seed}-{uuid.uuid4().hex[:8]}"
    artifact_id = f"{run_id}-novel-v1"
    tokens = {name: secrets.token_urlsafe(24) for name in ("agent-a", "agent-b", "validator")}
    port = _free_port()
    hive_url = f"http://127.0.0.1:{port}"
    manifest: dict[str, Any] = {
        "experiment": "e001",
        "seed": seed,
        "run_id": run_id,
        "status": "running",
        "command": f"python -m raven.experiments.e001 --config {config_path} --seed {seed}",
        "config": cfg.model_dump(mode="json", exclude={"memory": {"admin_secret"}}),
        "config_sha256": sha256_hex(config_path.read_bytes()),
        "split": split,
        "world_seed_ranges": seeds,
        "environment": _environment(),
        "memory_index": {"kind": cfg.memory.kind},
    }
    memory: dict[str, Any] = {"kind": cfg.memory.kind}
    hive = None
    started = time.time()
    try:
        if cfg.memory.kind == "ksg":
            from raven.adapters.ksg import owner_id

            minted = httpx.post(
                f"{cfg.memory.url}/api/auth/tokens",
                json={"ownerUserId": owner_id(tenant)},
                headers={"X-KSG-Admin": cfg.memory.admin_secret or ""},
                timeout=15,
            )
            minted.raise_for_status()
            memory.update(url=cfg.memory.url, tenant_tokens={tenant: minted.json()["token"]})
            health = httpx.get(f"{cfg.memory.url}/health", timeout=15).json()
            manifest["memory_index"].update(
                service=health.get("service"), version=health.get("version"), url=cfg.memory.url
            )
        hive_config = run_dir / "hive" / "hive.json"
        hive_config.parent.mkdir()
        hive_config.write_text(
            json.dumps(
                {
                    "db": str(run_dir / "hive" / "registry.sqlite"),
                    "payload_dir": str(run_dir / "hive" / "payloads"),
                    "port": port,
                    "memory": memory,
                    "credentials": {
                        tokens["agent-a"]: {
                            "principal": "agent-a",
                            "tenant_id": tenant,
                            "role": "agent",
                        },
                        tokens["agent-b"]: {
                            "principal": "agent-b",
                            "tenant_id": tenant,
                            "role": "agent",
                        },
                        tokens["validator"]: {
                            "principal": "validator-1",
                            "tenant_id": tenant,
                            "role": "validator",
                        },
                    },
                }
            )
        )
        hive_config.chmod(0o600)
        with (run_dir / "hive" / "stdout.log").open("w") as log:
            hive = subprocess.Popen(
                [sys.executable, "-m", "raven.hive.server", "--config", str(hive_config)],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        for _ in range(100):
            try:
                if httpx.get(f"{hive_url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            raise RuntimeError("hive did not start")

        backend = cfg.backend.model_dump(mode="json")
        common = {
            "hive_url": hive_url,
            "tenant_id": tenant,
            "run_id": run_id,
            "image_size": cfg.image_size,
            "objects_per_scene": cfg.objects_per_scene,
            "known": list(split["known"]),
            "novel": split["novel"][0],
            "distractors": list(split["distractors"]),
            "known_budget": cfg.known_budget,
            "novel_budget": cfg.novel_budget,
            "seeds": seeds,
            "crop_margin": cfg.crop_margin,
            "raw_dir": str(run_dir / "raw-baseline-channel"),
        }
        sent = _run_role(
            common
            | {
                "role": "sender",
                "workdir": str(run_dir / "sender"),
                "agent_id": "agent-a",
                "token": tokens["agent-a"],
                "backend": backend,
                "artifact_id": artifact_id,
            },
            run_dir,
        )
        validated = _run_role(
            common
            | {
                "role": "validator",
                "workdir": str(run_dir / "validator"),
                "token": tokens["validator"],
                "backend": backend,
                "suite_id": f"{run_id}-held-out",
                "validation_scenes": cfg.validation_scenes,
                "gates": cfg.gates.model_dump(),
            },
            run_dir,
        )
        verdicts = validated["results"]
        validation = verdicts[0]["status"] if verdicts else "nothing_to_validate"
        artifact_bytes = sent.get("payload_bytes", 0)
        settings = [("same", backend, SAME)]
        if cfg.mismatch_options:
            other = dict(backend, options=backend["options"] | cfg.mismatch_options)
            settings.append(("different", other, DIFFERENT))
        received = {}
        for name, role_backend, conditions in settings:
            received[name] = _run_role(
                common
                | {
                    "role": "recipient",
                    "workdir": str(run_dir / f"recipient-{name}"),
                    "agent_id": "agent-b",
                    "token": tokens["agent-b"],
                    "backend": role_backend,
                    "conditions": list(conditions),
                    "test_scenes": cfg.test_scenes,
                    "artifact_bytes": artifact_bytes,
                    "artifact_id": artifact_id if validation == "approved" else None,
                },
                run_dir,
            )

        # The evaluator alone knows what each test region is.
        pool = split["known"] + split["novel"] + split["distractors"]
        truth = {
            (e.world_seed, e.region): (e.category, [e.box.x0, e.box.y0, e.box.x1, e.box.y1])
            for e in data.collect_scenes(
                cfg.image_size, cfg.objects_per_scene, pool, seeds["test"], cfg.test_scenes
            )
        }
        rows = []
        for name, _, conditions in settings:
            for condition in conditions:
                info = received[name]["conditions"][condition]
                path = run_dir / f"recipient-{name}" / f"predictions-{condition}.jsonl"
                rows.append(
                    {"seed": seed, "encoders": name, "condition": condition}
                    | _score(path, truth, split)
                    | {
                        "bytes_received": info["bytes_received"],
                        "examples_received": info["examples_received"],
                        "artifacts_active": info["artifacts_active"],
                        "cpu_seconds": info["cpu_seconds"],
                    }
                )
        (run_dir / "metrics.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        )
        concept = None
        if sent.get("proposed"):
            response = httpx.get(
                f"{hive_url}/v1/concepts/concept:{split['novel'][0]}",
                headers={"Authorization": f"Bearer {tokens['validator']}"},
                timeout=15,
            )
            concept = (
                response.json() if response.status_code == 200 else {"http": response.status_code}
            )
        digest = hashlib.sha256()
        for row in rows:
            digest.update(canonical_json({k: row[k] for k in DETERMINISTIC}))
        manifest.update(
            status="complete",
            proposed=bool(sent.get("proposed")),
            validation=validation,
            validation_metrics=verdicts[0]["metrics"] if verdicts else None,
            sender={k: v for k, v in sent.items() if k != "role"},
            encoders={name: received[name]["backend"] for name, _, _ in settings},
            encoder_ids={
                "sender": sent["backend"]["encoder_id"],
                **{
                    f"recipient_{name}": received[name]["backend"]["encoder_id"]
                    for name, _, _ in settings
                },
            },
            memory_concept=concept,
            metrics_sha256=digest.hexdigest(),
        )
    except Exception as exc:  # noqa: BLE001 - a failed seed is recorded, not hidden
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:1500])
    finally:
        if hive is not None:
            hive.terminate()
            hive.wait(timeout=20)
        hive_json = run_dir / "hive" / "hive.json"
        if hive_json.exists():
            hive_json.unlink()  # it held bearer tokens
    manifest["wall_seconds"] = round(time.time() - started, 1)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _seeds(args: argparse.Namespace) -> list[int]:
    seeds = list(args.seed or [])
    if args.seeds:
        first, _, last = args.seeds.partition("-")
        seeds += list(range(int(first), int(last or first) + 1))
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m raven.experiments.e001")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append", help="run seed (repeatable)")
    parser.add_argument("--seeds", help="inclusive range of run seeds, e.g. 0-19")
    parser.add_argument("--out", default="runs/e001")
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for seed in _seeds(args):
        manifest = run_seed(cfg, seed, out, config_path)
        failures += manifest["status"] != "complete"
        print(
            f"seed {seed}: {manifest['status']} validation={manifest.get('validation')} "
            f"metrics={str(manifest.get('metrics_sha256'))[:12]} {manifest['wall_seconds']}s"
            + (f" error={manifest.get('error')}" if manifest["status"] != "complete" else ""),
            flush=True,
        )
    print(render(summarise(out)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
