"""E001 end to end with FAKE perception and memory: isolated processes, validation,
scoring and reproducibility. No number produced here is a result."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pybullet")

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "e001.fake.yaml"


def run(out: Path, *seeds: int) -> subprocess.CompletedProcess:
    args = [
        sys.executable,
        "-m",
        "raven.experiments.e001",
        "--config",
        str(CONFIG),
        "--out",
        str(out),
    ]
    for seed in seeds:
        args += ["--seed", str(seed)]
    return subprocess.run(args, capture_output=True, text=True, cwd=REPO)


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    out = tmp_path_factory.mktemp("e001-a")
    done = run(out, 3, 4)
    assert done.returncode == 0, done.stdout + done.stderr
    return out


def manifest(out: Path, seed: int) -> dict:
    return json.loads((out / f"seed-{seed:04d}" / "manifest.json").read_text())


def metrics(out: Path, seed: int) -> list[dict]:
    lines = (out / f"seed-{seed:04d}" / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


@pytest.mark.slow
def test_run_produces_manifest_metrics_and_summary(first):
    m = manifest(first, 3)
    assert m["status"] == "complete" and m["proposed"] and m["validation"] == "approved"
    assert m["environment"]["uv_lock_sha256"] and m["environment"]["packages"]["pybullet"]
    assert m["encoder_ids"]["sender"] == m["encoder_ids"]["recipient_same"]
    assert m["encoder_ids"]["sender"] != m["encoder_ids"]["recipient_different"]
    assert m["memory_concept"]["head"]["validation_status"] == "approved"
    rows = {(r["encoders"], r["condition"]): r for r in metrics(first, 3)}
    assert set(rows) == {
        ("same", "none"),
        ("same", "artifact"),
        ("same", "raw_matched"),
        ("same", "raw_all"),
        ("different", "none"),
        ("different", "artifact"),
        ("different", "artifact_forced"),
        ("different", "raw_matched"),
        ("different", "raw_all"),
    }
    summary = json.loads((first / "summary.json").read_text())
    assert summary["seeds_complete"] == [3, 4] and summary["seeds_failed"] == []
    assert "sanity check" in (first / "summary.md").read_text()


@pytest.mark.slow
def test_artifact_reaches_only_a_compatible_recipient(first):
    rows = {(r["encoders"], r["condition"]): r for r in metrics(first, 3)}
    assert rows[("same", "artifact")]["artifacts_active"] == 1
    assert rows[("same", "artifact")]["bytes_received"] > 0
    assert rows[("same", "none")]["novel_accuracy"] == 0.0
    # With a different encoder the hive offers nothing: identical to no sharing.
    filtered, nothing = rows[("different", "artifact")], rows[("different", "none")]
    assert filtered["artifacts_active"] == 0 and filtered["bytes_received"] == 0
    for key in ("novel_accuracy", "known_accuracy", "distractor_labelled", "false_novel"):
        assert filtered[key] == nothing[key]
    assert rows[("different", "artifact_forced")]["artifacts_active"] == 1
    matched = rows[("same", "raw_matched")]
    assert matched["bytes_received"] <= rows[("same", "artifact")]["bytes_received"]


@pytest.mark.slow
def test_roles_ran_as_separate_processes_with_separate_state(first):
    run_dir = first / "seed-0003"
    for role in ("sender", "validator", "recipient-same", "recipient-different", "hive"):
        assert (run_dir / role / "stdout.log").exists()
    assert not list(run_dir.rglob("role.json")) and not (run_dir / "hive" / "hive.json").exists()
    sender_events = (run_dir / "sender" / "state" / "events.jsonl").read_text()
    assert '"event": "percept"' in sender_events and '"event": "proposed"' in sender_events


@pytest.mark.slow
def test_same_seed_reproduces_the_metrics(first, tmp_path):
    again = run(tmp_path, 3)
    assert again.returncode == 0, again.stdout + again.stderr
    assert manifest(tmp_path, 3)["metrics_sha256"] == manifest(first, 3)["metrics_sha256"]
    assert manifest(first, 3)["metrics_sha256"] != manifest(first, 4)["metrics_sha256"]
