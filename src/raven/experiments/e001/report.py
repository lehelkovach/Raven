"""Aggregate E001 runs into a summary with intervals. Reports only what the files say."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

METRICS = ("novel_accuracy", "known_accuracy", "distractor_labelled", "false_novel")
RESAMPLES = 10_000


def _interval(values) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval over seeds (seeded, so reproducible)."""
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float("nan"), float("nan")
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), size=(RESAMPLES, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def load_runs(out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for manifest_path in sorted(out_dir.glob("seed-*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        runs.append(manifest)
        metrics_path = manifest_path.parent / "metrics.jsonl"
        if manifest.get("status") == "complete" and metrics_path.exists():
            rows += [json.loads(line) for line in metrics_path.read_text().splitlines() if line]
    return rows, runs


def summarise(out_dir: Path | str) -> dict[str, Any]:
    out_dir = Path(out_dir)
    rows, runs = load_runs(out_dir)
    complete = sorted(r["seed"] for r in runs if r.get("status") == "complete")
    failed = [
        {"seed": r["seed"], "error": r.get("error")} for r in runs if r.get("status") != "complete"
    ]
    table: dict[str, dict[str, Any]] = {}
    for row in rows:
        table.setdefault(f"{row['encoders']}/{row['condition']}", {}).setdefault("rows", []).append(
            row
        )
    conditions = {}
    for key, entry in sorted(table.items()):
        cells = sorted(entry["rows"], key=lambda r: r["seed"])
        summary: dict[str, Any] = {"n_seeds": len(cells)}
        for metric in METRICS:
            mean, low, high = _interval([c[metric] for c in cells])
            summary[metric] = {"mean": mean, "low": low, "high": high}
            summary[metric]["n_seeds_defined"] = sum(c[metric] is not None for c in cells)
        summary["bytes_received_mean"] = float(np.mean([c["bytes_received"] for c in cells]))
        summary["examples_received_mean"] = float(np.mean([c["examples_received"] for c in cells]))
        summary["artifact_active_seeds"] = int(sum(c["artifacts_active"] > 0 for c in cells))
        conditions[key] = summary

    approved_seeds = {
        r["seed"] for r in table.get("same/artifact", {}).get("rows", []) if r["artifacts_active"]
    }

    def paired(a: str, b: str, metric: str, only: set[int] | None = None) -> dict[str, Any] | None:
        left = {r["seed"]: r[metric] for r in table.get(a, {}).get("rows", [])}
        right = {r["seed"]: r[metric] for r in table.get(b, {}).get("rows", [])}
        seeds = sorted(
            s
            for s in set(left) & set(right)
            if None not in (left[s], right[s]) and (only is None or s in only)
        )
        if not seeds:
            return None
        mean, low, high = _interval([left[s] - right[s] for s in seeds])
        return {
            "a": a,
            "b": b,
            "metric": metric,
            "n_seeds": len(seeds),
            "mean": mean,
            "low": low,
            "high": high,
        }

    comparisons = [
        ("headline", "same/artifact", "same/raw_matched", "novel_accuracy"),
        ("headline", "same/artifact", "same/raw_matched", "false_novel"),
        ("headline", "different/artifact_forced", "different/raw_matched", "novel_accuracy"),
        ("headline", "different/artifact", "different/none", "novel_accuracy"),
        ("headline", "different/artifact_forced", "different/none", "known_accuracy"),
        ("reference", "same/artifact", "same/raw_all", "novel_accuracy"),
        ("sanity check (plumbing)", "same/artifact", "same/none", "novel_accuracy"),
        ("sanity check (plumbing)", "same/artifact", "same/none", "known_accuracy"),
    ]
    differences = []
    for seeds_used, only in (("all", None), ("approved only", approved_seeds)):
        for role, a, b, metric in comparisons:
            result = paired(a, b, metric, only)
            if result is not None:
                differences.append({"role": role, "seeds_used": seeds_used, **result})
    validator = [
        {"seed": r["seed"], "proposed": r.get("proposed"), "validation": r.get("validation")}
        for r in runs
        if r.get("status") == "complete"
    ]
    summary = {
        "experiment": "e001",
        "seeds_complete": complete,
        "seeds_failed": failed,
        "proposed": int(sum(bool(v["proposed"]) for v in validator)),
        "approved": int(sum(v["validation"] == "approved" for v in validator)),
        "interval": f"95% percentile bootstrap over seeds, {RESAMPLES} resamples",
        "conditions": conditions,
        "paired_differences": differences,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (out_dir / "summary.md").write_text(render(summary))
    return summary


def _cell(value: dict[str, float]) -> str:
    if np.isnan(value["mean"]):
        return "n/a"
    if np.isnan(value["low"]):
        return f"{value['mean']:.3f}"
    return f"{value['mean']:.3f} [{value['low']:.3f}, {value['high']:.3f}]"


def render(summary: dict[str, Any]) -> str:
    n = len(summary["seeds_complete"])
    lines = [
        "# E001 summary",
        "",
        f"Seeds completed: {n} ({summary['seeds_complete']}). "
        f"Seeds failed: {len(summary['seeds_failed'])}.",
        f"Sender proposed a concept in {summary['proposed']} of {n} seeds; "
        f"the validator approved {summary['approved']}.",
        f"Intervals: {summary['interval']}.",
        "",
        "| encoders / condition | seeds | novel accuracy | known accuracy | distractor given a label "
        "| other things called the novel concept | bytes received | examples | artifact active |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, c in summary["conditions"].items():
        lines.append(
            f"| {key} | {c['n_seeds']} | {_cell(c['novel_accuracy'])} | {_cell(c['known_accuracy'])} "
            f"| {_cell(c['distractor_labelled'])} | {_cell(c['false_novel'])} "
            f"| {c['bytes_received_mean']:.0f} | {c['examples_received_mean']:.1f} "
            f"| {c['artifact_active_seeds']}/{c['n_seeds']} |"
        )
    lines += [
        "",
        "## Paired differences (a minus b, paired by seed)",
        "",
        "| role | a | b | metric | seeds | difference |",
        "|---|---|---|---|---|---|",
    ]
    for d in summary["paired_differences"]:
        lines.append(
            f"| {d['role']} | {d['seeds_used']} | {d['a']} | {d['b']} | {d['metric']} | {d['n_seeds']} | {_cell(d)} |"
        )
    if summary["seeds_failed"]:
        lines += ["", "## Failed seeds", ""]
        lines += [f"- seed {f['seed']}: {f['error']}" for f in summary["seeds_failed"]]
    lines += [
        "",
        "'approved only' uses the seeds in which the validator promoted the sender's candidate; "
        "in the other seeds the hive gave the recipient nothing, by design.",
        "",
        "Rows marked *sanity check* compare a recipient that imported a concept with one that "
        "has no example of it. They show the exchange works end to end and say little else.",
        "",
    ]
    return "\n".join(lines)
