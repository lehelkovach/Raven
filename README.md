# Raven

Research prototype for the proposal in [`Raven_White_Paper.md`](Raven_White_Paper.md):
agents learn concepts locally, publish them to a hive, the hive validates them on
held-out data, and compatible agents import what was approved.

**Status: stages 0 to 4 of the white paper's plan, as an engineering prototype.**
Nothing here is a claim about intelligence, and no result is reported in this
repository. See [`docs/implementation-plan.md`](docs/implementation-plan.md).

## What is in this repository

| Package | What it does |
|---|---|
| `raven.protocol` | Wire contracts: artifact envelope, capability manifest, observation, percept, and a concept payload format that cannot execute code on load |
| `raven.hive` | Registry (SQLite plus content-addressed files), HTTP service, validator, client with a durable outbox |
| `raven.adapters` | Memory-index interface, the KnowShowGo adapter, and a fake for tests |
| `raven.perception` | Perception backend interface, plug-in loader, and a fake for tests |
| `raven.world` | Seeded, headless PyBullet scenes for camera-equipped agents |
| `raven.agent` | Agent runtime: perceive, propose, poll, stage, activate, roll back |
| `raven.experiments.e001` | Experiment E001: sender, validator and recipient as separate processes |

Two things are deliberately **not** in this repository:

- the adapter to the perceptual learner. It is loaded as a plug-in named in
  configuration (`module:factory`), and lives with the learner's owner;
- the configuration and results of E001 with the real learner.

Anything called *fake* is for tests only and never backs a result.

## Setup

Needs Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are
pinned in `uv.lock`. PyBullet builds from source (about two minutes, needs a C++
compiler).

```bash
uv sync                 # core and test dependencies
uv run pytest           # unit tests and the E001 plumbing test (fakes only)
uv run ruff check .
```

## Run E001 with the fakes (plumbing only, numbers are meaningless)

```bash
uv run python -m raven.experiments.e001 --config configs/e001.fake.yaml --seed 42
```

This starts a hive, runs the three roles as separate processes and writes
`runs/e001/seed-0042/{manifest.json,metrics.jsonl}` and `runs/e001/summary.{md,json}`.
Running the same seed again gives the same `metrics_sha256` in the manifest.

## Run against real services

- **Memory service.** Point the hive at a KnowShowGo server with token authentication
  enforced (`memory: {kind: ksg, ...}` in the experiment configuration). The live
  adapter tests run with
  `RAVEN_KSG_URL=... RAVEN_KSG_ADMIN_SECRET=... uv run pytest tests/integration/test_ksg_memory.py`.
- **Perception.** `uv sync --group learner` installs what a YOLO-feature plug-in
  needs at run time (CPU is enough). Supply your plug-in's directory in
  `backend.plugin_paths` and its factory in `backend.spec`. A plug-in must pass
  the checks in `tests/unit/test_perception_contract.py`.

## Design rules that the tests enforce

- The hive's registry is the authority for access, validation status, payload
  integrity and revocation. A memory service indexes meaning and lineage only, never
  receives vectors, and may be down without losing an artifact.
- A client cannot set a validation status. Promotion needs recorded, passing
  evaluations. Revocation is a tombstone that reaches recipients, who roll back.
- A refused read looks exactly like a missing artifact.
- Artifacts are offered only to agents whose manifest names the same encoder version.
- An agent keeps working when the hive is unreachable; its outbox retries.
- Ground-truth labels are never part of an observation.
