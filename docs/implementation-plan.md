# Implementation plan, stages 0 to 4

Scope: white paper sections 10, 14 and 15, up to experiment E001 end to end. Stages 5
and later are not started. This plan describes Raven's own code only.

## Ground rules
- Tests before code; deterministic seeds; CPU only, headless; no paid services.
- Other repositories are imported at pinned revisions through adapters. No source is
  copied. Adapters that would describe a private repository are loaded as plug-ins
  from outside this repository.
- Fakes are for tests, are labelled as fakes, and never back a reported result.
- A result is reported with n, seeds, intervals and failures.

## Layout (deviation from the white paper's sketch, kept deliberately small)
One installable package instead of `packages/`, `adapters/`, `services/` trees:

```text
src/raven/
  protocol/     wire contracts: artifact envelope, manifests, observation, percept, payloads
  hive/         registry (SQLite + content-addressed files), HTTP service, validator
  adapters/     memory-index interface, fake (tests only), KnowShowGo adapter
  perception/   backend interface, plug-in loader, fake encoder (tests only)
  world/        seeded headless 3D world
  agent/        one process per agent: observe, learn, publish, poll, stage, activate
  experiments/  e001
tests/{unit,integration}/   configs/   docs/{decisions,experiments}/
```

## Who is the authority for what
The hive's own registry decides access, validation status, payload integrity and
revocation. A semantic memory service is the index of what each concept means and how
its versions relate; it never receives embedding vectors or payload bytes, and the
hive keeps working if it is down.

## Stages

| Stage | Deliverable | Acceptance test |
|---|---|---|
| 0 | Reuse audit, pinned revisions, this plan | Audit lists interfaces, licences, test status, revisions |
| 1 | `raven.world`: seeded PyBullet scenes, two camera agents, RGB frames, truth kept for the evaluator | Same seed gives byte-identical frames across processes; two agents reset and step deterministically; labels are not in observations |
| 2 | `raven.perception`: backend interface; the real learner behind a plug-in | The learner consumes rendered frames; identity and concept outputs are logged; the learner's own tests still pass at the pinned revision |
| 3 | `raven.hive` + memory adapter | Two isolated agents publish and retrieve versioned artifacts; unauthorised retrieval fails; idempotent publication; compatibility filtering; revocation and rollback; the same tests pass against a real local memory service |
| 4 | `python -m raven.experiments.e001 --config configs/e001.yaml --seed N` | A learns, the hive validates, B imports and is scored on unseen worlds; run manifest, metrics JSONL and summary table; a second run with the same seed reproduces the metrics |

## E001 design (changes from the white paper, following the plan review)
Conditions, all with identical recipient initialisation and the same evaluation worlds:

1. **No sharing**: B has no examples of the novel concept.
2. **Artifact sharing**: B imports A's validated concept artifact.
3. **Raw examples at matched bytes**: B receives as many of A's raw labelled crops as
   fit in the artifact's byte size and learns from them itself.
4. **Raw examples, all of them**: an upper reference, with its byte cost reported.
5. **Encoder mismatch**: sender and recipient use different encoder versions. Reported
   twice: with the hive's compatibility filter on (nothing arrives), and with it
   bypassed (to measure the damage). Raw examples under the same mismatch for contrast.

Headline rows are 2 against 3, and 5. Row 2 against 1 is a **plumbing sanity check**:
with one frozen encoder a recipient with a prototype is being compared with a
recipient that has nothing, so the white paper's "+10 points over no sharing" gate
says little and is labelled that way.

Measures: novel-concept accuracy on held-out worlds, false positives on unknown
distractors, accuracy on categories B already knew (retention), bytes sent, and time.
Initial n is 20 seeds with bootstrap intervals; paired by seed across conditions.

## Open decisions for the owner
1. Raven's visibility (private material is held locally until then).
2. Whether E001 mechanism details may be published at all.
