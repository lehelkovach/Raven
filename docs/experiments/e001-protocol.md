# E001 protocol: collective incremental concept acquisition

This file describes the procedure. It contains no results.

## Roles and isolation
Each seed starts four processes: the hive, a sender (agent A), a validator and a
recipient (agent B). Each has its own working directory and its own bearer token.
They communicate only through the hive's HTTP API. The one exception is the
raw-example baseline: A's labelled crops are handed to B as files by the orchestrator.
That channel is a control condition and is not part of Raven.

## Worlds
PyBullet scenes with three objects each, drawn from ten shape categories. Colour,
size, pose, floor, light and viewpoint are sampled independently of shape. For each
run seed the ten categories are permuted: three become *known*, one *novel*, two
*distractors* that nobody is taught. The sender's training worlds, the recipient's
training worlds, the validator's reference and held-out worlds, and the test worlds
come from five disjoint world-seed ranges.

## Procedure
1. A is taught the known categories and the novel one from a fixed labelled budget,
   proposes the novel concept as an artifact and publishes it through its outbox.
2. The validator, which has the same encoder and its own worlds, imports the
   candidate into a reference learner and measures novel recall, how often other
   things are called the novel concept, and the change in known-category accuracy.
   It promotes the candidate only if all gates (fixed in the configuration before
   the report run) hold.
3. B is taught the known categories only, identically in every condition, then:
   - **none**: nothing more;
   - **artifact**: registers its manifest, polls the hive and activates what it is
     offered;
   - **raw_matched**: learns from as many of A's raw crops (PNG) as fit in the
     artifact's payload size;
   - **raw_all**: learns from all of A's raw crops of the novel concept.
4. The same again with B on a **different encoder version**. Here *artifact* shows
   what the hive's compatibility filter lets through (nothing), and
   *artifact_forced* bypasses the filter to measure what importing incomparable
   vectors does.
5. B predicts a label, or "unknown", for every region of the test worlds. The
   evaluator, which alone holds the truth, scores the predictions.

## Measures
- novel accuracy: novel-category regions given the novel label;
- known accuracy: known-category regions given their own label (retention);
- distractor given a label: never-taught regions that were not answered "unknown";
- other things called the novel concept;
- bytes and examples received; CPU seconds for the step that differs.

Not measured: calibration, matched total compute, latency under load, forgetting over
time, more than two agents.

## Reading the results
- **artifact against raw_matched** and the **different-encoder rows** carry the
  information.
- **artifact against none** is a sanity check. With one frozen encoder it compares a
  recipient that has a prototype with one that has nothing, so it mostly shows that
  the exchange works.
- Seeds in which the validator rejected the candidate are kept: there the recipient
  correctly receives nothing. Differences are reported over all seeds and over the
  approved seeds only.
- Intervals are 95% percentile bootstrap intervals over seeds. Settings were chosen
  on development seeds (1000 and up), which are never report seeds.

## Reproducing
`python -m raven.experiments.e001 --config <config> --seed N` writes a manifest with
the configuration hash, the lock-file hash, package versions, the code revision, the
encoder identifiers and a digest of the deterministic metrics. Two runs of one seed
must give the same digest.
