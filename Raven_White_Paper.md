# RAVEN
## A Distributed Developmental Cognitive Architecture and Collective Intelligence Network for Autonomous Machines

**Concept originator:** Lehel John Kovach  
**Status:** Research and engineering proposal · December 2026 · Draft 0.1  
**Audience:** Researchers, engineers, prospective collaborators, Claude and Codex

> Every machine learns. Every machine contributes. Every compatible machine can benefit.

## 1. Executive summary

Raven is a proposed hardware-independent intelligence runtime, distributed learning network and subscription infrastructure for autonomous robots, drones and eventually software agents. Rather than requiring each machine to learn every capability independently, Raven enables machines to acquire knowledge locally, submit evidence and learned artifacts to a collective hive, and retrieve validated knowledge and skills relevant to their own embodiment and goals.

The commercial analogy is Microsoft's separation of software from PC hardware: manufacturers supply machines; Raven supplies an interoperable intelligence layer. The scientific ambition is deeper: investigate whether increasingly capable intelligence can develop through attention-gated perception, persistent memory, incremental concept recruitment, hierarchical skill acquisition, imitation and collective experience.

The Borg, a fictional collective in Star Trek, illustrates the intuition that knowledge acquired by one member becomes available to others. Raven does not imply centralized coercive control, universal compatibility or instantaneous learning. Machines retain local autonomy; sharing is permissioned, asynchronous, validated and reversible.

Raven is not demonstrated AGI, a validated model of consciousness, or an existing integrated product. This paper specifies a proposed system and experiments to determine whether it works.

## 2. Origins and existing intellectual assets

Lehel Kovach previously co-founded Pigeon Systems and served as an SBIR principal investigator around 2017. The original vision involved drones and robots learning onboard, pooling experience, transferring learned capabilities and benefiting from simulation-to-real learning. Raven is the proposed contemporary continuation of that vision, not an assertion that the founder owns all historical company IP. Review invention assignments, grant agreements, patents, source licenses and trademark availability before reuse or commercialization.

| Asset | Meaning and proposed role | Evidence status |
|---|---|---|
| Pigeon Systems | Historical distributed robotic learning venture | Founder-reported history; original records not reviewed |
| Raven | New collective intelligence platform and research program | Proposed integration |
| YOLO Online Learner (also referred to conversationally as Yople) | Adaptive visual learning using YOLO-derived features, persistent object identity, associative prototypes and hierarchical concept recruitment | Existing research prototype; latest code not audited |
| KnowShowGo (KSG; sometimes called NoShowGo in conversation) | Persistent semantic memory SDK/API, concept identifiers, retrieval and knowledge revision | Existing infrastructure; actual interfaces require inspection |
| NoShogo | Previously discussed semantic registry/hub concept; do not assume it is identical to KSG without checking repositories | Naming and implementation require confirmation |
| OSLO | Software-agent automation, executive control and procedural knowledge | Separate project; reuse only verified components |
| TruthApp | Natural-language claims to logical representations and consistency checking | Separate research track; optional integration |
| Patronus/ComputeNet | Distributed compute infrastructure concept | Optional future infrastructure, not MVP dependency |
| Relational Attention Register | Hypothesis linking serial attentional commitment, memory, relational comparison and conscious experience | Theoretical; empirical validation outstanding |

Previously reported YOLO P1b results across 40 held-out synthetic worlds: adaptive hierarchy versus exemplar baseline yielded 70.7% versus 31.5% novel-color category generalization, 73.6% versus 98.2% known-individual recognition, and 9.0% versus 38.9% false individual naming. These are historical reported results, not independently reproduced here; the original recognition target was not met. They suggest a trade-off worth studying, not established overall superiority.

## 3. Scientific foundations and hypotheses

Raven distinguishes engineering functionality from biological explanation. An artificial mechanism can be useful without being biologically faithful. Human developmental cognition involves overlapping processes including sensory discrimination, object individuation, persistent identity, category formation, language grounding, relational abstraction, social learning, causal inference and executive control. Raven models selected mechanisms rather than claiming to reproduce a child's developmental age.

### 3.1 Relational attention and memory

Parallel perceptual and internal processes generate candidates. A limited-capacity register selects a foreground representation, retrieves related memories, compares current and prior states, and binds them temporally. A proposed formalization is:

- `a_t = Attend(x_t, m_t, g_t)`
- `d_t = Compare(a_t, a_(t-1), retrieved_context)`
- `w_(t+1) = UpdateWorkspace(w_t, a_t, d_t)`
- `m_(t+1) = Consolidate(m_t, w_(t+1), outcome_t)`

Here x denotes candidate observations, m memory, g goals, a attended representation, d relational distinctions, and w workspace. An attention unit may be a structured chunk rather than a single scalar. Compare single-slot, multi-slot and distributed recurrent alternatives under equal compute. Serial attention may support sequential reasoning; it does not establish phenomenal consciousness. Failure to remember an experience does not prove it was never conscious.

### 3.2 Developmental concept recruitment

Represent observations as features plus contextual and temporal evidence. Bind observations to persistent object files, recruit prototypes for unfamiliar entities, generalize across instances, and recursively compose categories and relations. Separate individual identity from category membership; permit uncertainty, splitting, merging and revision. Avoid treating pretrained YOLO features as evidence that the system learned perception from scratch.

### 3.3 Active perception

Use memory and uncertainty to select informative viewpoints. A candidate objective is expected information gain minus movement, latency and risk costs. Compare against random, salience-only and passive observation at equal observation and compute budgets.

### 3.4 Collective developmental learning

Test whether sharing explicit concepts, demonstrations and validated skills improves recipient sample efficiency, generalization and retention relative to independent learning, raw-data pooling and compatible parameter sharing. A positive network effect is a hypothesis, not a guaranteed property.

## 4. System architecture

```mermaid
flowchart TB
  W[3D simulator or physical environment] <--> A[Embodiment adapter and local controllers]
  A <--> R[Agent runtime]
  R --> P[YOLO adaptive perception]
  P --> T[Attention and workspace]
  T <--> M[Local memory / KSG adapter]
  T --> E[Executive and goal manager]
  E --> S[Hierarchical skill executor]
  S --> A
  A --> L[Experience and learning engine]
  L --> M
  L --> X[Mimetic learning and skill discovery]
  M <--> H[Hive synchronization client]
  X <--> H
  H <--> G[Hive API and artifact registry]
  G <--> K[Collective KSG memory]
  G <--> V[Validation, consolidation and rollout]
```

Separate the **data plane** (observations, trajectories, model artifacts), **control plane** (identity, authorization, compatibility, subscriptions, rollout), and **local safety plane** (motor control, collision avoidance, emergency stop). Never make safety-critical control dependent on cloud availability. Use a centralized logical hive first; distributed replicas and peer-to-peer transport are later deployment options, not requirements for collective learning.

## 5. Component specification

| Module | Responsibility | Initial implementation |
|---|---|---|
| raven-world | Deterministic seeded 3D environments, sensors, reset and step | PyBullet; evaluate gym-pybullet-drones compatibility |
| raven-embodiment | Common observations/actions and capability manifests | Ground rover and quadrotor adapters |
| raven-agent | Cognitive cycle, lifecycle, local state | Python process per agent |
| raven-perception | Object files, features, incremental concepts | Adapter to existing YOLO learner |
| raven-attention | Salience, goals, uncertainty, inhibition of return, foveation | Simple scored selection then experimental register |
| raven-memory | Local, fleet and collective scopes | KSG adapter plus local durable cache |
| raven-executive | Goals, planning, skill selection and interruption | State machine initially; optional OSLO reuse |
| raven-learning | Experience buffers, online learning, RL | PyTorch, Gymnasium; PPO baseline |
| raven-mimetic | Demonstration ingestion, imitation and transfer | Behavioral cloning baseline |
| raven-skills | Options, preconditions, termination, skill registry | Typed skill contracts |
| raven-hive | Publication, retrieval, subscriptions, deduplication | FastAPI and polling initially |
| raven-registry | Immutable versioned artifacts and compatibility | SQLite/Postgres metadata, filesystem/object storage |
| raven-validation | Evaluation, quarantine, promotion, rollback | Held-out test suite and policy gates |
| raven-benchmark | Reproducible experiments and ablations | Pytest, JSONL metrics, seeded runs |
| raven-security | Authentication, permissions, signing and audit | Scoped credentials and hashes initially |

### 5.1 Simulation

Start with two simulated ground robots or camera-equipped mobile agents in a small procedurally generated 3D world. Add quadrotors using existing stabilization controllers once the perception-transfer loop works. Use RGB images, optional depth, pose and inertial observations; keep ground-truth object labels available only to the evaluator or explicitly budgeted supervision channel. Simulate lighting, viewpoint, occlusion and object appearance variation. Separate training and test seeds. Headless CPU execution is the default; optional GPU rendering later.

Later integrate Gazebo/ROS 2, PX4 SITL and optionally Isaac Sim. For physical deployment, use supported OEM interfaces, e.g. compatible DJI payload or cloud SDKs; do not assume unrestricted access to proprietary flight control.

### 5.2 Agent loop

```python
# Illustrative contracts, not existing KSG or YOLO API calls.
obs = embodiment.observe()
percepts = perception.encode(obs)
focus = attention.select(percepts, memory, goals)
context = memory.retrieve(focus)
workspace.update(focus, context)
intent = executive.select(workspace, goals)
action = skills.step(intent, obs)
outcome = embodiment.execute(action)
experience = learner.observe(obs, action, outcome)
for candidate in learner.propose_updates(experience):
    memory.store_local(candidate)
    hive.enqueue(candidate)
for approved in hive.poll_compatible():
    learner.stage_and_validate(approved)
```

Use separate clocks for control, perception, learning and synchronization. Avoid blocking motor control on inference or network calls. Record timestamps and coordinate frames. A failed hive request must not stop the agent.

## 6. Memory and knowledge representation

Individual memory contains private experience and local adaptation; fleet memory contains organization-authorized operational knowledge; collective memory contains explicitly shareable validated artifacts. These scopes are access-control boundaries, not merely labels.

Represent perceptual prototypes, semantic concepts, episodic transitions, spatial maps, procedural skills and predictive models. Stable identifiers must support versioning, aliasing, merge/split history, confidence and provenance. Embedding vectors from different encoder versions are not automatically comparable. Use explicit compatibility metadata or learned alignment evaluated separately. Store large weights and trajectories in an artifact store; KSG indexes their meaning and provenance rather than necessarily storing binary payloads.

### 6.1 Artifact envelope (proposed)

```json
{
  "schema_version": 1,
  "artifact_id": "uuid",
  "kind": "concept|prototype|trajectory|skill|policy|adapter|relation",
  "source_agent": "agent-001",
  "tenant_id": "tenant-001",
  "scope": "fleet",
  "concept_id": "optional-stable-id",
  "version": 1,
  "parent_versions": [],
  "encoder_id": "encoder-name@version",
  "embodiment_requirements": ["rgb_camera"],
  "observation_schema": "rgb-v1",
  "action_schema": null,
  "evidence_count": 32,
  "confidence": null,
  "payload_uri": "artifact://sha256/hash",
  "payload_sha256": "hash",
  "validation_status": "pending",
  "provenance": {"run_id": "run-001", "dataset_license": "recorded"}
}
```

Confidence is optional and must not be interpreted as calibrated probability without calibration. Server assigns authoritative validation status. Use idempotency keys, immutable versions, lineage and tombstones for revoked artifacts. Never deserialize untrusted executable model objects; use safe formats and sandbox validation.

### 6.2 Proposed API

| Endpoint | Purpose |
|---|---|
| POST /v1/agents/register | Register capability manifest |
| POST /v1/artifacts | Submit candidate metadata and payload reference |
| GET /v1/artifacts/{id} | Retrieve authorized artifact |
| GET /v1/updates?cursor=... | Incremental compatible update stream |
| POST /v1/evaluations | Submit evaluation evidence |
| POST /v1/promotions | Authorized promotion after validation |
| POST /v1/revocations | Revoke unsafe or erroneous version |
| GET /v1/concepts/{id} | Retrieve semantic metadata through KSG adapter |

Actual KSG endpoints must be discovered from source. Implement adapters, not speculative modifications to existing APIs. Start with polling and a transactional outbox; add Zenoh/MQTT or event streaming only when justified.

## 7. Learning algorithms

### 7.1 Local incremental perception

Use a frozen encoder initially, maintain prototype statistics and object identity evidence, and update category representations under bounded replay. Evaluate open-set rejection, calibration, delayed label binding, identity continuity, class imbalance and catastrophic forgetting. Candidate prototype merges require compatible feature spaces and validation; naive averaging can destroy multimodal categories.

### 7.2 Hierarchical reinforcement learning

Represent a skill as an option `(I, pi, beta)` with initiation set I, internal policy pi and termination function beta. Add goal representation, preconditions, expected effects, resource costs, embodiment requirements and safety constraints. Initial primitive controllers: navigate, turn, hover, approach, inspect, return. High-level PPO chooses among predefined options. Compare flat PPO under equivalent environment interactions; later investigate Option-Critic, HIRO, hindsight experience replay and autonomous subgoal discovery. Never claim hierarchy is beneficial without benchmarking.

### 7.3 Mimetic learning

Mimetic learning is Raven's proposed umbrella for observational and imitative learning, not a claim of a novel established algorithm. Begin with behavioral cloning from successful trajectories. Measure covariate shift; consider DAgger-style corrective demonstrations in simulation, policy distillation and learning from observation. Store trajectories as observation/action/outcome sequences with policy version, reward, context and success evidence. Filter low-quality demonstrations.

Cross-embodiment transfer requires abstract goals and effects rather than copying motor commands. Example: a drone and rover may share the skill 'inspect target from multiple viewpoints', but use different controllers and feasible viewpoints. Learn or author embodiment-specific grounding adapters and test feasibility before execution.

### 7.4 Hive consolidation

1. Local agent proposes a candidate artifact with evidence.
2. Hive authenticates, checks schema, permissions, integrity and compatibility.
3. Candidate enters quarantine; evaluate on held-out tasks and retention tests.
4. Consolidate compatible concepts or select improved policies; retain lineage and dissenting evidence.
5. Promote only if predefined acceptance gates pass.
6. Eligible agents stage update, test locally, then activate or reject.
7. Monitor regressions and revoke/rollback if needed.

Federated averaging is appropriate only for compatible parameterizations and objectives; non-IID data, poisoning and heterogeneous embodiments require explicit treatment. Compare semantic sharing with raw data, federated updates and hybrid approaches. Do not automatically broadcast every local learning event.

## 8. Missing cognitive architecture: research backlog

| Mechanism | Required development | Test |
|---|---|---|
| Working memory | Capacity-limited workspace, temporal binding, interference | Serial vs multi-slot recall and reasoning |
| Object permanence | Identity under occlusion and delayed labels | Reidentification with held-out views |
| Active foveation | Memory-driven viewpoint selection | Accuracy per observation and energy |
| Grounded symbols | Bind concepts and language to sensorimotor evidence | Novel reference resolution |
| Relational abstraction | Typed relations and recursive composition | Held-out combinations |
| World model | Predict state transitions and uncertainty | Multi-step prediction calibration |
| Causal learning | Interventions and counterfactual predictions | Confounded vs intervention tasks |
| Executive control | Goal arbitration, planning, interruption and recovery | Long-horizon task completion |
| Intrinsic motivation | Novelty/information gain and bounded exploration | Learning efficiency without reward hacking |
| Metacognition | Uncertainty monitoring, abstention, error correction | Calibration and selective accuracy |
| Consolidation | Replay, stability/plasticity, concept revision | Retention after sequential tasks |
| Social learning | Demonstration selection and trust | Transfer vs independent training |
| Skill composition | Preconditions, effects, subgoal discovery | Novel task composition |
| Embodiment grounding | Capability-aware translation of skills | Drone-to-rover transfer |
| Language and reasoning | Optional TruthApp/LLM interfaces, verification | Grounded claims and consistency |
| Self-model | Capability and resource estimates, failure awareness | Predict own task feasibility |

Consciousness research is a parallel scientific track: compare attentional architectures and human behavioral signatures (attentional blink, temporal order, dual-task interference, working-memory limits). Do not use task performance as proof of subjective experience. Human experiments require appropriate ethics review and consent.

## 9. Experimental program

### E001: Collective incremental concept acquisition (first milestone)

Train agent A on a novel concept using a fixed labeled observation budget. Agent B receives no direct training examples of that concept in the Raven condition; it imports A's validated prototype or semantic artifact. Evaluate B on held-out views and independently generated worlds. Include known categories and unknown distractors. Use a frozen encoder and identical recipient initialization across conditions.

Controls: independent learning; shared raw examples; shared compatible model updates where meaningful; semantic artifact sharing; optional hybrid. Report both matched total compute and matched communication budgets separately. Avoid leakage through pretrained labels, shared test seeds or simulator metadata. Log observations, labels, bytes, CPU/GPU time, accuracy, open-set false positives, calibration, forgetting and latency. Run multiple independent seeds (initial target 20, increase based on variance/power), report confidence intervals and failures. Proposed initial engineering gate: recipient improves at least 10 percentage points over no-sharing on novel-category accuracy without more than 5 points retention loss; scientific superiority over stronger baselines is a separate claim. Thresholds are proposed, not measured.

### E002: Mimetic transfer

A learns a navigation/inspection skill; B receives demonstrations. Compare independent PPO, behavioral cloning plus PPO, and semantic skill initialization. Match interaction and demonstration budgets; measure time to proficiency, success, collisions and robustness to novel layouts.

### E003: Hierarchical skill composition

Train navigation and inspection options separately; evaluate novel missions combining them. Compare flat and hierarchical policies with equal interactions. Test skill termination, interruption and recovery.

### E004: Active perception and relational attention

Compare passive, salience-only and memory-directed viewpoint selection; compare serial, multi-slot and recurrent workspaces. Measure recognition, occlusion recovery, temporal binding, reasoning and compute. Distinguish engineering gains from human-model fit.

### E005: Cross-embodiment and scale

Transfer abstract inspection skills from rover to drone, then increase hive participants from 2 to 5 to 20 and beyond only if justified. Measure negative transfer, synchronization cost, diversity benefit, stale updates, partitions, malicious submissions and rollback. Use held-out physical data before real-world claims.

## 10. Repository and implementation plan

```text
raven/
  pyproject.toml
  README.md
  packages/raven/{agent,attention,executive,learning,mimetic,skills,protocol}/
  adapters/{ksg,yolo,pybullet,ros2,px4}/
  simulation/{worlds,robots,sensors,tasks}/
  services/{hive,registry,validation}/
  experiments/{e001_concept_transfer,e002_imitation,e003_hierarchy}/
  tests/{unit,integration,regression}/
  configs/
  docs/{architecture,decisions,experiments}/
  docker-compose.yml
```

Keep existing YOLO and KSG repositories independent and pin their revisions. Use Python packaging, typed interfaces, configuration files, structured logs, deterministic seeds, CI and headless tests. Prefer one deployable hive service over premature microservices. Record architecture decision records (ADRs) for simulator, artifact schema, memory scopes and validation policy.

| Stage | Deliverable | Acceptance criterion |
|---|---|---|
| 0 | Repository and IP audit | Actual interfaces, licenses, revisions and ownership documented |
| 1 | Headless 3D environment | Two agents reset/step deterministically; RGB observations available |
| 2 | Perception adapter | Existing learner consumes images; identity/concept outputs logged |
| 3 | Hive and memory adapter | Two isolated agents publish/retrieve versioned artifacts; unauthorized retrieval fails |
| 4 | E001 end-to-end | A learns, hive validates, B imports; baseline report reproducible |
| 5 | RL and mimetic learning | E002 results with interaction budgets and failure metrics |
| 6 | Hierarchical skills | E003 reproducible and compatible skill contracts |
| 7 | Drone embodiment | Simulated quadrotor uses same abstract interfaces |
| 8 | Commercial pilot | Customer-defined inspection metric, approved integration and safety review |

An eight-week prototype is an aggressive planning assumption, not a commitment. Stage 4 is the first meaningful stopping point. Do not build all modules before demonstrating it.

## 11. Commercial strategy

Initial buyer: industrial visual inspection operators, drone service companies or robotics OEMs with repeated defect-recognition tasks. Sell reduced annotation/retraining effort, better detection and faster fleet deployment, not AGI. Use customer-provided datasets or simulation before purchasing hardware. Interview operators in parallel with development; pursue a paid design partnership. Subscription per machine, private fleet hives, OEM licensing and inference usage are possible models; pricing and willingness to pay are unvalidated.

Competitive landscape includes Brain Corp/BrainOS, Skild AI, Physical Intelligence, NVIDIA robotics infrastructure, Formant, InOrbit and historical RoboEarth/RoboBrain. Raven's proposed differentiator is validated exchange of explicit developmental knowledge and skills alongside models, not the mere existence of cloud robotics. A fresh competitor and patent review is required. Network effects depend on useful transferable experience and customer permission to share it.

## 12. Security, safety and governance

Local controllers enforce physical limits, geofencing where applicable, collision avoidance, emergency stop and safe behavior during disconnection. Use simulation and supervised physical testing before deployment. Never automatically deploy unvalidated motor policies. Authenticate agents, enforce tenant isolation, encrypt transport, sign artifacts, audit promotions, restrict payload formats, rate-limit contributions and test poisoning resistance. Customer data is private by default; cross-tenant sharing requires explicit rights. Track data licenses, deletion requirements, retention and model lineage. Maintain rollback and incident response procedures. Evaluate applicable aviation and robotics regulations before physical pilots.

## 13. Research and publication strategy

Proposed papers: (1) Distributed Incremental Concept Acquisition through Shared Semantic Memory; (2) Mimetic Skill Transfer in Heterogeneous Embodied Agents; (3) Memory-Directed Active Perception and Developmental Concept Learning; (4) Relational Attention Registers and Sequential Cognition; (5) Raven: A Collective Developmental Cognitive Architecture. Publish reproducible code, methods, negative results and limitations. Separate speculative philosophy from empirical findings. Review IP before public disclosure.

Starting literature and technical references (not a systematic or freshly verified review): Sutton, Precup & Singh (1999), *Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning*; Ross, Gordon & Bagnell (2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*; McMahan et al. (2017), *Communication-Efficient Learning of Deep Networks from Decentralized Data*; McClelland, McNaughton & O'Reilly (1995), complementary learning systems; Baars (1988), *A Cognitive Theory of Consciousness*; Anderson et al. (2004), *An Integrated Theory of the Mind*. Also review RoboEarth, RoboBrain, fleet learning, continual learning, developmental robotics and active vision literature before novelty claims.

Technical starting points: https://github.com/bulletphysics/bullet3 ; https://github.com/utiasDSL/gym-pybullet-drones ; https://gazebosim.org/ ; https://docs.px4.io/ ; https://docs.ros.org/ . Versions and compatibility must be checked during implementation.

## 14. Handoff instructions for Claude and Codex

Treat this document as a proposed specification, not proof of existing implementation. Do not invent APIs, repository names, test results or completed modules. First inspect the actual YOLO Online Learner repository (previously identified as `lehelkovach/yolo-online-learner`) and ask for the exact KSG/NoShogo repository if unavailable. Identify the correct branch, commit, package entry points, license, test status, model dependencies and existing experiments. Produce `docs/reuse-audit.md` with file paths and evidence. Do not modify historical Pigeon code without authorization and IP clearance.

Then create an implementation plan limited to stages 0–4. Define typed observation, percept, concept artifact, capability manifest and experience contracts. Write tests first for serialization, deterministic simulation, agent isolation, idempotent publication, compatibility filtering and rollback. Implement a minimal in-memory fake KSG adapter for tests only, clearly labeled; integrate the real adapter before claiming KSG interoperability. Likewise use a deterministic fake encoder for unit tests, not for scientific results. Preserve existing learner behavior through regression tests.

First vertical slice: run two isolated processes in a seeded headless 3D simulation; A acquires a new concept, submits a candidate, validator evaluates it, B retrieves and imports the approved artifact, and an evaluator compares B against an independent baseline. Produce a machine-readable run manifest, metrics JSONL, summary table and reproducible command. Proposed CLI: `python -m raven.experiments.e001 --config configs/e001.yaml --seed 42`. This command is a target interface, not an existing executable.

For each coding iteration: state assumptions; list files changed; run targeted tests; report actual results and blockers; preserve unrelated changes; avoid claiming success if dependencies or tests fail. Keep PRs small. Do not add ROS, distributed GPU training, LLM agents, blockchain, humanoid support or consciousness claims to the MVP unless needed by an accepted experiment. Ask for a decision only when an unresolved choice materially blocks progress.

## 15. Immediate definition of done

Raven v0.1 is successful as an engineering prototype when two isolated simulated agents use real perceptual learning and a shared versioned memory service to exchange a validated concept, the recipient can use it on unseen observations, and the entire experiment can be reproduced from pinned dependencies and recorded seeds. Whether the transfer is scientifically superior is determined by the results, not by the architecture diagram.

The long-term objective is an interoperable intelligence network that enables compatible machines to accumulate, validate, exchange and compose knowledge and skills, while providing a research instrument for developmental cognition. Build the smallest learning loop first, establish evidence, then expand.

## 16. Limitations of this digest

This draft synthesizes prior conversations and reported research, not a fresh source-code audit, historical Pigeon document review, patent search or systematic literature review. Proposed schemas, module names, thresholds, algorithms, simulator choices and schedules are design decisions introduced for implementation planning. They should be revised against actual code and experimental evidence. The naming relationship among KnowShowGo, NoShowGo and NoShogo requires confirmation. No repositories were modified, no Codex task was launched, and no experiments were run in preparing this document.