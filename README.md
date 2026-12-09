<div align="center">

# Dual-Tree Progressive Disclosure (RSI-PT)

### Active, Self-Maintaining Dual Skill Trees for Frozen-Weight Continual Coding Agents

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2EA44F)](LICENSE)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-SWE--Chain--Evo%20%7C%20Flask--17%20%7C%20SWE--bench-6F42C1)](#experimental-results-flask-17)
[![Architecture](https://img.shields.io/badge/Architecture-Dual--Tree%20Progressive%20Disclosure-D97706)](#architecture-dual-tree-progressive-disclosure)

[**English**](README.md) · [**简体中文**](README_zh.md) · [**Documentation**](docs/README.md) · [**Third-Party & Upstreams**](THIRD_PARTY.md) · [**License**](LICENSE)

</div>

---

## Overview

Frozen-weight LLM coding agents operating on evolving software repositories must continually accumulate, refine, and reuse engineering knowledge across sequential milestones *(x<sub>t</sub>, R<sub>t</sub>)* (*t* = 1, …, *T*) without updating model parameters or accessing human gold patches. Existing online memory systems (e.g., **ReasoningBank / MaTTS**, **EvoMem**) rely on **passive flat dynamic RAG**: retrieved text snippets are unconditionally prepended to every rollout before inspecting code. Even single-tree skill stores mix **repository-specific mechanisms** with **cross-task debugging methodology**, and suffer from unguided parallel search or leaf drift over long chains.

**Dual-Tree Progressive Disclosure (RSI-PT)** addresses these limitations with a modular, versioned, self-maintaining architecture built around four design pillars:

1. **Orthogonal Dual Skill Trees (`specific` + `general`)**: Decouples *What to investigate* (repository-grounded mechanisms, symbol invariants, version-upgrade pitfalls) from *How to investigate* (transferable 5-stage engineering methodology: `explore`, `implement`, `verify`, `recover`, `budget`). Both trees are content-addressed, immutable per snapshot, and independently navigable via host-intercepted `rsi-tree` commands (`L0 → L1 → L2`).
2. **Pre-Solve Dual-Tree Planning (`4 Planned + 1 Free`)**: Before launching rollouts, a planner (`qwen3.8-max`) inspects both pre-task snapshots and allocates **4 complementary investigation starts** (`R0..R3`)—each pairing a distinct hypothesis, investigative strategy, read-only first check, falsification rule, and preloaded `L1` entry branch—while leaving **`R4` completely unguided (`free`)** as an intrinsic anti-contamination safety valve.
3. **Closed-Loop Self-Refine & Dual-Level Tree Maintenance**:
   - **Evidence-Grounded Self-Refine** audits candidate lessons against verified patches and related tree leaves (`keep / revise / duplicate → merge / defer` for specific leaves; `keep / generalize / merge_pending / drop` for general strategies).
   - **L2 Semantic Maintenance** splits mixed mechanisms, merges redundant leaves, disambiguates confusable titles, and updates stale entries across immutable versions.
   - **L1 Route Maintenance** dynamically grows, reuses, and reorganizes semantic `L1` navigation topics (`MIXED / CONFUSABLE / REDUNDANT`) with `@see` cross-links for the Specific Tree, and refreshes the 5 fixed stage summaries for the General Tree.
4. **Hardened Solver Runtime & Public-CI Guardrails**: Combines per-turn **live step/time budget reminders**, deterministic bash/XML **action-protocol extraction & repair**, idle-loop **pathology enforcement**, **bounded Best-of-5 proxy selection**, and fail-closed **spec-driven obsolescence triage** for version-upgrade public CI.

---

## Problem Formulation & Design Principles

Given a chronological stream of repository milestones *{(x<sub>t</sub>, R<sub>t</sub>)}* (*t* = 1, …, *T*), a frozen-weight solver policy *π<sub>θ</sub>* solves milestone *x<sub>t</sub>* inside isolated container snapshots of *R<sub>t</sub>* using only the committed pre-task snapshots *(T<sup>spec</sup><sub>t−1</sub>, T<sup>gen</sup><sub>t−1</sub>)*. Strict **temporal causality** holds: neither future milestones (> *t*) nor gold patches are ever exposed to the planner, solvers, or updaters.

| Challenge in Continual SWE Evolution | Limitation of Flat RAG / Single-Tree Stores | RSI-PT Dual-Tree Design |
|---|---|---|
| **Passive Pre-Solve Injection** | Top-*k* text is force-injected before reading code, broadcasting stale or mismatched priors across all rollouts. | **Active On-Demand Disclosure (`L0 → L1 → L2`)**: `L2` leaf bodies are never preloaded; solvers open leaves explicitly via `rsi-tree specific/general expand <id>` after confirming code evidence. |
| **Mechanism vs. Methodology Coupling** | Mixing repo-specific API invariants with general workflow tips dilutes both retrieval and cross-task transfer. | **Independent `specific` & `general` Trees**: Separate versioned stores, navigation stacks, and learning pipelines (`trace2skill_pass` vs. cross-rollout contrastive strategy induction with `≥ 2`-task corroboration). |
| **Redundant / Unstructured Parallel Rollouts** | Naive temperature sampling repeats identical failure modes; serial synthesis adds wall-clock bottlenecks. | **Pre-Solve Tree Planner (`4 Planned + 1 Free`)**: Concurrently launches 4 orthogonal planned starts with preloaded `L1` branches plus 1 completely free explorer (`R4`). |
| **Long-Horizon Leaf Drift & Bloat** | Append-only memories accumulate duplicates, mixed multi-bug notes, and stale routing summaries. | **Three-Stage Maintenance Pipeline**: Candidate **Self-Refine** (with verified-patch duplicate merge) → **L2 Semantic Maintenance** (split/merge/update) → **L1 Route Maintenance** (incremental topic mounting & boundary cleanup). |

---

## Architecture: Dual-Tree Progressive Disclosure

```mermaid
flowchart TD
    IN["Milestone x_t + Pre-Task Snapshots T_spec(t-1) & T_gen(t-1)"] --> PL["Pre-Solve Dual-Tree Planner (tree_planner.py)"]
    PL -->|"4 Complementary Plans (L1 Preloaded)"| R03["R0..R3: Planned Explorers (specific_path + general_path + hypothesis + first_check + switch_if)"]
    PL -->|"No Plan (Anti-Contamination Valve)"| R4["R4: Free Explorer (Full Access to Both Trees)"]

    R03 & R4 -->|"5 Parallel Containers · rsi-tree specific/general · Live Budget · Action Guard"| SOL["5 Candidate Patches & Trajectories"]
    SOL --> SEL["Bounded Proxy Best-of-5 Selection & Public CI / Formal Grading"]

    SEL --> TRK_S["Track A: Specific Tree Learning (What to Investigate)"]
    SEL --> TRK_G["Track B: General Tree Learning (How to Investigate)"]

    TRK_S --> S1["Failure (trace2skill_pass / trace2skill_first) + Success (success_to_tree)"]
    S1 --> S2["Evidence-Grounded Self-Refine (keep / revise / verified-patch merge / defer)"]
    S2 --> S3["L2 Semantic Maintenance (Split Mixed · Merge Redundant · Update Stale)"]
    S3 --> S4["L1 Route Maintenance (Incremental Topic Mounting · Reorganize · @see Links)"]

    TRK_G --> G1["Adaptive Turning-Point Step Sampler (<= 40 Salient Steps / Rollout)"]
    G1 --> G2["Cross-Rollout Contrastive Induction (Corroborate Pending + <= 2 New Strategies)"]
    G2 --> G3["General Self-Refine (keep / generalize / merge_pending / drop)"]
    G3 --> G4["Cross-Task Promotion (>= 2 Distinct Tasks) + L2 Semantic & L1 Stage Refresh"]

    S4 & G4 --> CMT["Single Atomic Checkpoint Commit (checkpoint.json -> T_spec(t) & T_gen(t))"]
    CMT -->|"Next Milestone t+1"| IN
```

### 1. Orthogonal Dual Skill Trees (`L0 → L1 → L2`)

Both trees share strict schema validation, content-addressed immutable versioning, and active host-intercepted disclosure ([dual_tree.py](rsi/skills/dual_tree.py), [progressive_tree.py](rsi/skills/progressive_tree.py)):

- **Specific Tree (`specific`, *What to investigate*)**:
  - Seeded from [general-python-swe.yaml](skills/progressive/general-python-swe.yaml) and persisted as immutable YAML snapshots under `trees/versions/<sha256>.yaml`.
  - **L0 (`contract`)**: Compact repository contract and top-level directory; never leaks `L2` bodies.
  - **L1 (`infra_probe` & dynamic `route`)**: Read-only environment probes (`src/` vs. root layout, test harness config) alongside semantically maintained `l1-topic-<slug>` navigation topics with optional `see_also` cross-links.
  - **L2 (`skill` leaves)**: Concrete repository mechanisms (`premise`, `operation`, `verification`, `exclusions`, `provenance`, `calibration`) naming exact source symbols, triggers, fixes, and focused checks.
- **General Tree (`general`, *How to investigate*)**:
  - Seeded from [general-strategies.yaml](skills/progressive/general-strategies.yaml) and persisted with its private `pending` candidate pool under `general-trees/versions/<sha256>.json`.
  - Organized into **5 fixed workflow stages** at `L1`: `g1-explore` (Exploration & Localization), `g1-implement` (Implementation & Compatibility), `g1-verify` (Verification & Regression), `g1-recover` (Failure Recovery), and `g1-budget` (Budget & Convergence).
  - Learned `g2-learned-<slug>` leaves store strictly repository-agnostic engineering procedures (no repository names, code snippets, or shell commands).

**Active Dual-Tree Navigation Protocol** (host-intercepted; never executes inside the container shell):
- Each tree maintains an **independent navigation stack** per rollout.
- Solvers issue pure standalone commands (up to 3 chained via `&&`):
  - `rsi-tree specific show` / `rsi-tree specific expand <id>` / `rsi-tree specific back`
  - `rsi-tree general show` / `rsi-tree general expand <id>` / `rsi-tree general back`
- `expand` only opens listed `children` or `see_also` nodes from the current position; `L2` bodies remain invisible until expanded.

### 2. Pre-Solve Dual-Tree Planner (`4 Planned + 1 Free`)

Before the 5 parallel containers launch, [tree_planner.py](rsi/skills/tree_planner.py) feeds the task prompt and compact indices of both pre-task trees to `qwen3.8-max`:
- Generates **4 validated, non-duplicate directions** (`R0..R3`), each containing `specific_path`, `general_path`, `hypothesis`, `strategy`, a read-only `first_check`, and a falsifying `switch_if` condition.
- Automatically preloads each planned rollout's starting `L1` branch (`specific` and/or `general`) into its initial guide while keeping all `L2` leaves strictly on demand.
- Leaves **`R4` completely unplanned (`free`)** with full access to both trees, guaranteeing an unconditioned exploration path even if the planner or historical tree is misaligned.
- Gracefully degrades to orthogonal fallback heuristics if planning fails or times out.

### 3. Track A: Specific Tree Learning & Self-Maintenance

Driven by [tree_learning.py](rsi/expansion/tree_learning.py), [skill_refinement.py](rsi/expansion/skill_refinement.py), [semantic_maintenance.py](rsi/skills/semantic_maintenance.py), and [route_maintenance.py](rsi/skills/route_maintenance.py):

1. **Multi-Mode Experience Extraction (Zero Gold-Patch Access)**:
   - **`trace2skill_pass` (canonical in `pt-dual-tree.yaml`)**: Runs formal PASS-gated Trace2Skill ReAct diagnosis on up to `max_failure_rollouts` failed trajectories (`diagnostic-final.patch` verified by formal `PASS` + patch-hash gate) alongside `success_to_tree` on passing trajectories. Uses repository-specific extraction prompts ([prompts.py](rsi/skills/trace2skill/prompts.py)) that preserve exact symbols, triggers, boundaries, and verification checks without synthetic expansion overhead.
   - **`trace2skill_first` (in `pt-planned4-free1.yaml` / `pt-parallel5-ci-feedback.yaml`)**: Pairs Trace2Skill diagnosis and `M0` mechanism induction with optional in-repo cross-path `Diverge` synthetic bug verification (Three-Evidence Gate: active leaf navigation + action adoption + native behavioral test pass).
   - **Zero-GT (`Update-Before-Score`)**: Physical update-before-score via Proxy Judge confidence guardrails (`online_zero_gt`).
2. **Evidence-Grounded Self-Refine (`skill_refinement.py`)**:
   - Retrieves the top-3 token-overlapping existing leaves as context and audits each candidate against current-task verified patches.
   - Outputs `keep`, `revise` (field-bounded rewrite of `trigger_conditions`, `applicability_boundary`, `invariant_behavior`, or `check`), `defer`, or `duplicate`.
   - When `duplicate` is flagged, a dedicated `MERGE_PROMPT` independently compares `trigger`, `operation`, and `check` coverage (`covered / new / conflict`) grounded in verified patches to decide `keep_existing`, `distinct`, or a versioned in-place `LeafMerge` on provisional leaves.
3. **L2 Semantic Maintenance (`semantic_maintenance.py`)**:
   - Reviews all editable learned `L2` leaves in a single pass to **split** mixed mechanisms, **merge** redundant triggers/actions, **disambiguate** confusable titles, and **update** stale guidance—creating a new immutable snapshot while preserving provenance (`derived_from`, `source_tasks`).
4. **L1 Route Maintenance (`route_maintenance.py`)**:
   - Incrementally mounts incoming/rewritten `L2` leaves into the best-fitting existing `L1` topic (reusing its ID and broadening its description if appropriate) or creates a new `l1-topic-<slug>` branch when no existing topic fits.
   - Audits existing `L1` semantic boundaries for `MIXED`, `CONFUSABLE`, and `REDUNDANT` topics, prunes empty routes, maintains cross-topic `see_also` links, and never alters `L2` leaf contents.

### 4. Track B: General Tree Continual Learning

Driven by [general_learning.py](rsi/skills/general_learning.py) independently from repository-specific updates:

1. **Adaptive Turning-Point Step Sampler**: Computes per-rollout telemetry (`nonzero_rc_steps`, `longest_fail_streak`, `fail_to_pass_recoveries`, `verify_runs`, `tree_ops`). For long runs (> 20 steps), `qwen3.8-max` selects up to 40 turning-point step sequences per rollout from a compact full-trace index (with a deterministic turning-point fallback sampler).
2. **Cross-Rollout Contrastive Strategy Induction**: Compares all 5 trajectories—using failures as counterexamples—to (i) **corroborate** existing `pending_candidates` (without consuming the new-strategy cap) and (ii) propose at most **2 new transferable strategies**, each strictly tied to a real observed `(rollout, sequence)` step from a passing trajectory.
3. **General Self-Refine Gate**: Reviews each proposed strategy (`keep`, `generalize`, `merge_pending`, `drop`) to strip repository/framework specifics and merge semantically identical strategies into existing pending entries.
4. **Cross-Task Corroboration Promotion**: New strategies wait privately in `pending` (invisible to solvers) and promote to published `g2-learned-<slug>` leaves only after accumulating evidence across **`>= 2` distinct tasks** (at most one vote per task).
5. **General Semantic & Route Refresh**: Runs L2 semantic deduplication/splitting on learned general leaves and updates the 5 fixed `L1` stage summaries (`g1-explore` … `g1-budget`) without changing stage membership, with safe fallback to L2-only saves if L1 edits fail validation.

### 5. Execution Hardening, Budget Control & Public-CI Triage

- **Live Per-Turn Budget Reminder** ([live_budget.py](rsi/agent/live_budget.py)): Injects remaining call budget, solver vs. format-repair usage, and remaining wall time before every solver turn, escalating convergence guidance at `<= 50`, `<= 30`, `<= 15`, and `<= 5` calls left.
- **Deterministic Action Protocol & Repair** ([action_protocol.py](rsi/agent/action_protocol.py)): Extracts single bash commands from fenced code blocks or leaked Qwen/Anthropic XML tool wrappers (`<tool_call><function=bash>...`), strips trailing XML closing tags while verifying closed heredocs, and invokes bounded LLM repair on malformed outputs.
- **Bounded Best-of-5 Proxy Selection** ([runner.py](rsi/agent/runner.py)): In 5-rollout Dual-Tree runs, applies the bounded Proxy Judge to select a candidate rollout from visible diffs and local checks (diagnostic in training; submission selector in evaluation), keeping all-route CI supervision independent.
- **Spec-Driven Obsolescence Triage** ([spec_obsolescence.py](rsi/benchmarks/spec_obsolescence.py)): Fail-closed, read-only, disk-cached triage gate for version-upgrade public CI (where only the previous release's test suite is available). Never edits `tests/`, invokes zero LLM calls on clean passes / fatal crashes / excessive failures (`> max_candidates`), and waives a failing old test as `obsolete_by_spec` **only** when backed by a verbatim/grounded quote (`>= 15` chars) from the public upgrade specification; all other failures fail closed as `true_regression`.
- **Single Atomic Checkpoint Commit** ([checkpoints.py](rsi/experiment/checkpoints.py)): Advances `checkpoint.json` atomically across `current_tree_version` (Specific YAML), `current_general_version` (General JSON), and task reports, verifying full cryptographic hash chains on `--resume`.

---

## Experimental Results (Flask-17)

We evaluate all methods on **Flask-17** (`pallets/flask`, 17 sequential release upgrades from `2.0.1` to `2.3.3`, 152 target assertions total) under an aligned runtime harness: `qwen3.8-flash` solver + `qwen3.8-max` planner / proxy judge / updater, `step_limit = 150`, per-turn `[Live budget]` reminders, and v2 deterministic bash/XML action-protocol cleaning.

- **Chain (Micro) F1**: Aggregated TP / FP / FN across all 17 sequential releases.
- **Macro F1**: Unweighted average of per-release F1 across the 17 milestones.
- For 5-rollout methods, we report **Mean@5** (average across all 5 trajectories), **Best-of-5** (proxy-judge selected submission), and **Oracle@5** (best trajectory upper bound per milestone).

| Method | Rollouts / Temp | Mean@5 Chain F1 | Mean@5 Macro F1 | Best-of-5 Chain F1 *(P / R)* | Best-of-5 Macro F1 | Oracle@5 Chain F1 | Oracle@5 Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **EvoMem v2** (`aligned-evomem-v2`) | 1 / `T = 0.0` | — | — | **44.55%** *(90.0% / 29.6%)* | **27.18%** | — | — |
| **MaTTS v2** (`04-matts-v2`, Flat RAG) | 5 / `T = 0.7` | 31.90% | 22.18% | 39.79%\* *(97.4% / 25.0%)* | 24.86%\* | 44.67% | 29.92% |
| **RSI-PT Dual-Tree** (`03-dual`) | 5 / `T = 0.7` | 35.42% | 23.42% | 37.62%\* *(76.0% / 25.0%)* | 24.34%\* | 45.77% | 30.99% |
| **RSI-PT Dual-Tree + L1 Preload** (`03-dual-l1-t02-no-wall`) | 5 / `T = 0.2` | 34.35% *(35.49%†)* | 24.25% *(24.38%†)* | 38.74% *(94.9% / 24.3%)* | 25.31% | **49.76%** *(43.65%†)* | **32.99%** *(30.84%†)* |

<sub>\* Selector variants on identical 5-rollout pools: `04-matts-v2` online proxy selector achieves `39.79%` Chain F1 / `24.86%` Macro F1 (`38.09%` / `24.08%` under updated selector); `03-dual` (`T = 0.7`) achieves `37.18%` / `24.15%` online (`37.62%` / `24.34%` under updated selector).<br>† Re-running the 6 wall-time-truncated rollouts (`flask-04-2.1.0` r0/r2/r3/r4, `flask-08-2.2.0` r3/r4) without wall-time cap (`-filled`) lifts Mean@5 to `35.49%` Chain F1 (Precision `73.4%`) / `24.38%` Macro F1 while keeping Best-of-5 at `38.74%` / `25.31%`.<br>‡ Single-rollout deterministic Dual-Tree (`03-dual-l1-single-t00`, 1 rollout, `T = 0.0`) is currently running (preliminary `3/17` releases: `66.67%` Chain F1, `100.0%` Precision, `50.0%` Recall).</sub>

**Key Observations:**
1. **Higher Per-Rollout Quality & Exploration Ceiling**: Among 5-way parallel methods, Dual-Tree beats flat-RAG `MaTTS v2` by **+3.52 pp** (`T = 0.7`) to **+3.59 pp** (`T = 0.2` filled) on Mean@5 Chain F1 (`35.42%` / `35.49%` vs. `31.90%`) and **+2.20 pp** on Mean@5 Macro F1 (`24.38%` vs. `22.18%`). On Oracle@5 upper bound, Dual-Tree + L1 Preload reaches **`49.76%` Chain F1 / `32.99%` Macro F1** (`+5.09 pp` / `+3.07 pp` over `MaTTS v2`).
2. **L1 Preloading + Lower Temperature Sharpens Precision**: Moving Dual-Tree from `T = 0.7` to `T = 0.2` with `L1` branch preloading raises Best-of-5 Precision from `76.0%` to **`94.9%`** and improves Best-of-5 Macro F1 to **`25.31%`** (surpassing both `03-dual T = 0.7` and `MaTTS v2`).
3. **Proxy-Selection Gap vs. Deterministic Single-Rollout (`EvoMem v2`)**: Single-rollout `T = 0.0` `EvoMem v2` reaches `44.55%` Chain F1 / `27.18%` Macro F1, showing that closing the **~11 pp** gap between Best-of-5 (`38.74%`) and Oracle@5 (`49.76%`)—alongside completing the deterministic `T = 0.0` Dual-Tree run—is the primary remaining lever on long multi-release chains.

<details>
<summary><b>Per-Release Flask-17 Breakdown (17 Milestones: <code>2.0.1</code> → <code>2.3.3</code>)</b></summary>

| # | Release | EvoMem v2 (`1 / T=0.0`) | MaTTS v2 (`sel / mean / best`) | Dual-Tree `T=0.7` (`sel / mean / best`) | Dual-Tree + L1 `T=0.2` (`sel / mean / best`) |
|---:|---|---:|---:|---:|---:|
| 01 | `2.0.1` | 0.6250 | 0.7059 / 0.6569 / 0.7059 | 0.7059 / 0.6635 / 0.7059 | 0.7059 / 0.5599 / 0.7059 |
| 02 | `2.0.2` | 0.7059 | 0.7778 / 0.6792 / 0.7778 | 0.7059 / 0.5939 / 0.7059 | 0.7778 / 0.7203 / 0.7778 |
| 03 | `2.0.3` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| 04 | `2.1.0` | 0.2000 | 0.2069 / 0.1657 / 0.2667 | 0.0741 / 0.2043 / 0.2667 | 0.2069 / 0.1980 / 0.6316 |
| 05 | `2.1.1` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| 06 | `2.1.2` | 0.3333 | 0.3333 / 0.3333 / 0.3333 | 0.3333 / 0.2666 / 0.3333 | 0.3333 / 0.2666 / 0.3333 |
| 07 | `2.1.3` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0889 / 0.4444 | 0.0000 / 0.1000 / 0.5000 |
| 08 | `2.2.0` | 0.7018 | 0.5532 / 0.3082 / 0.5532 | 0.5172 / 0.4340 / 0.6154 | 0.5106 / 0.4096 / 0.5106 |
| 09 | `2.2.1` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | `2.2.2` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | `2.2.3` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| 12 | `2.2.4` | 0.3333 | 0.0000 / 0.2000 / 0.3333 | 0.3333 / 0.2000 / 0.3333 | 0.3333 / 0.2666 / 0.3333 |
| 13 | `2.2.5` | 0.5000 | 0.5000 / 0.5000 / 0.5000 | 0.2857 / 0.3286 / 0.5000 | 0.2857 / 0.4143 / 0.5000 |
| 14 | `2.3.0` | 0.5714 | 0.5000 / 0.4406 / 0.7143 | 0.5000 / 0.5847 / 0.7143 | 0.5000 / 0.5707 / 0.6667 |
| 15 | `2.3.1` | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| 16 | `2.3.2` | 0.3636 | 0.3636 / 0.3158 / 0.6154 | 0.3636 / 0.3309 / 0.3636 | 0.3636 / 0.3309 / 0.3636 |
| 17 | `2.3.3` | 0.2857 | 0.2857 / 0.1714 / 0.2857 | 0.2857 / 0.2857 / 0.2857 | 0.2857 / 0.2857 / 0.2857 |

</details>

---

## Configuration Presets & Unified Harness

### Progressive Tree Configuration Matrix

| Agent Config | Allocation | Trees | Failure Pipeline | Refinement & Maintenance |
|---|---|---|---|---|
| **[pt-dual-tree.yaml](configs/agent/pt-dual-tree.yaml)** *(Canonical v2.0)* | `dual_tree` (`4 planned + 1 free`) | `specific` + `general` | `trace2skill_pass` (`max_failure_rollouts: 2`, no expansion) | `self_refine` + `semantic_maintenance` + `route_maintenance` |
| [pt-planned4-free1.yaml](configs/agent/pt-planned4-free1.yaml) | `tree_planned` (`4 planned + 1 free`) | `specific` only | `trace2skill_first` + `open_root_expansion` | `self_refine` + deterministic L1 `routes` compaction |
| [pt-parallel5-ci-feedback.yaml](configs/agent/pt-parallel5-ci-feedback.yaml) | `complementary` (5 fixed roles) | `specific` only | `trace2skill_first` + `open_root_expansion` | `self_refine` + deterministic L1 `routes` compaction |
| [zero-gt-pt-online-noh0.yaml](configs/agent/zero-gt-pt-online-noh0.yaml) | `complementary` (Zero-GT) | `specific` only | `Update-Before-Score` proxy contrast | Proxy confidence guardrails + `regroup` |

### Unified Benchmark Harness & Supported Frameworks

All frameworks share the exact same solver loop, `step_limit` / live budget reminders, v2 action-protocol parser, Docker evaluation backend, token accounting, and atomic checkpoints:

| Framework | Canonical Config(s) | Knowledge Store | Supervision & Update Protocol |
|---|---|---|---|
| **RSI-PT (Dual-Tree)** | [pt-dual-tree.yaml](configs/agent/pt-dual-tree.yaml) | Content-addressed Dual YAML/JSON trees (`specific` + `general`) with active `rsi-tree` disclosure | Public CI / formal PASS-gated `trace2skill_pass` + `success_to_tree` + Self-Refine + L2/L1 maintenance + `>= 2`-task General Tree promotion |
| **`matts`** | [aligned-matts-qwen38-flash.yaml](configs/agent/aligned-matts-qwen38-flash.yaml) · [aligned-matts-deepseek-v41-flash-1017.yaml](configs/agent/aligned-matts-deepseek-v41-flash-1017.yaml) | Append-only flat reasoning bank (`matts/versions/<hash>.json`), BM25 + symbol/path top-*k* injection | Zero-GT `Update-Before-Score` parallel self-contrast ([ReasoningBank / MaTTS](https://arxiv.org/abs/2509.25140)) |
| **`evomem`** | [aligned-evomem-v2.yaml](configs/agent/aligned-evomem-v2.yaml) | Append-only 7-tuple patch memory (`evomem/versions/<hash>.json`) | Strictly unsupervised online patch summarization ([EvoArena](https://arxiv.org/abs/2606.13681) App. F.2 & G.2) |
| **`trace2skill`** | `skill_update_method: trace2skill` | `SKILL.md` + `references/*.md` directory | Formal supervision + ReAct failure repair (`PASS` hash gate) + MAP/REDUCE/APPLY ([Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)) |
| **`reasoningbank`** | `skill_update_method: reasoningbank` | Unified `SKILL.md` document | Formal 5-route self-contrast document rewrite with bounded repair |

Supported solver models ([rsi/core/config.py](rsi/core/config.py)): `qwen3.8-flash`, `qwen3.8-max`, `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017`, and `gpt-6-luna`.

---

## Installation & Environment Setup

### Prerequisites
- **Python** `>= 3.11`
- Local **Docker** daemon (required for live SWE-bench / SWE-Chain-Evo containers; not required for offline unit tests)
- **External dependency root (`RSI_DEPENDENCY_ROOT`)**: Points to pinned upstream solver/benchmark dependencies (`vendor/reasoning-bank` mini-SWE-agent, SWE-bench/Harbor, cached datasets; defaults to `D:/RSI`). Exact commits are locked in [upstreams.lock.json](upstreams.lock.json) and documented in [THIRD_PARTY.md](THIRD_PARTY.md).

### Setup & Verification

```bash
# 1. Install package (add ".[routing]" for pinned P2/P2.1 tokenizers)
pip install -e .

# 2. Configure API keys (gitignored; never written to logs or YAML configs)
cp .env.example .env

# 3. Validate environment, pinned upstream hashes, Docker, and credentials (0 tokens)
python -m rsi.cli doctor

# 4. Run offline unit tests for the Dual-Tree & maintenance architecture (no API calls, no Docker)
PYTHONPATH=tests python -X utf8 -m unittest \
  test_dual_tree test_tree_planner test_l2_semantics \
  test_route_maintenance test_skill_self_refine test_spec_obsolescence -q

# 5. Run full offline regression suite
python -X utf8 -m unittest discover -s tests -q
```

---

## Running Experiments

### Dual-Tree Progressive Disclosure (Canonical v2.0)

```bash
# Run Dual-Tree (Specific + General trees, 4 Planned + 1 Free, Self-Refine + L2/L1 Maintenance)
python -m rsi.cli run \
  --config configs/agent/pt-dual-tree.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-dual-tree

python -m rsi.cli run \
  --config configs/agent/pt-dual-tree.yaml \
  --tasks tasks/click-chain-15-specified.json \
  --label click15-dual-tree
```

### Single-Tree Planned `4+1` & Aligned Baselines

```bash
# Single-Tree Planned (4 Planned + 1 Free, trace2skill_first + Diverge expansion)
python -m rsi.cli run \
  --config configs/agent/pt-planned4-free1.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-planned4-free1

# Aligned MaTTS (5-way parallel flat RAG, Qwen3.8-Flash or DeepSeek-V4.1-Flash-1017)
python -m rsi.cli matts \
  --config configs/agent/aligned-matts-qwen38-flash.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-aligned-matts

# Aligned EvoMem v2 (single-rollout unsupervised patch memory)
python -m rsi.cli evomem \
  --config configs/agent/aligned-evomem-v2.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-aligned-evomem-v2
```

### Atomic Resume & Result Aggregation

```bash
# Resume cleanly from the first uncommitted task (verifies both Specific & General tree hash chains)
python -m rsi.cli run --resume <path/to/run_dir>
python -u -X utf8 scripts/monitor_experiment.py --resume <path/to/run_dir>

# Cross-run evaluation summaries
python scripts/summarize_progressive_runs.py --help
python scripts/summarize_evoarena_baselines.py --help
```

---

## Repository Structure & Documentation

```text
.
├── rsi/
│   ├── cli.py                          # Unified CLI (`run`, framework aliases, `doctor`)
│   ├── agent/
│   │   ├── runner.py                   # Dual-tree planner wiring, 5-way orchestration, dual commit loop
│   │   ├── execution.py                # Isolated rollout runner, dual-tree session binding, live budget injection
│   │   ├── live_budget.py              # Per-turn step & wall-time budget reminders with staged convergence cues
│   │   └── action_protocol.py          # Deterministic bash/XML tool extraction, tag stripping & format repair
│   ├── benchmarks/
│   │   ├── spec_obsolescence.py        # Fail-closed, quote-grounded old-test obsolescence triage for public CI
│   │   └── ...                         # SWE-Chain-Evo, SWE-bench, and Harbor backends
│   ├── core/                           # Strict config validation, model transport, thinking-stream archival
│   ├── expansion/
│   │   ├── tree_learning.py            # `trace2skill_pass`, `trace2skill_first`, `success_to_tree`, Zero-GT learning
│   │   ├── skill_refinement.py         # Evidence-grounded Self-Refine & verified-patch duplicate LeafMerge
│   │   └── ...                         # M0 induction, cross-path Diverge verification, predictive expansion
│   ├── experiment/                     # Atomic per-task checkpoints (Specific + General hash chains), metrics
│   ├── frameworks/                     # Pluggable baselines (`matts`, `evomem`, `trace2skill`, `reasoningbank`)
│   └── skills/
│       ├── dual_tree.py                # Dual-tree view, scoped navigation guide, L1 preloading
│       ├── tree_planner.py             # Pre-solve 4-planned + 1-free direction planner & path validation
│       ├── general_learning.py         # Adaptive turning-point sampler, contrastive induction, >=2-task promotion
│       ├── semantic_maintenance.py     # L2 semantic review (split mixed, merge redundant, update stale)
│       ├── route_maintenance.py        # L1 dynamic topic mounting, reorganization & stage-summary refresh
│       ├── progressive_tree.py         # Core `rsi-tree` runtime, schema validation, versioned YAML commits
│       └── ...                         # Proxy judge, Trace2Skill integration, P0–P4 directory routing
├── configs/{agent,benchmark}/          # Dual-tree (`pt-dual-tree`), `pt-planned4-free1`, aligned baselines
├── skills/progressive/                 # Seed trees: `general-python-swe.yaml` (Specific) & `general-strategies.yaml` (General)
├── tasks/                              # Specified SWE-Chain-Evo milestone manifests
├── scripts/                            # Live monitors, replay tools, and multi-run aggregators
├── docs/                               # Architecture specs, P0–P4 routing docs, and validation reports
└── tests/                              # Deterministic offline unit & integration regression suite
```

Full documentation index: [docs/README.md](docs/README.md) · [Progressive Tree Plan](docs/progressive_tree_plan.md) · [L1 Online Growth](docs/progressive_tree_l1_growth.md) · [Diverge Synthesis](docs/扩题算法说明.md) · [Formal PASS Gate](docs/failure-pass-filter.md) · [Offline Validation](docs/validation.md).

---

## Citation & Attribution

If you build upon this codebase or experimental harness, please cite this repository alongside the upstream benchmarks and baselines pinned in [THIRD_PARTY.md](THIRD_PARTY.md) and [upstreams.lock.json](upstreams.lock.json):

```bibtex
@misc{rsi_progressive_tree_2026,
  title  = {Dual-Tree Progressive Disclosure (RSI-PT): Active, Self-Maintaining Dual Skill Trees for Frozen-Weight Continual Coding Agents},
  author = {steinwey},
  year   = {2026},
  url    = {https://github.com/steinwey/rsi-progressive-tree}
}
```

This repository pins and adapts components from [Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill), [google-research/reasoning-bank](https://github.com/google-research/reasoning-bank), [Aiden0526/EvoArena](https://github.com/Aiden0526/EvoArena), [SWE-bench](https://github.com/SWE-bench/SWE-bench), [harbor-framework/harbor](https://github.com/harbor-framework/harbor), and [anthropics/skills](https://github.com/anthropics/skills). Released under the [Apache License 2.0](LICENSE).
