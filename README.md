<div align="center">

# Progressive Disclosure Tree (RSI-PT)

### Active, Verified Continual Skill Trees for Frozen-Weight Coding Agents

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2EA44F)](LICENSE)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-SWE--Chain--Evo%20%7C%20SWE--bench%20%7C%20Harbor-6F42C1)](#experimental-results)
[![Protocol](https://img.shields.io/badge/Setting-Frozen--Weight%20Online%20Evolution-D97706)](#method-progressive-disclosure-tree-v10)

[**English**](README.md) · [**简体中文**](README_zh.md) · [**Documentation**](docs/README.md) · [**Third-Party & Upstreams**](THIRD_PARTY.md) · [**License**](LICENSE)

</div>

---

## Abstract / TL;DR

Frozen-weight LLM coding agents deployed on evolving repositories must continually accumulate, verify, and reuse engineering experience across sequential milestones *(x<sub>t</sub>, R<sub>t</sub>)* (*t* = 1, …, *T*) without updating model parameters or accessing gold patches. Existing online memory systems (e.g., **MemPrompt**, **ReasoningBank / MaTTS**, **EvoMem**) rely on **passive flat dynamic RAG**: retrieved text snippets are unconditionally prepended to every solver prompt prior to code inspection. We observe that in multi-milestone software engineering, flat dynamic RAG suffers from **(i) passive injection contamination** (broadcasting mismatched or false-positive priors across all rollouts), **(ii) a specificity–bloat dilemma** (dense code invariants bloat flat prompts while abstract tips lack diagnostic leverage), and **(iii) coupled label and generalization noise**.

We introduce **Progressive Disclosure Tree (RSI-PT)**, a versioned, content-addressed external skill tree (`L0 → L1 → L2`) paired with **pure 5-way parallel complementary exploration** and **in-repo cross-path synthetic verification**:
- Solvers start with only a compact `L0` root contract and **actively disclose** `L1` probes/routes and `L2` repository-grounded leaves on demand via host-intercepted commands (`rsi-tree show / expand / back / other`).
- Across **25 SWE-Chain-Evo milestones (125 trajectories)** under the harshest Zero-GT (`Update-Before-Score`) stress test, **RSI-PT is the only method that outperforms both a pure 5-way parallel baseline (`Frozen-5`) and flat-RAG `MaTTS` on `Avg@5` on both chains** (`55.2%` vs. `52.0%` / `52.0%`) at virtually identical token cost (`+4.1%`), whereas flat-RAG `MaTTS` degrades below `Frozen-5` on high-overlap repositories (`38.7%` vs. `40.0%`).
- Under post-submission binary CI outcome feedback (**Online Test-then-Learn**, strictly zero gold-patch access), candidate failure leaves are further gated by **in-repo cross-path synthetic bug variants** (`Diverge → Solve → Three-Evidence Gate`) before committing to the tree.

---

## Problem Formulation & Motivation

Consider a sequential repository evolution stream *{(x<sub>t</sub>, R<sub>t</sub>)}* (*t* = 1, …, *T*) where a frozen-weight policy *π<sub>θ</sub>* solves milestone *x<sub>t</sub>* inside isolated container snapshots of *R<sub>t</sub>* using only the external knowledge artifact *T<sub>t−1</sub>* committed after milestone *t − 1*. Strict **temporal causality** holds: neither future milestones (> *t*) nor human gold patches are ever exposed to *π<sub>θ</sub>* or the updater.

| Failure Mode of Passive Flat Dynamic RAG | Consequence in Evolving SWE Repositories | RSI-PT Design Countermeasure |
|---|---|---|
| **Passive Pre-Solve Injection** | Top-*k* flat snippets are force-injected before inspecting files, propagating false positives to unrelated subsystems (observed on Click `000 → 008`). | **Active On-Demand Disclosure (`L0 → L1 → L2`)**: zero leaf text in initial prompt; leaves open only via explicit `rsi-tree expand <id>` after code evidence matches. |
| **Specificity–Bloat Trade-off** | Detailed file paths, sentinel contracts, anti-patterns, and `pytest` checks bloat flat prompts; short generic slogans fail to guide real patches. | **Hierarchical Index + Dense L2 Leaves**: compact `L0`/`L1` routing with deterministic zero-LLM `regroup` compaction isolates high-density `L2` leaves per subsystem. |
| **Label & Generalization Noise** | Zero-GT proxy judging introduces false positives; even with binary CI feedback, single-issue takeaways overfit to one call site. | **Two-Stage Denoising**: (A) post-submission binary CI outcome feedback + **in-repo cross-path synthetic verification (3-evidence gate)**; (B) out-of-tree `open_root` parallel safety valve. |

---

## Method: Progressive Disclosure Tree (v1.0)

Our canonical **v1.0** architecture converges to a clean, deterministic **pure 5-way parallel** design (`allocation: complementary`, zero serial bottleneck) sharing identical solver runtime and atomic checkpoint infrastructure across two learning protocols.

```mermaid
flowchart TD
    T["Milestone x_t + Committed Tree T_(t-1) (L0 Contract Only)"] --> P["5-Way Parallel Complementary Exploration (5 Isolated Containers)"]
    P --> R0["R0: primary_input"]
    P --> R1["R1: primary_output"]
    P --> R2["R2: competing_sibling"]
    P --> R3["R3: adjacent_entry"]
    P --> R4["R4: open_root (Out-of-Tree Safety Valve)"]

    R0 & R1 & R2 & R3 & R4 -->|"Active Disclosure: rsi-tree show / expand / back / other"| S["5 Candidate Patches & Local Trajectories"]
    S --> M{"Continual Learning Protocol"}

    M -->|"Protocol A: Online Test-then-Learn (Binary CI Pass/Fail, No Gold Patch)"| G["Blind Score Milestone t -> Lock Pass@5 & Avg@5"]
    G --> A1["Failure Branch: Trace2Skill Diagnosis + M0 Induction"]
    A1 --> A2["In-Repo Cross-Path Diverge Variant -> Three-Evidence Gate"]
    G --> A3["Success Branch: Passing Trajectories -> Success Leaf"]
    A2 & A3 --> RG["Deterministic L1 Facet Compaction (regroup) -> Atomic Commit T_t"]

    M -->|"Protocol B: Zero-GT Online Stress Test (Update-Before-Score)"| J["Proxy Judge (Visible Diffs & Local Tests Only, Confidence Guardrails)"]
    J --> U["High-Confidence Contrast / Success Leaf Distillation -> T_t"]
    U --> G2["Post-Update Formal Grading & Audit (All 5 Routes)"]
    G2 --> RG2["Atomic Checkpoint Commit"]

    RG & RG2 -->|"Next Milestone t+1"| T
```

### 1. Three-Level On-Demand Skill Tree (`L0 → L1 → L2`)
Starting from a repository-agnostic seed tree ([general-python-swe.yaml](skills/progressive/general-python-swe.yaml)), every tree commit produces an immutable, content-addressed YAML artifact (`trees/versions/<sha256>.yaml`):
- **L0 (`contract`)**: Compact top-level behavioral contract; never leaks leaf contents.
- **L1 (`infra_probe` & `route`)**:
  - Read-only `infra_probe` checks (package layout, test harness) structurally protected from learning overwrites.
  - Deterministic, zero-LLM semantic `route` buckets grown automatically via `regroup_open_leaves` once ≥ 2 direct leaves share an engineering facet (`input`, `validate`, `output`, `state`, `workflow`, etc.), with soft `@see` cross-links for secondary facets.
- **L2 (`skill` leaves)**: Structured, repository-grounded guidance (`premise`, `operation`, `verification`, `exclusions`, `provenance`, `calibration`), served only after explicit `rsi-tree expand <id>`.

### 2. Pure 5-Way Parallel Complementary Exploration
All 5 isolated containers launch concurrently (`rollouts: 5`, `rollout_workers: 5`, `qwen3.8-flash`, `T = 0.7`), sharing the same `L0` summary with one complementary exploration directive appended per route ([progressive_tree.py](rsi/skills/progressive_tree.py)):
- `R0 (primary_input)` — prioritize input/argument parsing boundaries;
- `R1 (primary_output)` — prioritize return values, formatting, and exception paths;
- `R2 (competing_sibling)` — test the most easily confused competing explanation (`rsi-tree back` on refutation);
- `R3 (adjacent_entry)` — inspect an alternative call site or adjacent code path;
- `R4 (open_root)` — stay out-of-tree (`rsi-tree other`), serving as an intrinsic contamination safeguard against stale or mismatched leaves.

### 3. Dual Continual Learning Protocols (Zero Gold-Patch Access)
- **Protocol A — Online Test-then-Learn with Binary CI Feedback (`pt-parallel5-ci-feedback.yaml`)**:
  1. Milestone *t* is solved and formally graded blind to lock `Pass@5` and `Avg@5` (gold patches are never read).
  2. *Failure branch (`trace2skill_first`)*: `qwen3.8-max` diagnoses failing routes in isolated containers (verified via formal `PASS` + SHA-256 patch identity), induces mechanism `M0`, and synthesizes a behavioral bug variant on a **different natively-tested code path** in the ≤ *t* snapshot (`Diverge`). A candidate leaf commits as `cross_path_verified=True` only upon passing the **Three-Evidence Gate** (active leaf navigation + action adoption + native behavioral test pass); otherwise it revises to `M1`, falls back to `provisional` when `origin_pass=True` and no alternate path exists, or enters `pending_pool`.
  3. *Success branch (`success_to_tree`)*: Passing trajectories distill verified success leaves directly into the tree.
- **Protocol B — Zero-GT Online Robustness (`zero-gt-pt-online-noh0.yaml`)**:
  - Enforces physical **Update-Before-Score**: `qwen3.8-max` evaluates only visible diffs and local repository test logs *prior* to any hidden formal grading (empty patches are programmatically forced to fail; unverified `high` confidence is downgraded to `medium`), distilling high-confidence contrastive or success leaves directly into the tree.

---

## Experimental Results

### Table 1: Zero-GT Online Stress Test on SWE-Chain-Evo (25 Milestones / 125 Trajectories)

Evaluated under strict Zero-GT **Update-Before-Score** (`qwen3.8-flash` solver, `qwen3.8-max` proxy judge/updater, 5 rollouts/task) on two specified SWE-Chain-Evo chains:

| Benchmark Chain | Method | Rollouts | Pass@5 | Avg@5 (`Pass@1`) | Submit@1 | Tokens |
|---|---|---:|---:|---:|---:|---:|
| **SQLFluff L10**<br>*(10 tasks, 8.9% file overlap)* | Base (Frozen) | 1 | — | 60.0% | 60.0% (6/10) | 12.8M |
| | EvoMem (Online Patch Memory) | 1 | — | 60.0% | 60.0% (6/10) | 14.7M |
| | Frozen-5 (Parallel Baseline) | 5 | 80.0% (8/10) | 70.0% (35/50) | **80.0% (8/10)** | 54.4M |
| | MaTTS (Flat Dynamic RAG) | 5 | 80.0% (8/10) | 72.0% (36/50) | 70.0% (7/10) | 48.9M |
| | **RSI-PT (Progressive Tree)** | 5 | **80.0% (8/10)** | **74.0% (37/50)** | **80.0% (8/10)** | 55.6M |
| **Click L15**\*\*<br>*(15 tasks, 38.1% file overlap)* | Frozen-5 (Parallel Baseline) | 5 | **66.7% (10/15)** | 40.0% (30/75) | 46.7% (7/15) | 109.7M |
| | MaTTS (Flat Dynamic RAG) | 5 | 60.0% (9/15) | 38.7% (29/75) | **53.3% (8/15)** | 113.9M |
| | **RSI-PT (Progressive Tree)** | 5 | **66.7% (10/15)** | **42.7% (32/75)** | 40.0% (6/15) | 115.3M |
| **Combined**<br>*(25 tasks / 125 trajectories)* | Frozen-5 (Parallel Baseline) | 5 | **72.0% (18/25)** | 52.0% (65/125) | **60.0% (15/25)** | 164.1M |
| | MaTTS (Flat Dynamic RAG) | 5 | 68.0% (17/25) | 52.0% (65/125) | **60.0% (15/25)** | 162.8M |
| | **RSI-PT (Progressive Tree)** | 5 | **72.0% (18/25)** | **55.2% (69/125)** | 56.0% (14/25) | 170.9M |

<sub>\*\* On `click-chain-15-specified`, milestone `evo-f881cb75-006` has an upstream evaluation script defect that omits its declared `FAIL_TO_PASS` tests; the effective solvable ceiling is 14/15 (`10/14 = 71.4%`).</sub>

**Key Findings:**
1. **Superior Sample Quality Across Both Regimes**: RSI-PT is the **only method outperforming both `Frozen-5` and `MaTTS` on `Avg@5` on both repositories** (`+3.2 pp` combined; `+4.0 pp` on SQLFluff; `+2.7 pp` vs. `Frozen-5` and `+4.0 pp` vs. `MaTTS` on Click) with only `+4.1%` token overhead over `Frozen-5`.
2. **Continual Late-Horizon Improvement**: Normalized against `Frozen-5`, RSI-PT climbs monotonically in the second half of each stream — reaching **92.0% `Avg@5`** on SQLFluff milestones 6–10 (`Frozen-5`: `80.0%`, `MaTTS`: `84.0%`) and **87.5% `Pass@5`** on Click's second half (`Frozen-5`: `75.0%`).
3. **Contamination Sensitivity Motivates Protocol A**: Under pure Zero-GT, flat-RAG `MaTTS` falls below `Frozen-5` on high-overlap Click (`38.7%` vs. `40.0%` `Avg@5`, `60.0%` vs. `66.7%` `Pass@5`) due to passive injection of false-positive memories — motivating **Protocol A (Binary CI Outcome Feedback + Cross-Path Diverge Verification)** to eliminate label noise while preserving self-evolution.

### Table 2: Architectural Ablation — Why v1.0 Converges to Pure 5-Way Parallel

Before freezing v1.0, we evaluated a serial `4+1` synthesizer design (`complementary_synth`, where `R4` waits for `R0..R3` and consumes a peer digest / per-route `qwen3.8-max` critique) across **3 full runs (40 tasks / 200 trajectories)**:

| Run (Serial `4+1` Synthesizer) | Peers (`R0..R3`) Avg | Serial `R4` Avg | Δ (`R4` vs. Peers) | `0/4 → R4` Rescues | Wall-Clock Time |
|---|---:|---:|---:|---:|---:|
| SQLFluff G4 (`flash-H0`) | **77.5% (31/40)** | 60.0% (6/10) | **−17.5 pp** | **0 / 10** | 5,440s *(+17.6% vs. Frozen-5)* |
| Click G4 (`flash-H0`) | 36.7% (22/60) | 40.0% (6/15) | +3.3 pp | **0 / 15** | 8,153s *(+9.4% vs. Frozen-5)* |
| Click G4 (`judge_critique`) | 41.7% (25/60) | 46.7% (7/15) | +5.0 pp | **0 / 15** | 9,407s *(+26.2% vs. Frozen-5)* |
| **Total (40 tasks / 200 routes)** | **48.8% (78/160)** | **47.5% (19/40)** | **−1.3 pp** | **0 / 40** | — |
| *Reference: Click `Frozen-5` parallel `R4`* | 36.7% (22/60) | 53.3% (8/15) | +16.7 pp | **1 / 15** | **7,452s** |

Serial `R4` achieved **zero rescues on `0/4` tasks (`0/40`)**, underperformed peers overall (`−1.3 pp`), and added up to **+26% wall-clock latency**. Canonical v1.0 therefore replaces serial `R4` with a concurrent **`open_root`** explorer (`allocation: complementary`), eliminating the serial bottleneck while adding out-of-tree anti-contamination diversity.

---

## Unified Benchmark Harness & Supported Frameworks

All frameworks share the exact same solver loop, Docker/SWE-bench evaluation backend, token accounting, and atomic per-task checkpoints:

| Framework | Knowledge Store | Supervision & Update Protocol | Reference |
|---|---|---|---|
| **RSI-PT (Progressive Tree)** | Content-addressed YAML tree (`L0/L1/L2`) with active `rsi-tree` disclosure | **Protocol A**: Binary CI feedback + `trace2skill_first` + cross-path Diverge 3-evidence gate<br>**Protocol B**: Zero-GT `Update-Before-Score` | [Design Plan](docs/progressive_tree_plan.md) · [L1 Growth](docs/progressive_tree_l1_growth.md) · [Diverge](docs/扩题算法说明.md) |
| **`matts`** | Append-only flat reasoning bank (`matts/versions/<hash>.json`), BM25 + symbol/path top-*k* injection | Zero-GT `Update-Before-Score` parallel self-contrast | [ReasoningBank / MaTTS](https://arxiv.org/abs/2509.25140) |
| **`evomem`** | Append-only 7-tuple patch memory (`evomem/versions/<hash>.json`) | Strictly unsupervised online patch summarization | [EvoArena](https://arxiv.org/abs/2606.13681) App. F.2 & G.2 |
| **`trace2skill`** | `SKILL.md` + `references/*.md` directory | Formal supervision + ReAct failure repair (`PASS` hash gate) + MAP/REDUCE/APPLY | [Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill) ([Flow](docs/trace2skill-flow.md)) |
| **`reasoningbank`** | Unified `SKILL.md` document | Formal 5-route self-contrast document rewrite with bounded repair | Parallel self-contrast skill adaptation |

---

## Installation & Environment Setup

### Prerequisites
- **Python** `>= 3.11`
- Local **Docker** daemon (required for live SWE-bench / SWE-Chain-Evo containers; not required for offline tests)
- **External dependency root (`RSI_DEPENDENCY_ROOT`)**: Points to pinned upstream solver/benchmark dependencies (`vendor/reasoning-bank` mini-SWE-agent, SWE-bench/Harbor, cached datasets; defaults to `D:/RSI`). Exact commits are locked in [upstreams.lock.json](upstreams.lock.json) and documented in [THIRD_PARTY.md](THIRD_PARTY.md).

### Setup & Verification

```bash
# 1. Install package (add ".[routing]" for pinned P2/P2.1 tokenizers)
pip install -e .

# 2. Configure API keys (gitignored; never written to logs or YAML configs)
cp .env.example .env

# 3. Validate environment, pinned upstream hashes, Docker, and credentials (0 tokens)
python -m rsi.cli doctor

# 4. Run deterministic offline regression suite (no API calls, no Docker)
python -X utf8 -m unittest discover -s tests -q
```

---

## Reproducing Experiments (v1.0 Canonical Configs)

### Protocol A: Online Test-then-Learn (Binary CI Feedback + Cross-Path Diverge, 5-Way Parallel)

```bash
python -m rsi.cli run --benchmark-config configs/benchmark/sqlfluff10-specified-pt-parallel5-ci.yaml
python -m rsi.cli run --benchmark-config configs/benchmark/click15-specified-pt-parallel5-ci.yaml
```

### Protocol B: Zero-GT Online Stress Test (`Update-Before-Score`, 5-Way Parallel)

```bash
# RSI-PT (5-way parallel complementary, no serial R4)
python -m rsi.cli run --benchmark-config configs/benchmark/sqlfluff10-specified-zero-gt-g3.yaml
python -m rsi.cli run --benchmark-config configs/benchmark/click15-specified-zero-gt-g3.yaml

# Controlled Baselines: Frozen-5, MaTTS (Flat Dynamic RAG), and EvoMem
python -m rsi.cli run --benchmark-config configs/benchmark/sqlfluff10-specified-zero-gt-frozen-parallel5.yaml
python -m rsi.cli run --benchmark-config configs/benchmark/click15-specified-zero-gt-frozen-parallel5.yaml
python -m rsi.cli matts --benchmark-config configs/benchmark/sqlfluff10-specified-zero-gt-matts.yaml
python -m rsi.cli matts --benchmark-config configs/benchmark/click15-specified-zero-gt-matts.yaml
python -m rsi.cli evomem --benchmark-config configs/benchmark/sqlfluff10-specified-evoarena-evomem.yaml
```

### Atomic Resume & Result Aggregation

```bash
# Resume cleanly from the first uncommitted task (never re-runs committed tasks)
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
│   ├── cli.py                  # Unified CLI (`run`, framework aliases, `doctor`)
│   ├── agent/                  # Parallel rollout runner, action protocol, evidence & pathology guards
│   ├── benchmarks/             # SWE-Chain-Evo, SWE-bench, and Harbor backends
│   ├── core/                   # Strict config validation, model transport, thinking-stream archival
│   ├── expansion/              # M0 induction, cross-path Diverge verification, tree learning, prediction
│   ├── experiment/             # Atomic per-task checkpoints, audit logs, metrics tracking
│   ├── frameworks/             # Pluggable baselines (`matts`, `evomem`, `trace2skill`, `reasoningbank`)
│   └── skills/                 # Progressive tree runtime (`rsi-tree`), proxy judge, P0–P4 routing
├── configs/{agent,benchmark}/  # Canonical v1.0 configs (`pt-parallel5-ci-feedback`, `zero-gt-pt-*`, baselines)
├── skills/progressive/         # Seed progressive disclosure trees (`general-python-swe.yaml`)
├── tasks/                      # Specified SWE-Chain-Evo milestone manifests (SQLFluff L10, Click L15)
├── scripts/                    # Live monitors, replay tools, and multi-run aggregators
├── docs/                       # Architecture specs, P0–P4 routing docs, and validation reports
└── tests/                      # Deterministic offline unit & integration regression suite
```

Full documentation index: [docs/README.md](docs/README.md) · [Progressive Tree Plan](docs/progressive_tree_plan.md) · [L1 Online Growth](docs/progressive_tree_l1_growth.md) · [Diverge Synthesis](docs/扩题算法说明.md) · [Formal PASS Gate](docs/failure-pass-filter.md) · [Offline Validation](docs/validation.md).

---

## Citation & Attribution

If you build upon this codebase or experimental harness, please cite this repository alongside the upstream benchmarks and baselines pinned in [THIRD_PARTY.md](THIRD_PARTY.md) and [upstreams.lock.json](upstreams.lock.json):

```bibtex
@misc{rsi_progressive_tree_2026,
  title  = {Progressive Disclosure Tree (RSI-PT): Active, Verified Continual Skill Trees for Frozen-Weight Coding Agents},
  author = {steinwey},
  year   = {2026},
  url    = {https://github.com/steinwey/rsi-progressive-tree}
}
```

This repository pins and adapts components from [Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill), [google-research/reasoning-bank](https://github.com/google-research/reasoning-bank), [Aiden0526/EvoArena](https://github.com/Aiden0526/EvoArena), [SWE-bench](https://github.com/SWE-bench/SWE-bench), [harbor-framework/harbor](https://github.com/harbor-framework/harbor), and [anthropics/skills](https://github.com/anthropics/skills). Released under the [Apache License 2.0](LICENSE).
