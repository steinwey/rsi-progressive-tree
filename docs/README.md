# Documentation Index

This directory collects the architecture designs, algorithm notes, stage specifications, and offline acceptance reports for **RSI Core (Progressive Disclosure Tree)**.

For an overview, installation instructions, and quickstart commands, see the root [README.md](../README.md) ([中文版](../README_zh.md)).

---

## 1. Progressive Disclosure Tree & Task Expansion

| Document | Topic |
|---|---|
| [progressive_tree_plan.md](progressive_tree_plan.md) | End-to-end project plan for the Progressive Disclosure Tree, three-edge semantics, three-evidence gating, complementary exploration, and predictive expansion |
| [progressive_tree_l1_growth.md](progressive_tree_l1_growth.md) | Decoupling `infra_probe` vs. `mechanism_check` vs. semantic `route` L1 nodes and deterministic online `regroup` growth |
| [扩题算法说明.md](扩题算法说明.md) | Failure-driven synthetic task expansion (M0 induction, mirrored defect variants, and verification funnel) |

## 2. Learning Frameworks & Verification Gates

| Document | Topic |
|---|---|
| [trace2skill-flow.md](trace2skill-flow.md) | Step-by-step Trace2Skill five-route training, ReAct failure diagnosis, MAP/REDUCE editing, and frozen evaluation workflow |
| [failure-pass-filter.md](failure-pass-filter.md) | Formal SWE-bench PASS identity & patch-hash gate (`PASS` / `FAIL` / `UNVERIFIED` / `ERROR`) for failure lessons |
| [validation.md](validation.md) | Offline regression test coverage and verification boundaries for the multi-framework integration |

## 3. Skill Directory, Routing & Maintenance (P0–P4)

| Document | Topic |
|---|---|
| [skill_maintenance_routing_plan.md](skill_maintenance_routing_plan.md) | Master design plan for managed skill directories, lossless migration, routing, consolidation, and access auditing |
| [skill_routing_p0.md](skill_routing_p0.md) · [Validation](skill_routing_p0_validation.md) | **P0**: Managed `routing/index.yaml`, atomic directory materialization, and Checkpoint Schema 6 |
| [skill_routing_p1.md](skill_routing_p1.md) · [P1.1](skill_routing_p1_1.md) · [Validation](skill_routing_p1_validation.md) | **P1 / P1.1**: Lossless section-level & semantic-unit skill migration from `SKILL.md` to `references/` |
| [skill_routing_p2.md](skill_routing_p2.md) · [P2.1](skill_routing_p21_tokenizer.md) · [Validation](skill_routing_p2_validation.md) | **P2 / P2.1**: BM25 initial skill routing, strict checkpoint tokenizer counting, and explicit proxy BPE estimation |
| [skill_routing_p3.md](skill_routing_p3.md) · [Validation](skill_routing_p3_validation.md) | **P3**: Bounded periodic reference consolidation and exact deduplication |
| [skill_routing_p4.md](skill_routing_p4.md) · [Validation](skill_routing_p4_validation.md) | **P4**: Read-only snapshot mounting, autonomous reference consultation guidance, and per-rollout access audit |
| [tokenizer-NOTICE.txt](tokenizer-NOTICE.txt) | Third-party tokenizer notices and vocabulary hash provenance |

## 4. Execution Stability & Pathology Control

| Document | Topic |
|---|---|
| [idle-loop-remediation.md](idle-loop-remediation.md) | Diagnosis and runtime guardrails for solver idle-loop pathologies |
| [pathology-calibration.md](pathology-calibration.md) · [JSON](pathology-calibration.json) | Empirical threshold calibration (`k1`, loop detection) across solver models |

## 5. Benchmarks & Upstream Attribution

| Document | Topic |
|---|---|
| [../tasks/CLICK-CHAIN.md](../tasks/CLICK-CHAIN.md) | Click milestone chain split and evaluation protocol |
| [../tasks/PYTHON-PILOT.md](../tasks/PYTHON-PILOT.md) | Python pilot 10-train / 10-eval split specification |
| [../THIRD_PARTY.md](../THIRD_PARTY.md) | Pinned upstream repositories, commit hashes, adaptation boundaries, and licenses |
