<div align="center">

# 双树渐进式披露技能架构（RSI-PT）

### 面向固定权重持续演进代码智能体的主动按需披露、自维护双技能树系统

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2EA44F)](LICENSE)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-SWE--Chain--Evo%20%7C%20Flask--17%20%7C%20SWE--bench-6F42C1)](#实验结果flask-17)
[![Architecture](https://img.shields.io/badge/Architecture-Dual--Tree%20Progressive%20Disclosure-D97706)](#系统架构双树渐进式披露)

[**English**](README.md) · [**简体中文**](README_zh.md) · [**文档索引**](docs/README.md) · [**上游来源与边界**](THIRD_PARTY.md) · [**开源协议**](LICENSE)

</div>

---

## 概览

部署在持续演进代码仓库中的固定权重 LLM 代码智能体，需要在不更新模型参数、也不接触人类标准补丁（Gold Patch）的前提下，跨连续里程碑 *(x<sub>t</sub>, R<sub>t</sub>)*（*t* = 1, …, *T*）持续沉淀、提炼并复用工程知识。现有在线记忆框架（如 **ReasoningBank / MaTTS**、**EvoMem**）普遍采用**被动扁平动态 RAG**：在查看代码之前就将按表面相似度检索的文本强行注入全部轨迹。即便引入单棵技能树，也仍存在**仓库具体机理与通用排错方法论混杂**、**多路并发探索缺乏题前规划**、以及**长任务流下叶节点冗余漂移**等核心问题。

**双树渐进式披露架构（RSI-PT）**围绕四项核心设计构建了一套模块化、内容寻址、可自维护的外部技能树系统：

1. **正交双技能树（`specific` + `general`）**：彻底解耦 **“查什么（What to investigate）”**（仓库级机理、符号/API 不变式、版本升级避坑）与 **“怎么查（How to investigate）”**（跨任务、仓库无关的五阶段软件工程策略：`explore`、`implement`、`verify`、`recover`、`budget`）。两棵树均采用内容寻址不可变快照，并通过宿主机拦截命令 `rsi-tree` 独立按需披露（`L0 → L1 → L2`）。
2. **题前双树规划器（`4 Planned + 1 Free`）**：在并发容器启动前，规划器（`qwen3.8-max`）读取两棵题前技能树快照，为前 4 路（`R0..R3`）分配互补的探索方向——每路绑定独立假设、调查方法、首个只读检查、证伪换向条件以及预加载的 `L1` 入口分支——同时保留第 5 路 **`R4` 完全自由无规划（`free`）**，作为防止历史先验污染的内生安全阀。
3. **闭环 Self-Refine 与双层树自维护**：
   - **基于实证的 Self-Refine**：对照当前题已验证补丁与相关历史叶节点审查候选经验（具体树输出 `keep / revise / duplicate → merge / defer`；通用树输出 `keep / generalize / merge_pending / drop`）。
   - **L2 语义维护（Semantic Maintenance）**：跨不可变快照对已学习 `L2` 叶子进行混合机理拆分（Mixed）、冗余合并与标题消歧（Redundant）、以及有证据支持的陈旧更新（Stale）。
   - **L1 路由维护（Route Maintenance）**：为具体树增量挂载新/改写叶子、按需新建 `l1-topic-<slug>` 主题并治理 `MIXED / CONFUSABLE / REDUNDANT` 语义边界及 `@see` 跨主题链接；为通用树在保持五阶段成员不变的前提下刷新各阶段导航摘要。
4. **求解器运行时加固与公共 CI 护栏**：集成逐轮**实时步数/时间预算提醒**、确定性 bash/XML **动作协议清洗与有界修复**、空转死循环**病理防护**、**有界 Best-of-5 代理选路**，以及面向版本升级公共 CI 的失效保守型**规格驱动旧测淘汰分诊（Spec-Driven Obsolescence Triage）**。

---

## 问题定义与设计原则

给定按时间顺序演进的仓库里程碑流 *{(x<sub>t</sub>, R<sub>t</sub>)}*（*t* = 1, …, *T*），固定权重策略 *π<sub>θ</sub>* 仅利用第 *t − 1* 题之后原子提交的双树快照 *(T<sup>spec</sup><sub>t−1</sub>, T<sup>gen</sup><sub>t−1</sub>)*，在隔离容器快照 *R<sub>t</sub>* 中求解任务 *x<sub>t</sub>*。全流程严格满足**时间因果性**：任何未来里程碑（> *t*）与人类标准修复补丁（Gold Patch）均对规划器、求解器与更新器严格不可见。

| 持续 SWE 演进中的核心挑战 | 扁平 RAG / 单树存储的局限 | RSI-PT 双树架构设计 |
|---|---|---|
| **题前被动强注入污染** | 未看代码前强行拼接 top-*k* 文本，将过期或不匹配先验广播给所有 rollout。 | **主动按需披露（`L0 → L1 → L2`）**：`L2` 叶正文绝不预加载；求解器仅在确认代码证据后通过 `rsi-tree specific/general expand <id>` 显式展开。 |
| **具体机理与通用方法耦合** | 将特定仓库 API 细节与通用排错策略混写在同一容器内，稀释检索精度与跨任务迁移能力。 | **正交 `specific` 与 `general` 双树**：独立版本存储、独立导航栈、独立学习管线（具体树走 `trace2skill_pass`；通用树走跨路对比归纳与 `>= 2` 题跨任务印证晋升）。 |
| **并发探索重复与无序** | 单纯温度采样易重复同类失误；串行综合路引入显著墙钟等待瓶颈。 | **题前双树规划器（`4 Planned + 1 Free`）**：并发启动 4 条互补规划路（预加载 `L1` 分支）+ 1 条完全无约束的自由探索路（`R4`）。 |
| **长链路叶节点膨胀与漂移** | 只追加记忆会不断堆积重复条目、混杂多缺陷记录与过时路由描述。 | **三阶段自维护管线**：候选 **Self-Refine**（含基于验证补丁的重复合并）→ **L2 语义维护**（拆/合/改）→ **L1 路由维护**（增量挂载与边界整理）。 |

---

## 系统架构：双树渐进式披露

```mermaid
flowchart TD
    IN["里程碑任务 x_t + 题前双树快照 T_spec(t-1) 与 T_gen(t-1)"] --> PL["题前双树规划器 (tree_planner.py)"]
    PL -->|"4 条互补规划方向（预加载 L1）"| R03["R0..R3 规划探索路（specific_path + general_path + 假设 + 首个只读检查 + 换向条件）"]
    PL -->|"无规划约束（抗污染安全阀）"| R4["R4 自由探索路（完整访问双树）"]

    R03 & R4 -->|"5 路并行隔离容器 · rsi-tree specific/general · 实时预算提醒 · 动作协议护栏"| SOL["5 路候选补丁与执行轨迹"]
    SOL --> SEL["有界代理 Best-of-5 选路 与 公共 CI / 正式评分"]

    SEL --> TRK_S["轨道 A：具体树学习（What to Investigate）"]
    SEL --> TRK_G["轨道 B：通用树学习（How to Investigate）"]

    TRK_S --> S1["失败诊断 (trace2skill_pass / trace2skill_first) + 成功提炼 (success_to_tree)"]
    S1 --> S2["实证 Self-Refine（keep / revise / 验证补丁合并 merge / defer）"]
    S2 --> S3["L2 语义维护（拆分混合 · 合并冗余 · 修正陈旧）"]
    S3 --> S4["L1 路由维护（增量主题挂载 · 边界重组 · @see 跨链）"]

    TRK_G --> G1["自适应转折点步采样器（每路 <= 40 关键步）"]
    G1 --> G2["跨路成败对比归纳（印证待定候选 + 最多 2 条新策略）"]
    G2 --> G3["通用策略 Self-Refine（keep / generalize / merge_pending / drop）"]
    G3 --> G4["跨任务印证晋升（>= 2 个不同任务）+ L2 语义与 L1 阶段摘要刷新"]

    S4 & G4 --> CMT["单点原子 Checkpoint 提交（checkpoint.json -> T_spec(t) 与 T_gen(t)）"]
    CMT -->|"进入下一里程碑 t+1"| IN
```

### 1. 正交双技能树（`L0 → L1 → L2`）

两棵树均遵循严格 Schema 校验、内容寻址不可变快照存储与宿主机拦截主动披露（[dual_tree.py](rsi/skills/dual_tree.py)、[progressive_tree.py](rsi/skills/progressive_tree.py)）：

- **具体树（`specific`，*What to investigate*）**：
  - 从通用种子树 [general-python-swe.yaml](skills/progressive/general-python-swe.yaml) 起步，每次演化落盘为不可变 YAML 快照（`trees/versions/<sha256>.yaml`）。
  - **L0（`contract`）**：极简仓库契约与顶层目录，绝不提前泄露 `L2` 正文。
  - **L1（`infra_probe` 与动态 `route`）**：包含只读环境探针（`src/` 布局与测试配置入口）以及语义维护生成的 `l1-topic-<slug>` 问题域路由，支持跨主题 `see_also` 软链接。
  - **L2（`skill` 叶节点）**：高密度仓库机理条目（`premise`、`operation`、`verification`、`exclusions`、`provenance`、`calibration`），保留确切源码符号、触发症状、修复动作与聚焦检查。
- **通用树（`general`，*How to investigate*）**：
  - 从五阶段策略种子树 [general-strategies.yaml](skills/progressive/general-strategies.yaml) 起步，连同私有 `pending` 待定池落盘为内容寻址 JSON 快照（`general-trees/versions/<sha256>.json`）。
  - 顶层 `L1` 固定划分为**五个求解阶段**：`g1-explore`（探索与定位）、`g1-implement`（实现与兼容）、`g1-verify`（验证与回归）、`g1-recover`（失败恢复）与 `g1-budget`（预算与收敛）。
  - 已晋升的 `g2-learned-<slug>` 叶子严格限制为仓库无关的可迁移工程方法论（不包含仓库名、代码片段或具体 shell 命令）。

**双树主动导航协议**（宿主机直接拦截，不在容器 shell 内执行）：
- 每路 rollout 为 `specific` 与 `general` 维护**彼此独立的导航栈**。
- 求解器使用独立 bash 块执行纯导航命令（支持用 `&&` 串联最多 3 条纯导航命令）：
  - `rsi-tree specific show` / `rsi-tree specific expand <id>` / `rsi-tree specific back`
  - `rsi-tree general show` / `rsi-tree general expand <id>` / `rsi-tree general back`
- `expand` 只能打开当前节点列出的 `children` 或 `see_also`；`L2` 正文仅在显式展开后可见。

### 2. 题前双树规划器（`4 Planned + 1 Free`）

在 5 个隔离容器启动前，[tree_planner.py](rsi/skills/tree_planner.py) 将题目描述与两棵题前树的紧凑索引送入 `qwen3.8-max`：
- 生成 **4 条经校验去重的互补探索方向**（`R0..R3`），每条包含 `specific_path`、`general_path`、`hypothesis`（待验证假设）、`strategy`（调查方法）、只读 `first_check`（首个检查）与 `switch_if`（证伪换向条件）。
- 自动将规划命中的 `L1` 入口分支（`specific` 与/或 `general`）预加载到对应路的初始引导中，同时保持所有 `L2` 叶子严格按需展开。
- 第 5 路 **`R4` 保持完全无规划（`free`）**，仍可自由浏览双树，确保即使规划或历史树出现偏差也保有无偏探索通道。
- 当规划调用异常或输出不合规时自动降级为正交兜底启发式方向。

### 3. 轨道 A：具体树学习与三阶段自维护

由 [tree_learning.py](rsi/expansion/tree_learning.py)、[skill_refinement.py](rsi/expansion/skill_refinement.py)、[semantic_maintenance.py](rsi/skills/semantic_maintenance.py) 与 [route_maintenance.py](rsi/skills/route_maintenance.py) 协同驱动：

1. **多模式经验抽取（全程零 Gold Patch）**：
   - **`trace2skill_pass`（`pt-dual-tree.yaml` 标准模式）**：对最多 `max_failure_rollouts` 条失败轨迹执行带正式 `PASS` + 补丁哈希门控的 Trace2Skill ReAct 诊断（产出 `diagnostic-final.patch`），并与通过轨迹的 `success_to_tree` 并行提炼；采用面向仓库级具体经验的专用抽取提示词（[prompts.py](rsi/skills/trace2skill/prompts.py)），保留精确符号、触发边界与聚焦验证，避免额外的合成扩题开销。
   - **`trace2skill_first`（`pt-planned4-free1.yaml` / `pt-parallel5-ci-feedback.yaml`）**：在 Trace2Skill 诊断与机理 `M0` 归纳之后，可选接入仓库内跨路径 `Diverge` 合成变体验证（三证据门控：主动展开 + 动作采纳 + 原生行为测试通过）。
   - **Zero-GT（`Update-Before-Score`）**：通过代理评审置信度护栏执行物理级先更新后评分（`online_zero_gt`）。
2. **实证驱动 Self-Refine（`skill_refinement.py`）**：
   - 检索词元重叠度最高的 top-3 既有树叶作为上下文，对照当前题已验证补丁审核候选经验。
   - 给出 `keep`、`revise`（字段受限改写 `trigger_conditions`、`applicability_boundary`、`invariant_behavior` 或 `check`）、`defer` 或 `duplicate` 判定。
   - 若判为 `duplicate`，进一步触发 `MERGE_PROMPT` 独立比对 `trigger / operation / check` 的覆盖情况（`covered / new / conflict`，必须引用已验证补丁），决定保留旧叶（`keep_existing`）、判为不同机理（`distinct`），或对暂定叶执行版本化原地合并（`LeafMerge`）。
3. **L2 语义维护（`semantic_maintenance.py`）**：
   - 统一审视所有可编辑的已学习 `L2` 叶子，对混杂多机理的叶子做**拆分（Mixed）**、对等价触发/动作做**合并与标题消歧（Redundant）**、对被新证据推翻的过时指令做**更新（Stale）**，生成新不可变版本并保留谱系（`derived_from`、`source_tasks`）。
4. **L1 路由维护（`route_maintenance.py`）**：
   - 对新增、改写或未挂载的 `L2` 叶子逐片评估与既有 `L1` 主题的语义匹配度，优先复用已有主题并适度拓宽描述，找不到合适主题时自动新建 `l1-topic-<slug>` 分支。
   - 同步巡检旧有 `L1` 主题的 `MIXED / CONFUSABLE / REDUNDANT` 边界，自动清理空分支、维护跨主题 `see_also` 链接，且绝不改写 `L2` 正文。

### 4. 轨道 B：通用树持续学习

由 [general_learning.py](rsi/skills/general_learning.py) 独立于具体树演化执行：

1. **自适应转折点步采样器**：统计每路执行遥测（非零退出步数、最长连续失败段、失败到恢复次数、验证运行次数、树导航次数）。当长轨迹超过 20 步时，由 `qwen3.8-max` 基于全量紧凑步索引为每路挑选最多 40 个关键转折步（异常时自动退回确定性显著步采样器）。
2. **跨路对比策略归纳**：对照全部 5 路行为（将失败轨迹作为反例），优先对 `pending_candidates` 进行**跨任务印证（corroboration，不占用新策略名额）**，再提炼至多 **2 条新可迁移策略**；每条印证与新策略都必须绑定成功轨迹中真实存在的 `(rollout, sequence)` 步骤。
3. **通用策略 Self-Refine 门控**：逐条审核候选策略（`keep`、`generalize`、`merge_pending`、`drop`），剥离仓库/框架专有名词，并将语义等价但命名不同的候选归并至既有待定项。
4. **跨任务印证晋升机制**：新策略先暂存于求解器不可见的私有 `pending` 池，仅当在 **`>= 2` 个不同任务**上均获得成功步骤印证（每个任务至多一票）后，才正式晋升为公开叶节点 `g2-learned-<slug>`。
5. **通用树 L2 语义与 L1 阶段摘要刷新**：对已晋升通用叶子执行语义维护，并在严格保持五阶段 ID 与成员不变的前提下更新 `g1-explore` … `g1-budget` 的阶段导航描述（若 L1 编辑未通过校验则安全回退仅保存 L2）。

### 5. 运行时加固、预算控制与公共 CI 护栏

- **逐轮实时预算提醒（[live_budget.py](rsi/agent/live_budget.py)）**：每次求解器调用前注入剩余步数、求解/格式修复调用拆分及剩余墙钟时间，并在剩余 `<= 50 / 30 / 15 / 5` 次调用时分层触发收敛提醒。
- **确定性动作协议与修复（[action_protocol.py](rsi/agent/action_protocol.py)）**：兼容提取围栏 bash 代码块与泄露的 Qwen/Anthropic XML 工具包裹标签（`<tool_call><function=bash>...`），在校验 heredoc 闭合的前提下安全剥离尾部闭合 XML 标签，并对异常格式触发有界 LLM 修复。
- **有界 Best-of-5 代理选路（[runner.py](rsi/agent/runner.py)）**：在 5 路双树运行中使用有界 Proxy Judge 仅依据可见补丁与本地测试选出最佳候选（训练阶段记作诊断指标、评测阶段用于提交选路），同时保持全路 CI 监督相互独立。
- **规格驱动旧测淘汰分诊（[spec_obsolescence.py](rsi/benchmarks/spec_obsolescence.py)）**：面向版本升级公共 CI（仅有旧版本测试集、不可见目标版本隐藏测试）的失效保守型只读分诊门控。绝不修改 `tests/`；旧测全过、发生收集/导入/语法致命崩溃或失败数超过 `max_candidates` 时零 LLM 调用；仅当公开升级规格书中存在逐字/高匹配原文引证（`>= 15` 字符）直接证明旧断言与新规格冲突时，才可判定 `obsolete_by_spec`，其余一切歧义或异常均保守判定 `true_regression`；结果按 `(task_id, nodeid)` 磁盘缓存供并行路共享。
- **单点原子 Checkpoint 提交（[checkpoints.py](rsi/experiment/checkpoints.py)）**：通过单一 `checkpoint.json` 原子推进具体树版本（`current_tree_version`）、通用树版本（`current_general_version`）与任务报告，在 `--resume` 恢复时校验完整加密哈希链。

---

## 实验结果（Flask-17）

我们在 **Flask-17**（`pallets/flask` 连续 17 个版本升级 `2.0.1` → `2.3.3`，共 152 条目标断言）上完成了对齐评测：所有方法共享 `qwen3.8-flash` 求解器 + `qwen3.8-max` 规划/评审/更新器、`step_limit = 150`、逐轮 `[Live budget]` 预算提醒与 v2 确定性 bash/XML 动作协议清洗。

- **Chain（Micro）F1**：跨全部 17 个连续版本汇总 TP / FP / FN 计算的链级 F1；
- **Macro F1**：17 个里程碑单题 F1 的等权均值；
- 对于 5 路并行方法，同时报告 **Mean@5**（5 路平均质量）、**Best-of-5**（代理评审选路结果）与 **Oracle@5**（每题最优路探索上界）。

| 方法 | 路数 / 温度 | Mean@5 Chain F1 | Mean@5 Macro F1 | Best-of-5 Chain F1 *(P / R)* | Best-of-5 Macro F1 | Oracle@5 Chain F1 | Oracle@5 Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **EvoMem v2**（`aligned-evomem-v2`） | 1 / `T = 0.0` | — | — | **44.55%** *(90.0% / 29.6%)* | **27.18%** | — | — |
| **MaTTS v2**（`04-matts-v2`，扁平 RAG） | 5 / `T = 0.7` | 31.90% | 22.18% | 39.79%\* *(97.4% / 25.0%)* | 24.86%\* | 44.67% | 29.92% |
| **RSI-PT 双树**（`03-dual`） | 5 / `T = 0.7` | 35.42% | 23.42% | 37.62%\* *(76.0% / 25.0%)* | 24.34%\* | 45.77% | 30.99% |
| **RSI-PT 双树 + L1 预加载**（`03-dual-l1-t02-no-wall`） | 5 / `T = 0.2` | 34.35% *(35.49%†)* | 24.25% *(24.38%†)* | 38.74% *(94.9% / 24.3%)* | 25.31% | **49.76%** *(43.65%†)* | **32.99%** *(30.84%†)* |

<sub>\* 相同 5 路候选池下的选路器对照：`04-matts-v2` 在线代理选路为 `39.79%` Chain F1 / `24.86%` Macro F1（新版选路器为 `38.09%` / `24.08%`）；`03-dual`（`T = 0.7`）在线代理选路为 `37.18%` / `24.15%`（新版选路器为 `37.62%` / `24.34%`）。<br>† 将 6 条受墙钟截断的轨迹（`flask-04-2.1.0` r0/r2/r3/r4、`flask-08-2.2.0` r3/r4）解除墙钟重跑（`-filled`）后，Mean@5 提升至 `35.49%` Chain F1（精确率 `73.4%`）/ `24.38%` Macro F1，Best-of-5 保持 `38.74%` / `25.31%`。<br>‡ 单路确定性双树（`03-dual-l1-single-t00`，1 路，`T = 0.0`）目前正在运行中（已完成前 `3/17` 题：Chain F1 `66.67%`，精确率 `100.0%`，召回率 `50.0%`）。</sub>

**核心观察：**
1. **5 路并行下更高的单路均值与探索上界**：在 5 路并行方法中，双树架构在 Mean@5 Chain F1 上持续领先扁平 RAG `MaTTS v2` **+3.52 pp**（`T = 0.7`）至 **+3.59 pp**（`T = 0.2` filled，`35.42%` / `35.49%` vs. `31.90%`），Mean@5 Macro F1 领先 **+2.20 pp**（`24.38%` vs. `22.18%`）；在 Oracle@5 上界上，双树 + L1 预加载达到 **`49.76%` Chain F1 / `32.99%` Macro F1**（较 `MaTTS v2` 分别高出 `+5.09 pp` 与 `+3.07 pp`）。
2. **L1 预加载 + 低温显著提升精确率与选路表现**：将双树求解温度从 `0.7` 降至 `0.2` 并启用 `L1` 分支预加载后，Best-of-5 精确率由 `76.0%` 跃升至 **`94.9%`**，Best-of-5 Macro F1 升至 **`25.31%`**（同时超过 `03-dual T = 0.7` 与 `MaTTS v2`）。
3. **代理选路落差与单路确定性对照（`EvoMem v2`）**：单路低温 `T = 0.0` 的 `EvoMem v2` 取得 `44.55%` Chain F1 / `27.18%` Macro F1，清晰指向两个核心优化方向：（a）缩小 Best-of-5（`38.74%`）与 Oracle@5（`49.76%`）之间约 **11 pp** 的代理选路落差；（b）完成 `T = 0.0` 单路双树（`03-dual-l1-single-t00`）全链对照。

<details>
<summary><b>Flask-17 逐版本明细（17 个里程碑：<code>2.0.1</code> → <code>2.3.3</code>）</b></summary>

| 序号 | 目标版本 | EvoMem v2 (`1 / T=0.0`) | MaTTS v2 (`sel / mean / best`) | 双树 `T=0.7` (`sel / mean / best`) | 双树 + L1 `T=0.2` (`sel / mean / best`) |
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

## 配置预设与统一对比底座

### 渐进式技能树配置矩阵

| Agent 配置文件 | 探索分配策略 | 技能树组成 | 失败学习管线 | 精炼与自维护 |
|---|---|---|---|---|
| **[pt-dual-tree.yaml](configs/agent/pt-dual-tree.yaml)** *(v2.0 标准配置)* | `dual_tree`（`4 planned + 1 free`） | `specific` + `general` 双树 | `trace2skill_pass`（`max_failure_rollouts: 2`，无扩题） | `self_refine` + `semantic_maintenance` + `route_maintenance` |
| [pt-planned4-free1.yaml](configs/agent/pt-planned4-free1.yaml) | `tree_planned`（`4 planned + 1 free`） | 仅 `specific` 树 | `trace2skill_first` + `open_root_expansion` | `self_refine` + 确定性 L1 `routes` 压缩 |
| [pt-parallel5-ci-feedback.yaml](configs/agent/pt-parallel5-ci-feedback.yaml) | `complementary`（5 路固定互补角色） | 仅 `specific` 树 | `trace2skill_first` + `open_root_expansion` | `self_refine` + 确定性 L1 `routes` 压缩 |
| [zero-gt-pt-online-noh0.yaml](configs/agent/zero-gt-pt-online-noh0.yaml) | `complementary`（Zero-GT 模式） | 仅 `specific` 树 | `Update-Before-Score` 代理成败对比 | 代理置信度护栏 + `regroup` |

### 统一对比框架与评测底座

所有框架共享完全一致的求解循环、`step_limit` 与实时预算提醒、v2 动作协议清洗器、Docker 评测后端、Token 记账与题级原子 Checkpoint：

| 框架 | 标准配置 | 知识载体 | 反馈与更新协议 |
|---|---|---|---|
| **RSI-PT（双树渐进式披露）** | [pt-dual-tree.yaml](configs/agent/pt-dual-tree.yaml) | 内容寻址双树（`specific` YAML + `general` JSON），主动 `rsi-tree` 披露 | 公共 CI / 正式 PASS 门控 `trace2skill_pass` + `success_to_tree` + Self-Refine + L2/L1 自维护 + `>= 2` 题通用策略晋升 |
| **`matts`** | [aligned-matts-qwen38-flash.yaml](configs/agent/aligned-matts-qwen38-flash.yaml) · [aligned-matts-deepseek-v41-flash-1017.yaml](configs/agent/aligned-matts-deepseek-v41-flash-1017.yaml) | 只追加扁平推理记忆（`matts/versions/<hash>.json`），BM25 + 符号/路径 top-*k* 注入 | Zero-GT `Update-Before-Score` 并行自对比（[ReasoningBank / MaTTS](https://arxiv.org/abs/2509.25140)） |
| **`evomem`** | [aligned-evomem-v2.yaml](configs/agent/aligned-evomem-v2.yaml) | 只追加 7 元组补丁记忆（`evomem/versions/<hash>.json`） | 严格无监督在线补丁摘要（[EvoArena](https://arxiv.org/abs/2606.13681) 附录 F.2 与 G.2） |
| **`trace2skill`** | `skill_update_method: trace2skill` | `SKILL.md` + `references/*.md` 目录 | 正式监督 + ReAct 失败修复（`PASS` 哈希门控）+ MAP/REDUCE/APPLY（[Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)） |
| **`reasoningbank`** | `skill_update_method: reasoningbank` | 统一 `SKILL.md` 文档 | 正式 5 路并行自对比重写，带有限轮次文档修复 |

支持的求解模型（[rsi/core/config.py](rsi/core/config.py)）：`qwen3.8-flash`、`qwen3.8-max`、`deepseek-v4.1-flash`、`deepseek-v4.1-flash-1017` 与 `gpt-6-luna`。

---

## 安装与环境准备

### 前置依赖
- **Python** `>= 3.11`
- 本地已启动 **Docker** 守护进程（仅真实容器求解/评测需要；离线单元测试不依赖 Docker）
- **外部依赖根目录（`RSI_DEPENDENCY_ROOT`）**：指向固定版本的上游依赖（`vendor/reasoning-bank` mini-SWE-agent、SWE-bench/Harbor 与缓存数据集，默认 `D:/RSI`），锁定提交哈希见 [upstreams.lock.json](upstreams.lock.json) 与 [THIRD_PARTY.md](THIRD_PARTY.md)。

### 安装与自检

```bash
# 1. 安装核心包（如需 P2/P2.1 精确词表路由可安装 ".[routing]"）
pip install -e .

# 2. 配置 API 密钥（已 gitignore，绝不写入日志或 YAML）
cp .env.example .env

# 3. 环境、上游哈希、Docker 与凭据自检（0 Token）
python -m rsi.cli doctor

# 4. 运行双树与自维护核心离线单元测试（不调用 API、不启动容器）
PYTHONPATH=tests python -X utf8 -m unittest \
  test_dual_tree test_tree_planner test_l2_semantics \
  test_route_maintenance test_skill_self_refine test_spec_obsolescence -q

# 5. 运行全量离线确定性回归测试
python -X utf8 -m unittest discover -s tests -q
```

---

## 实验运行命令

### 双树渐进式披露（v2.0 标准架构）

```bash
# 启动双树架构（具体树 + 通用树，4 规划 + 1 自由，Self-Refine + L2/L1 自维护）
python -m rsi.cli run \
  --config configs/agent/pt-dual-tree.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-dual-tree

python -m rsi.cli run \
  --config configs/agent/pt-dual-tree.yaml \
  --tasks tasks/click-chain-15-specified.json \
  --label click15-dual-tree
```

### 单树规划 `4+1` 与对齐基线

```bash
# 单树规划 4+1（trace2skill_first + Diverge 扩题）
python -m rsi.cli run \
  --config configs/agent/pt-planned4-free1.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-planned4-free1

# 对齐基线 MaTTS（5 路并行扁平 RAG，支持 Qwen3.8-Flash / DeepSeek-V4.1-Flash-1017）
python -m rsi.cli matts \
  --config configs/agent/aligned-matts-qwen38-flash.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-aligned-matts

# 对齐基线 EvoMem v2（单路无监督补丁记忆）
python -m rsi.cli evomem \
  --config configs/agent/aligned-evomem-v2.yaml \
  --tasks tasks/sqlfluff-chain-10-specified.json \
  --label sqlfluff10-aligned-evomem-v2
```

### 断点无损恢复与跨运行汇总

```bash
# 从首道未提交题目无损恢复（同时校验具体树与通用树双哈希链）
python -m rsi.cli run --resume <中断的运行目录>
python -u -X utf8 scripts/monitor_experiment.py --resume <中断的运行目录>

# 跨运行汇总脚本
python scripts/summarize_progressive_runs.py --help
python scripts/summarize_evoarena_baselines.py --help
```

---

## 仓库结构与文档索引

```text
.
├── rsi/
│   ├── cli.py                          # 统一命令行入口（run、框架别名、doctor）
│   ├── agent/
│   │   ├── runner.py                   # 双树规划接入、5 路并发编排、双树原子提交循环
│   │   ├── execution.py                # 隔离容器执行器、双树会话绑定、逐轮实时预算注入
│   │   ├── live_budget.py              # 逐轮步数与墙钟预算提醒及分段收敛提示
│   │   └── action_protocol.py          # 确定性 bash/XML 动作提取、尾部标签清洗与格式修复
│   ├── benchmarks/
│   │   ├── spec_obsolescence.py        # 公共 CI 规格驱动旧测淘汰分诊（失效保守、原文引证校验）
│   │   └── ...                         # SWE-Chain-Evo、SWE-bench 与 Harbor 后端
│   ├── core/                           # 严格配置校验、模型传输、思考流实时归档
│   ├── expansion/
│   │   ├── tree_learning.py            # trace2skill_pass、trace2skill_first、success_to_tree 与 Zero-GT 学习
│   │   ├── skill_refinement.py         # 实证驱动 Self-Refine 与基于验证补丁的重复叶合并（LeafMerge）
│   │   └── ...                         # 机理归纳 M0、跨路径 Diverge 验证与前瞻预测
│   ├── experiment/                     # 题级原子 Checkpoint（具体树 + 通用树双哈希链）、指标统计
│   ├── frameworks/                     # 可插拔对比基线（matts、evomem、trace2skill、reasoningbank）
│   └── skills/
│       ├── dual_tree.py                # 双树视图、作用域导航指引与 L1 分支预加载
│       ├── tree_planner.py             # 题前 4 规划 + 1 自由方向规划器与路径校验
│       ├── general_learning.py         # 自适应转折步采样、跨路对比归纳与 >=2 题跨任务晋升
│       ├── semantic_maintenance.py     # L2 语义维护（混合拆分、冗余合并、陈旧修正）
│       ├── route_maintenance.py        # L1 主题动态挂载、边界整理与通用五阶段摘要刷新
│       ├── progressive_tree.py         # 核心 rsi-tree 运行时、Schema 校验与不可变 YAML 提交
│       └── ...                         # 代理评审、Trace2Skill 集成与 P0–P4 目录路由
├── configs/{agent,benchmark}/          # 双树配置（pt-dual-tree）、pt-planned4-free1 与对齐基线
├── skills/progressive/                 # 双种子树：general-python-swe.yaml（具体树）与 general-strategies.yaml（通用树）
├── tasks/                              # 规范化 SWE-Chain-Evo 任务链清单
├── scripts/                            # 实验监控、历史回放与跨运行汇总工具
├── docs/                               # 技术设计文档、P0–P4 阶段规范与离线验收报告
└── tests/                              # 离线确定性单元与集成回归测试集
```

完整文档导航：[docs/README.md](docs/README.md) · [渐进式技能树计划书](docs/progressive_tree_plan.md) · [L1 在线生长设计](docs/progressive_tree_l1_growth.md) · [跨路径扩题算法](docs/扩题算法说明.md) · [正式 PASS 门控](docs/failure-pass-filter.md) · [离线验证说明](docs/validation.md)。

---

## 引用与开源协议

若本研究代码或实验底座对你的工作有帮助，请引用本仓库并同时致谢 [THIRD_PARTY.md](THIRD_PARTY.md) 与 [upstreams.lock.json](upstreams.lock.json) 中锁定的上游工作：

```bibtex
@misc{rsi_progressive_tree_2026,
  title  = {Dual-Tree Progressive Disclosure (RSI-PT): Active, Self-Maintaining Dual Skill Trees for Frozen-Weight Continual Coding Agents},
  author = {steinwey},
  year   = {2026},
  url    = {https://github.com/steinwey/rsi-progressive-tree}
}
```

本项目固定版本复用了 [Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)、[google-research/reasoning-bank](https://github.com/google-research/reasoning-bank)、[Aiden0526/EvoArena](https://github.com/Aiden0526/EvoArena)、[SWE-bench](https://github.com/SWE-bench/SWE-bench)、[harbor-framework/harbor](https://github.com/harbor-framework/harbor) 与 [anthropics/skills](https://github.com/anthropics/skills) 的相关组件，遵循 [Apache License 2.0](LICENSE) 开源协议。
