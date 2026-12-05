<div align="center">

# 渐进式披露技能树（RSI-PT）

### 面向固定权重代码智能体的主动按需披露、可验证持续技能树

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2EA44F)](LICENSE)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-SWE--Chain--Evo%20%7C%20SWE--bench%20%7C%20Harbor-6F42C1)](#实验结果)
[![Protocol](https://img.shields.io/badge/Setting-Frozen--Weight%20Online%20Evolution-D97706)](#方法概述progressive-disclosure-tree-v10)

[**English**](README.md) · [**简体中文**](README_zh.md) · [**文档索引**](docs/README.md) · [**上游来源与边界**](THIRD_PARTY.md) · [**开源协议**](LICENSE)

</div>

---

## 摘要 / TL;DR

部署在持续演化代码仓库中的固定权重 LLM 智能体，需要在不更新模型参数、也不接触标准答案（Gold Patch）的前提下，跨连续里程碑 *(x<sub>t</sub>, R<sub>t</sub>)*（*t* = 1, …, *T*）持续沉淀、验证与复用工程经验。现有在线记忆框架（如 **MemPrompt**、**ReasoningBank / MaTTS**、**EvoMem**）普遍采用**被动扁平动态 RAG**：在求解器查看代码之前，按表面文本相似度将 top-*k* 经验强行拼接到所有轨迹的 Prompt 中。在真实多里程碑软件工程场景下，这一范式暴露出三类耦合失效模式：**（1）被动注入污染**（将不匹配或假阳性先验广播给全部 rollout）、**（2）粒度—膨胀死矛盾**（高密度代码不变式撑爆扁平上下文，而泛化口号缺乏排错价值），以及**（3）标签噪声与泛化噪声叠加**。

本文提出 **Progressive Disclosure Tree（RSI-PT）**——一套版本化、内容寻址的外部三层渐进式技能树（`L0 → L1 → L2`），结合**纯 5 路并行互补探索**与**仓库内跨路径扩题验证**：
- 求解器起步仅接收极简 `L0` 根契约，在真实查看仓库代码后通过宿主机拦截命令（`rsi-tree show / expand / back / other`）**主动按需展开** `L1` 探针/路由与 `L2` 仓库级深度叶节点；
- 在最严苛的 Zero-GT（`Update-Before-Score`）压力测试下（**SWE-Chain-Evo 两条演化链，25 题 / 125 条轨迹**），**RSI-PT 是唯一在两条链上 `Avg@5` 均同时超越纯 5 路基线（`Frozen-5`）与扁平 RAG（`MaTTS`）的方法**（`55.2%` vs. `52.0%` / `52.0%`），总 Token 仅增加 `+4.1%`；而扁平 `MaTTS` 在高重叠度仓库上反跌至 `Frozen-5` 之下（`38.7%` vs. `40.0%`）；
- 在提交后二值 CI 反馈主线协议（**Online Test-then-Learn**，严格不看 Gold Patch）下，失败经验进一步通过**仓库内跨路径合成变体验证**（`Diverge → Solve → 三证据门控`）后方可正式入树。

---

## 问题定义与研究动机

给定按时间顺序演进的仓库里程碑流 *{(x<sub>t</sub>, R<sub>t</sub>)}*（*t* = 1, …, *T*），固定权重策略 *π<sub>θ</sub>* 仅利用第 *t − 1* 题之后原子提交的外部知识树 *T<sub>t−1</sub>*，在隔离容器快照 *R<sub>t</sub>* 中求解任务 *x<sub>t</sub>*。全流程严格满足**时间因果性**：任何未来里程碑（> *t*）与人类标准修复代码（Gold Patch）均对策略与更新器严格不可见。

| 被动扁平动态 RAG 的失效模式 | 真实演化 SWE 仓库中的后果 | RSI-PT 的针对性机制 |
|---|---|---|
| **题前被动强注入** | 查看源码前将 top-*k* 文本强灌给所有 rollout，假阳性经验直接污染无关子模块（如 Click `000 → 008` 实测负迁移）。 | **主动按需披露（`L0 → L1 → L2`）**：初始上下文零叶子正文，仅在定位到匹配代码后显式执行 `rsi-tree expand <id>` 读取。 |
| **粒度—膨胀矛盾** | 精准文件路径、哨兵契约、反模式与 `pytest` 命令会撑爆扁平 Prompt；写成泛化口号则难以指导修复。 | **分层索引 + 高密度 L2 叶节点**：`L0/L1` 负责极简路由，通过确定性零 LLM 的 `regroup` 自动分桶，隔离承载高密度 `L2` 叶节点。 |
| **标签噪声 + 泛化噪声** | Zero-GT 代理评审易引入假阳性；即便有二值 CI 反馈，单题总结仍易过拟合局部调用点。 | **两级去噪**：（A）提交后二值 CI 反馈 + **仓库内跨路径扩题三证据门控**；（B）并行 `open_root` 树外探索安全阀。 |

---

## 方法概述：Progressive Disclosure Tree (v1.0)

定版 **v1.0** 架构收束为简洁、确定性的**纯 5 路并行**设计（`allocation: complementary`，彻底消除串行等待瓶颈），在统一求解与原子 Checkpoint 底座上支持两套在线学习协议：

```mermaid
flowchart TD
    T["里程碑任务 x_t + 已提交技能树 T_(t-1)（仅 L0 根契约）"] --> P["纯 5 路并行互补探索（5 个隔离容器同时启动）"]
    P --> R0["R0: primary_input"]
    P --> R1["R1: primary_output"]
    P --> R2["R2: competing_sibling"]
    P --> R3["R3: adjacent_entry"]
    P --> R4["R4: open_root（树外抗污染安全阀）"]

    R0 & R1 & R2 & R3 & R4 -->|"主动按需披露：rsi-tree show / expand / back / other"| S["5 路候选补丁与本地执行轨迹"]
    S --> M{"持续学习协议"}

    M -->|"协议 A：Online Test-then-Learn（二值 CI Pass/Fail，不看 Gold Patch）"| G["先盲测锁死第 t 题 Pass@5 / Avg@5"]
    G --> A1["失败分支：Trace2Skill 隔离诊断 + 机理 M0 归纳"]
    A1 --> A2["仓库内跨路径扩题（Diverge）-> 三证据门控"]
    G --> A3["成功分支：通过轨迹 -> 成功经验叶节点"]
    A2 & A3 --> RG["确定性 L1 语义路由压缩（regroup）-> 原子提交 T_t"]

    M -->|"协议 B：Zero-GT 在线抗污染测试（Update-Before-Score）"| J["零真值代理评审（仅看可见 diff 与本地测试，程序化置信度护栏）"]
    J --> U["高置信度成败对比 / 成功经验蒸馏 -> 写入 T_t"]
    U --> G2["更新后全量 5 路正式评分与审计"]
    G2 --> RG2["题级原子 Checkpoint 提交"]

    RG & RG2 -->|"进入下一里程碑 t+1"| T
```

### 1. 三层按需披露技能树（`L0 → L1 → L2`）
从仓库无关的通用种子树 [general-python-swe.yaml](skills/progressive/general-python-swe.yaml) 起步，每次更新落盘为不可变的内容寻址 YAML（`trees/versions/<sha256>.yaml`）：
- **L0（`contract`）**：极简顶层行为契约，永不提前泄露叶节点正文；
- **L1（`infra_probe` 与 `route`）**：
  - 只读环境探针 `infra_probe`（包目录布局、测试配置入口），结构上受保护不被学习覆写；
  - 确定性零 LLM 成本的语义路由桶 `route`：同工程维度（`input`、`validate`、`output`、`state`、`workflow` 等）直连叶子达到 ≥ 2 个时，由 `regroup_open_leaves` 自动归拢，并支持次级 facet 的 `@see` 软链接；
- **L2（`skill` 叶节点）**：高密度仓库级结构化指导（前提、不变式操作、本地验证命令、反模式排除边界、来源与校准信息），仅在求解器主动调用 `rsi-tree expand <id>` 后可见。

### 2. 纯 5 路并行互补探索
5 个隔离容器同时并发运行（`rollouts: 5`、`rollout_workers: 5`、`qwen3.8-flash`、`T = 0.7`），共享同一份 L0 根摘要，各路附加 1 条互补探索指令（[progressive_tree.py](rsi/skills/progressive_tree.py)）：
- `R0 (primary_input)`：沿最有依据的契约深入，优先排查输入与参数解析端；
- `R1 (primary_output)`：沿最有依据的契约深入，优先排查输出、返回与异常端；
- `R2 (competing_sibling)`：优先检验最易混淆的竞争/兄弟假设，证据推翻时 `rsi-tree back` 换枝；
- `R3 (adjacent_entry)`：同一契约下优先检查另一调用入口或相邻代码路径；
- `R4 (open_root)`：强制保持树外视角（`rsi-tree other`），充当防旧树分支过拟合与污染的内置安全阀。

### 3. 双持续学习协议（全程不看 Gold Patch）
- **协议 A — 提交后二值 CI 反馈 Online Test-then-Learn（`pt-parallel5-ci-feedback.yaml`）**：
  1. 对第 *t* 题全部 5 路盲测锁分，固定 `Pass@5` 与 `Avg@5`（绝不读取 Gold Patch）；
  2. *失败分支（`trace2skill_first`）*：`qwen3.8-max` 在隔离容器中诊断失败轨迹并尝试修复（需通过正式 `PASS` 与最终补丁 SHA-256 核验），归纳失败机理 `M0`，并在 ≤ *t* 快照中寻找**另一条已有原生测试覆盖的代码路径**构造同机理行为变体（`Diverge`）。候选叶必须通过**三证据门控（主动展开 + 动作采纳 + 原生行为测试通过）**才能以 `cross_path_verified=True` 正式入树；否则修订为 `M1`、在 `origin_pass=True` 且无第二路径时降级为 `provisional`，或进入 `pending_pool` 等待后续重测；
  3. *成功分支（`success_to_tree`）*：已有通过测试的轨迹直接提炼为成功叶节点入树。
- **协议 B — Zero-GT 在线抗污染测试（`zero-gt-pt-online-noh0.yaml`）**：
  - 物理级 **Update-Before-Score**：在任何隐藏评测执行前，`qwen3.8-max` 仅依据可见补丁与本地测试输出完成代理判定（空补丁程序化强制判错、未经本地测试验证的 `high` 强制降级 `medium`），仅将高置信度成败对比或成功经验写入树。

---

## 实验结果

### 表 1：SWE-Chain-Evo Zero-GT 在线压力测试（25 题 / 125 条轨迹）

在最严苛的 Zero-GT **Update-Before-Score** 协议下（`qwen3.8-flash` 求解 + `qwen3.8-max` 评审/更新，每题 5 路）完成两条演化链的完整对照：

| 演化链基准 | 方法 | 路数 | Pass@5 | Avg@5 (`Pass@1`) | Submit@1 | 总 Token |
|---|---|---:|---:|---:|---:|---:|
| **SQLFluff L10**<br>*(10 题，文件重叠 8.9%)* | Base（冻结单路） | 1 | — | 60.0% | 60.0% (6/10) | 12.8M |
| | EvoMem（在线补丁记忆） | 1 | — | 60.0% | 60.0% (6/10) | 14.7M |
| | Frozen-5（纯 5 路基线） | 5 | 80.0% (8/10) | 70.0% (35/50) | **80.0% (8/10)** | 54.4M |
| | MaTTS（扁平动态 RAG） | 5 | 80.0% (8/10) | 72.0% (36/50) | 70.0% (7/10) | 48.9M |
| | **RSI-PT（渐进式技能树）** | 5 | **80.0% (8/10)** | **74.0% (37/50)** | **80.0% (8/10)** | 55.6M |
| **Click L15**\*\*<br>*(15 题，文件重叠 38.1%)* | Frozen-5（纯 5 路基线） | 5 | **66.7% (10/15)** | 40.0% (30/75) | 46.7% (7/15) | 109.7M |
| | MaTTS（扁平动态 RAG） | 5 | 60.0% (9/15) | 38.7% (29/75) | **53.3% (8/15)** | 113.9M |
| | **RSI-PT（渐进式技能树）** | 5 | **66.7% (10/15)** | **42.7% (32/75)** | 40.0% (6/15) | 115.3M |
| **合计**<br>*(25 题 / 125 条轨迹)* | Frozen-5（纯 5 路基线） | 5 | **72.0% (18/25)** | 52.0% (65/125) | **60.0% (15/25)** | 164.1M |
| | MaTTS（扁平动态 RAG） | 5 | 68.0% (17/25) | 52.0% (65/125) | **60.0% (15/25)** | 162.8M |
| | **RSI-PT（渐进式技能树）** | 5 | **72.0% (18/25)** | **55.2% (69/125)** | 56.0% (14/25) | 170.9M |

<sub>\*\* `click-chain-15-specified` 中里程碑 `evo-f881cb75-006` 存在上游评测脚本遗漏执行声明 `FAIL_TO_PASS` 测试的问题，实际可解上限为 14/15（`10/14 = 71.4%`）。</sub>

**核心发现：**
1. **双链一致超越基线与扁平 RAG**：RSI-PT 是**唯一在两条链上 `Avg@5` 均同时战胜 `Frozen-5` 和 `MaTTS` 的方法**（总计 `+3.2 pp`，SQLFluff `+4.0 pp`，Click 超越 `Frozen-5` `+2.7 pp`、超越 `MaTTS` `+4.0 pp`），总 Token 仅比 `Frozen-5` 增加 `+4.1%`。
2. **中后期持续正增益**：以 `Frozen-5` 归一化后，RSI-PT 在任务流后半段呈现持续上升趋势——SQLFluff 后 5 题 `Avg@5` 达 **92.0%**（`Frozen-5` `80.0%`，`MaTTS` `84.0%`）；Click 后半段 `Pass@5` 达 **87.5%**（`Frozen-5` `75.0%`）。
3. **污染分析印证协议 A 的必要性**：在高重叠度 Click 上，Zero-GT 代理假阳性导致扁平 `MaTTS` 跌到 `Frozen-5` 之下（`38.7%` vs. `40.0%`），直接印证引入**协议 A（提交后二值 CI 反馈 + 跨路径扩题门控）**消除标签噪声的核心价值。

### 表 2：架构消融——为何 v1.0 收束为纯 5 路并行

定版 v1.0 前，我们在 **3 轮完整实验（40 题 / 200 条轨迹）**上评估了串行 `4+1` 综合路由（`complementary_synth`：`R4` 等待 `R0..R3` 完成并读取摘要 / `qwen3.8-max` 逐路审阅）：

| 运行配置（串行 `4+1` 综合路由） | 前 4 路 (`R0..R3`) 均分 | 串行 `R4` 均分 | Δ (`R4` vs. 前 4 路) | `0/4 → R4` 救题数 | 端到端耗时 |
|---|---:|---:|---:|---:|---:|
| SQLFluff G4 (`flash-H0`) | **77.5% (31/40)** | 60.0% (6/10) | **−17.5 pp** | **0 / 10** | 5,440s *(比 Frozen-5 慢 17.6%)* |
| Click G4 (`flash-H0`) | 36.7% (22/60) | 40.0% (6/15) | +3.3 pp | **0 / 15** | 8,153s *(比 Frozen-5 慢 9.4%)* |
| Click G4 (`judge_critique`) | 41.7% (25/60) | 46.7% (7/15) | +5.0 pp | **0 / 15** | 9,407s *(比 Frozen-5 慢 26.2%)* |
| **合计（40 题 / 200 路）** | **48.8% (78/160)** | **47.5% (19/40)** | **−1.3 pp** | **0 / 40** | — |
| *对照：Click `Frozen-5` 并行第 5 路* | 36.7% (22/60) | 53.3% (8/15) | +16.7 pp | **1 / 15** | **7,452s** |

串行 `R4` 在 40 题上实现 **`0/40` 次救题**，均分反低于前 4 路（`−1.3 pp`），并额外增加最高 **+26% 耗时**。因此 v1.0 正式将第 5 路收束为并发 **`open_root`**（`allocation: complementary`），消除串行等待并强化树外抗污染多样性。

---

## 统一对比框架与评测底座

所有学习框架共享完全一致的求解循环、Docker/SWE-bench 评分后端、Token 记账与题级原子 Checkpoint：

| 框架 | 知识载体 | 反馈与更新协议 | 参考来源 |
|---|---|---|---|
| **RSI-PT（渐进式技能树）** | 内容寻址 YAML 技能树（`L0/L1/L2`），主动 `rsi-tree` 按需披露 | **协议 A**：二值 CI 反馈 + `trace2skill_first` + 跨路径扩题三证据门控<br>**协议 B**：Zero-GT `Update-Before-Score` | [计划书](docs/progressive_tree_plan.md) · [L1 生长](docs/progressive_tree_l1_growth.md) · [扩题算法](docs/扩题算法说明.md) |
| **`matts`** | 只追加扁平推理记忆（`matts/versions/<hash>.json`），BM25 + 符号/路径 top-*k* 注入 | Zero-GT `Update-Before-Score` 并行自对比 | [ReasoningBank / MaTTS](https://arxiv.org/abs/2509.25140) |
| **`evomem`** | 只追加 7 元组补丁记忆（`evomem/versions/<hash>.json`） | 严格无监督在线补丁摘要 | [EvoArena](https://arxiv.org/abs/2606.13681) 附录 F.2 与 G.2 |
| **`trace2skill`** | `SKILL.md` + `references/*.md` 目录 | 正式监督 + ReAct 失败修复（`PASS` 哈希门控）+ MAP/REDUCE/APPLY | [Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)（[流程](docs/trace2skill-flow.md)） |
| **`reasoningbank`** | 统一 `SKILL.md` 文档 | 正式 5 路并行自对比重写，带有限轮次文档修复 | 并行自对比 Skill 化适配 |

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

# 4. 运行全量离线确定性回归测试（不调用 API、不启动容器）
python -X utf8 -m unittest discover -s tests -q
```

---

## 实验复现命令（v1.0 标准配置）

### 协议 A：Online Test-then-Learn（二值 CI 反馈 + 跨路径扩题，纯 5 路并行）

```bash
python -m rsi.cli run --benchmark-config configs/benchmark/sqlfluff10-specified-pt-parallel5-ci.yaml
python -m rsi.cli run --benchmark-config configs/benchmark/click15-specified-pt-parallel5-ci.yaml
```

### 协议 B：Zero-GT 在线抗污染测试（`Update-Before-Score`，纯 5 路并行）

```bash
# RSI-PT（纯 5 路并行 complementary，无串行 R4）
python -m rsi.cli run --benchmark-config configs/benchmark/sqlfluff10-specified-zero-gt-g3.yaml
python -m rsi.cli run --benchmark-config configs/benchmark/click15-specified-zero-gt-g3.yaml

# 对照基线：Frozen-5、MaTTS（扁平动态 RAG）与 EvoMem
python -m rsi.cli run --benchmark-config configs/benchmark/sqlfluff10-specified-zero-gt-frozen-parallel5.yaml
python -m rsi.cli run --benchmark-config configs/benchmark/click15-specified-zero-gt-frozen-parallel5.yaml
python -m rsi.cli matts --benchmark-config configs/benchmark/sqlfluff10-specified-zero-gt-matts.yaml
python -m rsi.cli matts --benchmark-config configs/benchmark/click15-specified-zero-gt-matts.yaml
python -m rsi.cli evomem --benchmark-config configs/benchmark/sqlfluff10-specified-evoarena-evomem.yaml
```

### 断点无损恢复与跨运行汇总

```bash
# 从首道未提交题目无损恢复（已提交题目绝不重复调用模型）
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
│   ├── cli.py                  # 统一命令行入口（run、框架别名、doctor）
│   ├── agent/                  # 5 路并行求解器、动作协议、证据与空转病理防护
│   ├── benchmarks/             # SWE-Chain-Evo、SWE-bench 与 Harbor 后端
│   ├── core/                   # 严格配置校验、模型传输、思考流实时归档
│   ├── expansion/              # 机理归纳 M0、跨路径扩题验证、树学习与前瞻预测
│   ├── experiment/             # 题级原子 Checkpoint、审计日志与指标统计
│   ├── frameworks/             # 可插拔对比基线（matts、evomem、trace2skill、reasoningbank）
│   └── skills/                 # 渐进式技能树运行时（rsi-tree）、零真值代理评审、P0–P4 路由
├── configs/{agent,benchmark}/  # v1.0 标准配置（pt-parallel5-ci-feedback、zero-gt-pt-*、各基线）
├── skills/progressive/         # 渐进式披露种子树（general-python-swe.yaml）
├── tasks/                      # 规范化 SWE-Chain-Evo 任务链清单（SQLFluff L10、Click L15）
├── scripts/                    # 实验监控、历史回放与跨运行汇总工具
├── docs/                       # 技术设计文档、P0–P4 阶段规范与离线验收报告
└── tests/                      # 离线确定性单元与集成回归测试集
```

完整文档导航：[docs/README.md](docs/README.md) · [渐进式技能树计划书](docs/progressive_tree_plan.md) · [L1 在线生长设计](docs/progressive_tree_l1_growth.md) · [跨路径扩题算法](docs/扩题算法说明.md) · [正式 PASS 门控](docs/failure-pass-filter.md) · [离线验证说明](docs/validation.md)。

---

## 引用与开源协议

若本研究代码或实验底座对你的工作有帮助，请引用本仓库并同时致谢 [THIRD_PARTY.md](THIRD_PARTY.md) 与 [upstreams.lock.json](upstreams.lock.json) 中锁定的上游工作：

```bibtex
@misc{rsi_progressive_tree_2026,
  title  = {Progressive Disclosure Tree (RSI-PT): Active, Verified Continual Skill Trees for Frozen-Weight Coding Agents},
  author = {steinwey},
  year   = {2026},
  url    = {https://github.com/steinwey/rsi-progressive-tree}
}
```

本项目固定版本复用了 [Qwen-Applications/Trace2Skill](https://github.com/Qwen-Applications/Trace2Skill)、[google-research/reasoning-bank](https://github.com/google-research/reasoning-bank)、[Aiden0526/EvoArena](https://github.com/Aiden0526/EvoArena)、[SWE-bench](https://github.com/SWE-bench/SWE-bench)、[harbor-framework/harbor](https://github.com/harbor-framework/harbor) 与 [anthropics/skills](https://github.com/anthropics/skills) 的相关组件，遵循 [Apache License 2.0](LICENSE) 开源协议。
