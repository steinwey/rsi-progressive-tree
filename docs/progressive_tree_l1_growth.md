# 渐进式披露树：L1 挂载解耦与在线生长设计

> 适用代码：`rsi/skills/progressive_tree.py`、`rsi/expansion/tree_learning.py`、`skills/progressive/general-python-swe.yaml`
> 前提约束：通用仓库、无仓库/框架硬编码；父节点不泄露叶子正文；不增加逐题 LLM/容器开销；内容寻址 YAML + 单题原子提交 + checkpoint 可重放。

---

## 0. 一页结论

1. **问题 A 的根因不是"挂错了位置"，而是"把环境判别节点当成了机制判别节点的唯一合法宿主"**。
   `grounded_mount` 只检查 `parent.level == 0` 与 `previous.kind == 'skill'`，不区分 L1 的语义类别；而种子树的两个探针恰好都满足条件，于是"业务机制"必然顶替"布局建议"槽位。修复不是改挂载算法，而是给 L1 加**角色**，让基础设施探针在结构上不可被学习写入。

2. **问题 B 的解法不是"让模型学会造 L1 检查"，而是把"位置"从"已验证产物"里剥离**。
   叶子永远在 `L0` 下验证、落盘；随后由一个**确定性、零模型、零容器**的 `regroup` 步骤把它归拢到 `kind: route` 的语义 L1 下。位置可变、正文不可变、版本按正文寻址——这是本设计最关键的一条不变量（见 §2）。

3. **业务机制不要用 `check_command` 判别**。通用 SWE 中"问题机制"在导航时刻通常不可观测（要诊断后才显现）；LLM 为两条经验现造的单行只读命令，跨仓库可执行性与互斥性都不可保证，且必然向"origin 仓库的文件路径"过拟合。`check` 只保留给**环境维度**的判别，问题域组织用**语义 route**（静态 facet 文本，误路由成本只是一次 expand）。

4. **`narrow_verified_leaf` 可以用，但门槛必须建立在"成对条件对照"上**：同一叶子版本曾在条件 A 下跨路径通过，又在条件 B 下被"展开 + 按叶行动 + 测试失败"证伪（且 ≥2 路 rollout 复现），才追加一条排除项；排除项来自既有归纳调用（零额外调用），并做格式 / 反泄露 / 相关性 / 新颖性 / 去重的确定性校验。

**一句话架构**：`check` 判环境，`route` 分问题域，`L2` 存经验；**先挂根、后归位**；验证只认叶子正文，不认叶子位置。

```text
现状（N 题之后）                         本设计（N 题之后）
L0                                       L0
├─ l1-package-layout-probe               ├─ l1-package-layout-probe   [infra_probe]
├─ l1-test-harness-probe                 ├─ l1-test-harness-probe     [infra_probe]
├─ l2-mech-a  (占用了 src 槽位)           ├─ l1-route-input            [route]
├─ l2-mech-b                             │    ├─ l2-mech-a
├─ l2-mech-c                             │    └─ l2-mech-c
├─ ...  (10~30 个平铺叶)                  ├─ l1-route-config           [route]
                                         │    └─ l2-mech-b
                                         └─ l2-mech-d  (单例，暂留根)
```

---

## 1. 现状的结构性诊断（对照代码）

### 1.1 问题 A：宿主类别混用 + 替换语义

`grounded_mount`（`progressive_tree.py:2446-2483`）的可用性判据是：

```python
parents = [p for p in tree.nodes.values() if node.id in p.children]
if len(parents) == 1 and parents[0].level == 0 and previous is not None and previous.kind == 'skill':
    usable.append((item, parents[0], previous))
```

它表达的是"**任何** L0 下的 check，只要它的某个 observation 指向一个 skill，就可以成为新叶的宿主"。种子树里：

- `l1-package-layout-probe -> l2-src-layout-slot`（skill）
- `l1-test-harness-probe -> l2-configured-harness-slot`（skill）

两个分支都满足条件，所以**只要失败轨迹里执行过任一探针并成功归类，业务机制就必然命中**，而且 `adopt_verified_leaf` 的语义是"替换该 observation 的 occupant"（`adopt_verified_leaf:2562-2564` 的 `_assign_branch` + `nodes.pop(previous)`）——布局经验被**删除**，不是并存。

这是两个独立缺陷的叠加：

| 缺陷 | 表现 | 后果 |
|---|---|---|
| 宿主类别未区分 | `infra_probe` 与 `mechanism_check` 同等可挂载 | 业务经验被藏在"目录布局检查"后 |
| 追加语义用替换实现 | 一个 observation 只能有一个 occupant | 同环境仓库的经验互相挤占、旧经验丢失 |

两者叠加，才产生"求解器看到 L0 只有两个无关探针 → 不展开 → `variant_solved_without_leaf`"这条链。

### 1.2 问题 B：位置与验证被焊死

`verification_from_navigation`（`:1470-1542`）要求：展开目标叶之前，**当前访问**的 check 必须执行其 `check_command`、输出唯一归类、且 `child == expand.node_after`。
`verification_from_open_leaf`（`:1545-1642`）要求：`event.node_before == root` 且此前在 root 上 `show` 过。

也就是说，**"挂在哪"直接决定了"用哪个验证器"**。这解释了为什么"在线造 L1"很难：造一个 L1 就等于换一套证据语义，还要额外保证新 check 能跑通。而 `validate_tree`（`:188-218`）进一步把结构锁死：

- L1 只能是 `kind: check`，且必须有 ≥2 个 `outcomes`（或 legacy counter 字段）；
- 每个 outcome 的 child 必须是 `kind: skill`；
- 因此 **L1 下面不可能再挂 L1，也不可能有"无命令的路由节点"**。

`split_direct_leaf`（`:2726-2812`）是当前唯一能造 L1 的原语，但它的入参是 `CheckMount`：必须有 `check_command` + ≥2 个互斥 observation，且原叶必须仍是 `L0` 的直接子节点。这两个前提都很难在在线闭环里自然满足。

### 1.3 现有原语的真实边界

| 原语 | 结构前提 | 证据前提 | 在线可用性 |
|---|---|---|---|
| `adopt_verified_leaf` | 目标是 L0 下的 check 分支，且该分支是 skill | 走 `verification_from_navigation`（依赖 check 可执行、可归类） | 已接；但宿主无类别约束（问题 A） |
| `materialize_open_leaf` | parent 必须是 `level == 0` 的 contract（`:2628`） | 走 `verification_from_open_leaf`（只依赖 show/expand/版本/正文） | 已接；唯一与仓库环境解耦的验证器 |
| `narrow_verified_leaf` | 目标必须是 `kind: skill` | 无（纯文本追加 + 版本刷新） | 未接 |
| `split_direct_leaf` | 原叶是 L0 直接子节点；新 check 命令过 `_read_only_check_command` | 需重新验证两分支 | 未接；且与"归位"互斥（见 §4.5） |

---

## 2. 设计不变量

这四条决定了后面所有取舍，建议写进 `progressive_tree.py` 的模块 docstring：

1. **位置不参与证据**：`accepted_leaves` 是 `{leaf_id: content_version}`（`:2573`），`content_version` 只由 `premise/operation/verification/exclusions` 计算（`:931-937`）。因此**移动叶子不改变任何已采信的证据**，不需要重验。
2. **学习只追加到根，位置由后处理决定**：所有失败/成功叶先以 `L0 -> L2` 落盘（复用现有已验证路径），再由 `regroup` 决定最终归属。`regroup` 不产生新正文、不调用模型、不启动容器。
3. **角色决定可写性**：`infra_probe` 节点对学习永不可写；`route` 节点只做归拢；只有 `mechanism_check` 可以被 `adopt_verified_leaf` 定位。
4. **父节点文本是常量**：`route` 的 `title/summary/body` 来自静态 facet 表，不由叶子内容生成。这样"父节点不泄露"变成构造性性质，而不是靠事后 `_reject_exposed` 兜底。

---

## 3. 议题一：基础设施探针 vs 业务机制的通用解耦

### 3.1 三值角色

给 L1 增加 `node_role`（仅 L1 允许），并把 L1 的 `kind` 扩展为两种：

| 角色 | kind | 判别依据 | 子节点 | 谁能写 |
|---|---|---|---|---|
| `infra_probe` | `check` | 只读命令 + 观察正则 | 环境槽位叶（普通 L2） | 只有种子/维护，**学习不可写** |
| `mechanism_check` | `check` | 只读命令 + 观察正则 | 互斥 L2 | `adopt_verified_leaf` / `split_direct_leaf` |
| `route` | `route` | 无命令，按 title/summary 语义自选 | L2 叶（不做互斥要求） | `regroup` 的确定性移动 |

`route` 不需要 `check_command`，因此 `render_node` 走 contract 分支（打印 body + children），`_check_observations` 自然跳过它，`rsi-tree other` 在 route 上给出 `L1-OTHER`——**现有导航语义完全不用改**。

**默认值取舍**：`node_role` 缺省为 `mechanism_check`。

- 理由：现有 11 个测试文件用手写 check 节点构造合成树（`tests/test_progressive_*.py`、`tests/test_click_observation.py`），缺省若为 `infra_probe` 会全部失效；而现网只有种子树里的 2 个 check，显式标 `infra_probe` 即可覆盖真实风险。
- 代价：旧 checkpoint 里的树副本没有该字段，会按 `mechanism_check` 重放（保持旧行为）。这是可接受的：`ensure_run_tree` 每次新 run 从种子拷贝，新 run 一律拿到带角色的树。
- 防线：加一条单测 `test_seed_trees_declare_probe_roles`，断言 `skills/progressive/*.yaml` 中每个 check 都显式带 `node_role`，防止未来新种子漏标。

### 3.2 挂载决策表

`M0` 提炼完成后，按**确定性顺序**决策（无模型参与）：

| 观察 | 判定 | 行动 |
|---|---|---|
| 只有 `infra_probe` 被触达并归类 | `only_infra_probes_observed` | `L0 -> L2`（open root） |
| 触达 `mechanism_check` 且槽位空闲（v1 未接线 `split_direct_leaf`，此类节点尚不存在；保留分支） | `source_observation` | `adopt_verified_leaf`（替换槽位） |
| 触达 `mechanism_check` 但槽位已被别的已验证叶占据 | `slot_occupied` | `L0 -> L2`（现有分支保留） |
| 无任何可分类观察 | `source_rollout_has_no_classifiable_observation` | `L0 -> L2`（现有分支） |
| 成功侧经验 | 无 | `L0 -> L2` + `provisional` |

对 `tree_learning.py` 的最小改动只有两处：

```python
# tree_learning.py:686  现有
if (_open_root_enabled(config)
        and grounded.get('reason') == 'source_rollout_has_no_classifiable_observation'):
# 改为
if (_open_root_enabled(config)
        and grounded.get('reason') in ('source_rollout_has_no_classifiable_observation',
                                       'only_infra_probes_observed')):
```

并在 `grounded_mount` 的候选循环里加一行 `if node.role != 'mechanism_check': continue`，同时把 `reason` 区分为 `only_infra_probes_observed`（有分类观察但全是 infra）与原来的"没有任何观察"——这两者都走 open root，但前者在诊断报告里可区分，便于观测统计。

**副作用提醒**：`_preferred_failure_rollout` 原本优先选"有自己的可分类挂载点"的失败 rollout；P0 之后该偏好失效，会退化为"第一个非空补丁"，M0 归纳的证据来源可能变化。这是预期行为，但需要在实验对照里记录。

### 3.3 为什么不"先匹配已有的机制 L1"

因为匹配需要语义判断，而唯一便宜的判断方式是：

- 用 embedding 相似度——每道题一次额外调用，违反约束 3；
- 用关键词重叠——`search_hints` 是仓库符号，跨仓库不可比；用 `category` 又长尾；
- 用 LLM 判断——每道题多一次调用，且不可复现。

更关键的是：**挂载点决定验证器**（§1.2），预先匹配会让"验证发生在哪个位置"随任务漂移，破坏证据的可比性。而"先挂根、后归位"把判断推迟到 `regroup`，那里可以用**零成本的 facet 枚举**做判断，且判断错了只影响可达性，不影响正确性。

---

## 4. 议题二：在线动态生长 L1

### 4.1 核心分离：append path 与 compaction path

这是 log-structured store 的思路，直接套到技能树上：

```
任务 t：
  M0 归纳 ──▶ 变体验证（L0 位置，verification_from_open_leaf）
                   │ 三证据通过
                   ▼
            materialize_open_leaf(root)   ← append：只追加，不改已有节点
                   │
                   ▼
            regroup(tree)                 ← compaction：只改 parent 指针
                   │
                   ▼
            dump_tree_version()           ← 单题一次原子提交
```

性质：

- `regroup` 是**纯结构操作**：搬 `children`、建 route 节点、写静态文本；不碰任何叶子的 `premise/operation/verification`。
- 因为 `content_version` 与位置无关，`accepted_leaves` 不需要变更，`verify_tree_chain` 天然兼容。
- 验证仍在最稳的入口（`verification_from_open_leaf` 只要求 show-at-root、expand、版本匹配、正文可见），**与仓库环境零耦合**。
- 失败即回滚：`regroup` 抛错就 dump 未归位的 document，叶子仍在 L0，功能不退化。

### 4.2 触发条件

不要用"rsi-tree show 打开误判率"做触发器——它滞后、噪声大，且真出问题时该修的是标题不是结构。用**结构阈值 + 确定性规则**：

```python
def should_regroup(tree, *, min_group=2, max_root_leaves=8):
    direct = [c for c in tree.nodes[tree.root].children if tree.nodes[c].kind == 'skill']
    if len(direct) < min_group:
        return False
    by_facet = group_by(tree, direct, key=facet_of)          # 无 facet 的不参与
    return any(len(v) >= min_group for v in by_facet.values()) or len(direct) > max_root_leaves
```

三级触发（全部确定性）：

1. **同域成组**：`L0` 下 ≥2 个直连叶共享同一 facet → 建/并入该 facet 的 route。
2. **根扇出超限**：`len(direct) > max_root_leaves`（默认 8）→ 把所有带 facet 的直连叶归位；仍超限的、无 facet 的按"最久未验证"塞进 `l1-route-other`。
3. **已有 route 的单叶并入**：facet 已有 route 时，新叶直接并入（哪怕只有一个），这是保持根扇出有界的主要机制。

不做的：

- 不为 1 个叶建新 route（纯增一次 expand，无收益）；
- 不在题目进行中归位（会改变同一题不同 rollout 看到的树）；
- 不每题都重排（`regroup` 无变更时返回 `None`，不产生新版本）。

**容量护栏**：单个 route 超过 `max_route_leaves`（默认 12）时，后续版本拆成 `l1-route-<facet>-b`。当前 schema 不支持 route 下挂 route，这是不引入第四层的权宜；等真的普遍溢出（说明 facet 粒度太粗）再做二级。

### 4.3 两种 L1 形态对比

| 维度 | `check_command` 判别型 L1 | 语义 `route` 型 L1 |
|---|---|---|
| 判别依据 | 运行时机器可读输出（`key=value`） | 求解器读 title/summary 自主判断 |
| 跨仓库可执行性 | **低**：依赖解释器可用、仓库布局、依赖安装；复杂仓库里单行只读命令极易失败 | **100%**：不执行任何东西 |
| 互斥性保证 | 需要构造性验证（两个 regex 恰好互斥、且并集覆盖） | 不要求互斥；错选可 `back` |
| 误判成本 | **硬失败**：命令失败→无法归类→导航证据 `unknown`→候选进待验池（`grade_unknown`） | **软失败**：多一次 expand，或换枝；不污染证据 |
| 误判率 | 假阴性高（环境差异）；假阳性低 | 假阳性中等（标题不准），可恢复 |
| 生成成本 | LLM 生成 + 必须实机执行证明（容器秒级） | 0（facet 是 1 个枚举 token，随归纳调用产出） |
| 工程复杂度 | 高：schema 校验、AST 白名单、超时、输出稳定性、跨仓库执行 | 低：schema 一个分支 + render 分支 + 一个纯函数 |
| 证据强度 | 强：可机器判定"因检查而选中" | 弱：只能证明"展开 + 动作 + 测试"；无法证明"因观察而选中" |
| 失效模式 | 探针腐化（文件改名、依赖缺失、解释器不同） | 标题语义漂移、facet 误分 |
| 适用对象 | **环境维度**（布局、测试框架、包管理、配置存在性） | **问题域**（解析、校验、格式化、状态……） |

**结论**：两者不是替代关系，是**分工**。

- `check` 只回答"这个仓库长什么样"——这类问题在今天和明天都稳定、可只读、可跨仓库（`src/` 存在吗、有 `pyproject.toml` 吗）。
- `route` 回答"这个问题像哪一类"——这类问题只能靠语义，且错判可恢复。
- 业务机制**不要**期待 `check`：它的判别条件就是待修的 bug 本身，导航时刻不可观测。

这也回答了"要不要允许纯语义 L1"：**要，但必须显式建模成 `kind: route`，而不是让 `check` 退化成一个永远返回常量、只为走流程的命令**。后者会污染证据链（求解器执行一个无信息命令，却被记为"有分类观察"）。

### 4.4 为什么用 facet，而不是聚类 / embedding

- **category 长尾**：归纳提示词只要求"category"，不同任务的措辞几乎不重复，按字符串聚类永远得到单例，`min_group=2` 永远不会触发。
- **token Jaccard 聚类**：可行，但阈值敏感，且中英文混排（现有种子是中文、`Mechanism.category` 可能是英文）下不稳定。
- **embedding 聚类**：每道题一次额外调用，违反约束 3，且不可复现。
- **facet 枚举**：在既有归纳调用里多要一个字段（约 1 token 输出），由模型完成语义归类，系统只做确定性分桶。桶的数量、名称、文本全部是**数据**（`FACETS` 常量，可配置），不是逻辑，也不含任何仓库/框架名。

建议 facet 表（通用工程维度，非业务子系统）：

```python
FACETS = {
    'input':    ('解析与输入处理', '词法、语法、参数与输入边界相关的已验证经验。'),
    'validate': ('边界与合法性校验', '取值、状态与前置条件的校验相关经验。'),
    'output':   ('输出与序列化', '格式化、渲染、序列化与返回结构相关经验。'),
    'config':   ('配置与默认值', '配置读取、默认值、优先级与环境差异相关经验。'),
    'state':    ('状态与生命周期', '初始化、清理、缓存与生命周期相关经验。'),
    'error':    ('异常与错误语义', '异常类型、错误信息与错误传播相关经验。'),
    'api':      ('接口与兼容性', '公共接口、调用约定与向后兼容相关经验。'),
    'io':       ('IO 与命令行', '文件、路径、CLI 与外部进程相关经验。'),
    'workflow': ('成功轨迹复用', '成功 rollout 中值得复用的工作流经验。'),
    'other':    ('其他经验', '暂未归类的已验证经验。'),
}
```

route 的 `title/summary` 直接来自该表，因此**父节点文本是常量**：`_reject_exposed` 由构造保证通过，不需要在运行时比较叶子正文。route 的 `body` 也是模板文本，例如：

```
NODE_BODY l1-route-input
这里按问题域归拢已验证经验，不执行检查命令。
先读子节点标题判断是否属于本域；不属于则 rsi-tree back 换枝，或 rsi-tree other 探索树外。
```

**facet 缺失时**（旧机制、`_mechanism_from_success_lesson` 等路径）回退到 `'other'`；成功侧固定 `'workflow'`，这样成功经验不会混进失败机制域。

### 4.5 `split_direct_leaf` 何去何从

在本设计下，`split_direct_leaf` 与"归位"互斥：它要求原叶是 `L0` 直接子节点，而归位后叶子在 route 下；它也要求一个能互斥区分两条经验的只读命令，而这正是 §5 论证的不可靠假设。

建议：

- **v1 不接线**，保留函数与单测（它已实现得很干净，是研究对照的好素材）。
- 若未来要做，前置条件收紧为：两条经验都已 `cross_path_verified`、同 facet、且探针能在**两个不同仓库**上给出不同观测（见 §5.3）。
- 对照实验里可作为消融项：`route-only` vs `route+split`。

---

## 5. 议题三：在线自动生成 `check_command` 的可靠性

### 5.1 四个失败面

1. **可执行性**：`python` 未必存在（可能是 `uv run python`/`pdm`/conda 环境）；即便存在，`import <repo包>` 在干净 checkout 里通常失败。现有 `_read_only_check_command`（`:353-375`）允许 `python -c` 与 `python <script>.py`，**都要求不导入仓库代码**才安全——但 LLM 最自然的写法恰恰是 `import`。
2. **输出稳定性**：路径分隔符、版本号、locale、警告、颜色码都会混入 stdout；正则若不是 `(?m)^...$` 锚定，很容易误匹配。
3. **互斥性与完备性**：两条经验 `A`/`B` 的判别条件经常重叠或都不命中。`validate_tree` 只能验证"两个 regex 语法合法且观测名不同"，不能验证语义互斥——这需要**构造性反例**。
4. **过拟合**：最容易造出的"能跑通的命令"往往写死了 origin 仓库的路径（`sqlfluff/dialects/...`），换仓库立即失效——这正好与"通用"相反。

### 5.2 现有校验器挡得住什么

| 风险 | `_read_only_check_command` 现状 | 结论 |
|---|---|---|
| shell 注入（`;`、`|`、`$()`、重定向） | 有 `_unquoted_shell_meta` 拦截 | ✅ 够用 |
| 写文件 | 未检查 `open(...,'w')`、`shutil`、`os.remove` | ❌ 需 AST 白名单 |
| 网络/子进程 | 未检查 `subprocess`、`socket`、`urllib` | ❌ 需 AST 白名单 |
| 语义过拟合 | 无法检查 | ❌ 只能靠"双仓库判别" |
| 超时/卡死 | 无 | ❌ 需外层超时 |

所以：**即使加 AST 白名单，也只能解决"安全"，解决不了"通用"**。

### 5.3 更稳健的替代：probe DSL + 双仓库判别

如果一定要自动造 `check`，不要让模型写 shell，让它写**结构化描述**，由编译器生成命令：

```yaml
probe: {kind: path_exists, arg: src}                       # 环境
probe: {kind: file_has_regex, path: pyproject.toml, pattern: '^\[tool\.pytest'} 
probe: {kind: glob_count_ge, pattern: 'tests/test_*.py', n: 1}
```

编译成固定的 `python -B -c` 模板，只允许 `pathlib/os.path/json/re/sys` 与 `print`，禁止 `open` 写模式、`subprocess`、`eval/exec/compile/__import__`。然后在**至少两个不同仓库**（源仓库 + 任意一个已跑过的仓库快照）上执行：

- 两次都 exit 0；
- 输出都恰好归类到**一个**声明的 observation；
- 且**两次归类不同**（否则这条探针没有判别力，降级为 route）。

只有通过"双仓库 + 判别力"检验的探针才允许落成 `mechanism_check`。按这个标准，绝大多数业务机制会被拒——这正是期望结果，它们应该走 route。

**运行时兜底**：探针失败或输出不可归类时，现有 `_judge_expand` 会记为 `unknown`（`:1395-1398`），不会误判 `supported`。建议再加一条：check 节点 body 明确写"命令失败或输出无法归类时，不要继续猜，用 `rsi-tree back` 换枝或 `rsi-tree other`"——种子树已有类似措辞，保持即可。

---

## 6. 议题四：`narrow_verified_leaf` 的在线触发

### 6.1 触发门槛（全部满足才触发）

1. **同一叶子版本被展开**：失败 rollout 的 `tree_navigation` 中存在 `kind == 'expand'` 且 `node_after == L`、`content_version == accepted_leaves[L]`。版本不同说明叶子已变，不能拿来对照。
2. **动作证据为 supported**：求解器确实按叶子要求做了（否则失败原因是"没照做"，收窄毫无意义）。
3. **测试证据为 failed**（不是 `unknown`）：`unknown` 归 `grade_unknown`，不进收窄。
4. **该叶子有既往跨路径通过记录**：`provenance.verification_tier == 'cross_path_open_leaf'` 或 `calibration.cross_path_verified == True`。新叶不收窄。
5. **至少 2 路独立 rollout 呈现同一反例模式**（任务内 5 路；不足 2 路时该任务不收窄）。这是最便宜也最有效的防误伤手段——单路失败可能只是求解器自己的操作失误。
6. **排除项数量未超限**（默认 3）。超过则不再追加，改为 `calibration.demoted = True`（渲染时提示"已多次证伪，优先考虑其他解释"）。

这就是计划书 §2.3 所说的"成对条件对照"：**A 条件下旧动作成立、B 条件下旧动作可观测失败**，两个条件都必须有 rollout 记录。

### 6.2 排除项文本从哪来

**不新增模型调用**。在既有 `INDUCE_SYSTEM_PROMPT` 输出里增加两个可选字段：

```json
"counterexample": {"leaf_hint": "解析边界经验", "exclusion": "当输入来自配置覆盖而非命令行时，本条不适用。"}
```

- 归纳调用本来就在读失败轨迹（其中包含求解器展开过的叶子正文），所以模型有足够信息。
- 提示词明确：**只在"证据显示某条已展开经验被照做却仍失败"时填写**，否则留空。
- 系统侧仍要把它当作不可信文本，做下面的确定性校验。

### 6.3 校验清单（确定性，防误伤）

| 校验 | 规则 | 防的是什么 |
|---|---|---|
| 格式 | 单行、12–200 字符、无 `test_` 名称、无 `excluded_symbols` 中的符号 | 泄露测试/符号 |
| 反泄露 | 与**新机制**的 `invariant_behavior` / `candidate_skill_bullet` 的 6-gram 交集为空 | 排除项变成新规则的剧透 |
| 相关性 | 与失败任务 prompt / 失败输出的内容词交集 ≥2 | 泛泛的"其他情况下不适用" |
| 新颖性 | 至少含 1 个不出现在 `premise` 中的内容词，且与 `premise` 的 4-gram 交集为空 | 把前提抄成排除项，等于没写 |
| 去重 | 不与已有 `exclusions` 重复 | 版本抖动 |

`narrow_verified_leaf` 本身已经保证"只追加、不改正文、版本刷新、幂等"（`:2702-2723`），这些不需要改。改动只在于：

- 调用点放在 `generate_variant` **之前**：如果失败能被"已有叶过宽"解释，就不必再花一次扩题预算去学一条新叶；
- 决策结果写 `decision: 'leaf_narrowed'`，与 `leaf_accepted` 区分，便于统计；
- `accepted_leaves` 同步刷新（函数已返回）。

### 6.4 为什么不会误伤正确叶子

- 收窄**永不动** `operation` / `verification`，只追加一行展示文本；
- 叶子照常可展开，只是多一条"何时不适用"，最坏情况是少覆盖一个场景；
- 每条排除项带 `provenance`（`{rollout, task_id, exclusion, at_version}`），可逐条回滚；
- 版本是内容寻址的，回滚 = 把 `current_tree_version` 指回上一个 YAML。

---

## 7. 分阶段落地

### P0 — 解耦挂载（半天，~80 行）

**目标**：业务机制不再落到 `infra_probe` 下；问题 A 消失。

1. `TreeNode` 增 `role: str = 'mechanism_check'`；`_node` 的 check 分支接受可选 `node_role`，校验枚举；`_mapping` 回写。
2. `skills/progressive/general-python-swe.yaml`：两个 L1 加 `node_role: infra_probe`；根 `summary` 改写（不再只提"执行 check_command"）。
3. `grounded_mount`：候选循环里跳过非 `mechanism_check`；reason 区分 `only_infra_probes_observed`。
4. `tree_learning.learn_failure_on_tree`：open-root 触发条件加上新 reason。
5. 确认训练用 agent 配置已设 `open_root_expansion: true`（目前仅 `configs/agent/progressive-g4-general-fallback-b.yaml` 设了；其余配置 P0 后会一律 `mount_deferred`，不生长）。
6. 同步 `tests/test_progressive_smoke_fixes.py` 里的 `SEED_HASHES`。

**验收测试**

- `test_infra_probe_never_mounts`：喂种子树 + 一条执行 `l1-package-layout-probe` 命令的 rollout，断言 `grounded_mount(...)['mount'] is None` 且 reason 正确。
- `test_mechanism_check_still_mounts`：合成 `node_role: mechanism_check` 的树，原有挂载测试全绿。
- `test_failure_mounts_open_root_and_keeps_layout_leaf`：端到端断言新叶是 `root.children` 成员，且 `l2-src-layout-slot` 仍在、正文未变。
- `test_seed_trees_declare_probe_roles`：所有种子 check 显式带 `node_role`。

**回滚**：删掉 seed 里的 `node_role` 即退回旧行为（默认 `mechanism_check`）；代码路径单一，无状态迁移。

### P1 — 支持 `kind: route`（一天，~120 行）

**目标**：树能表达"纯语义 L1"，但仍不自动创建。

1. `_KINDS` 改为 `{0: ('contract',), 1: ('check', 'route'), 2: ('skill',)}`。
2. `_node`、`validate_tree`、`_mapping`、`render_node` 各加 route 分支：
   - route 不得有 `check_command/outcomes`；
   - children 必须全是 skill；
   - 可有 `body`。
3. `render_node` 的 route 输出与 contract 一致（body + 子节点标题）。
4. 单测：route 渲染、expand 行为、`other` 边、非法 route 被拒。

**验收**：现有 169 项测试全绿；新增 route 用例。

### P2 — 归位与提交（一天半，~150 行）

**目标**：问题 B 消失，`L0` 扇出有界。

1. `FACETS` 常量 + `facet_route_id()`；`Mechanism` 增 `facet: str = ''`（归纳提示词加枚举字段）。
2. `provenance.facet` 在 `materialize_open_leaf` / `adopt_verified_leaf` 时写入。
3. `regroup_open_leaves(tree, ...) -> dict | None`：纯函数，返回 `{'document', 'moves'}`；无变更返回 `None`。
4. `commit_tree(output, document, accepted)`：`validate_tree` → `regroup` → `dump_tree_version`，返回 `{'version','path','moves','accepted_leaves'}`。
5. 把 `tree_learning.py` 里 6 处 `dump_tree_version(output, adopted['document'])`（`:609`、`:773`、`:885`、`:1205`、`:1364`、`:1570`）和 `prediction.py:617` 的 1 处替换成 `commit_tree`。这一步是 P2 的主要风险点：漏掉任何一处都会出现"同一叶在两条路径下位置不同"。建议加单测断言 `rsi` 内除 `progressive_tree.py` 外不再直接调用 `dump_tree_version`。
6. 新配置键 `progressive_tree.routes: {enabled, min_group, max_root_leaves, max_route_leaves}`，并更新 `settings()` 的允许键集合（`:74-76`）。

**验收测试**

- `regroup` 移动后每个叶子的 `content_version` 严格不变；
- `accepted_leaves` 不变、`verify_tree_chain` 可重放；
- 幂等：连续两次 `regroup` 第二次返回 `None`；
- 单叶不建 route；`min_group` 达到才建；
- 根扇出超过 `max_root_leaves` 时溢出到 `route-other`；
- 泄露：route 文本对任意叶子正文的 6-gram 交集为空（构造性，应恒成立）。

**回滚**：`routes.enabled: false` 即恢复全平铺；已归位的树可以继续用（route 是合法节点）。

### P3 — 反例收窄（一天，~100 行）

**目标**：`narrow_verified_leaf` 上线，且只在强信号下触发。

1. 归纳提示词加 `counterexample` 可选字段；`Mechanism` 加对应可选字段。
2. `narrow_candidate(...)`：按 §6.1 门槛 + §6.3 校验，产出 `{'leaf_id','exclusion','evidence'}` 或 `None`。
3. `learn_failure_on_tree` 在 `generate_variant` **之前**调用 `narrow_candidate`；命中则 `commit_tree` 并直接返回 `decision: 'leaf_narrowed'`（不再消耗扩题预算）。
4. 超过 3 条排除项 → `calibration.demoted`。

**验收测试**

- 正例：两路 rollout 均"展开、按叶行动、测试失败"，版本匹配 → 追加一条，版本刷新；
- 反例：只有 1 路呈现该模式 / 动作证据 `unknown` / 版本不匹配 / 排除项与新机制正文有 6-gram 重叠 → 全部拒绝；
- 幂等：同一条排除项重复提交返回 `None`；
- 回滚：指回上一版本后叶子恢复原状。

### P4 —（可选）probe DSL

只有当实验证明"环境探针不够用、需要业务 check"时才做。在此之前，任何自动生成 `check_command` 的路径都不应接线。

---

## 8. 指标与风险

**过程指标（每道题记录，进 `report`）**

| 指标 | 定义 | 期望 |
|---|---|---|
| `root_fanout` | `L0` 的 children 数 | 稳定在 2 + routes，≤ 12 |
| `route_hit_rate` | 进入 route 后继续 expand 到叶的比例 | > 60% |
| `root_show_no_expand` | `show` at L0 后未 expand 的任务占比 | 下降 |
| `leaf_reuse_rate` | 历史叶在后续任务被展开的比例 | 上升 |
| `misroute_rate` | 进入 route 后 3 条命令内 `back` 的比例 | < 30% |
| `mount_accept_rate` | 失败叶采信率 | 不低于 P0 前 |

**风险**

1. **facet 误分** → 叶子可达性下降。缓解：`other` 兜底、route 容量护栏、可离线重新 facet（不动正文）。
2. **route 变成"第二层平铺"**：某个 facet 下 >12 叶。缓解：容量护栏 + 拆分后缀；中期考虑第四层（需要 schema 放宽，暂不做）。
3. **P0 后学习率下降**：`open_root_expansion` 未开，或 `_preferred_failure_rollout` 选中的证据变差。缓解：先开 flag 做一轮小样本对照。
4. **旧 checkpoint 兼容**：缺 `node_role` 的树按 `mechanism_check` 重放，保持旧行为；新 run 从新种子启动。
5. **计划书偏离**：`docs/progressive_tree_plan.md` §2.1 强调"L1 是可观测判别谓词"。本设计把 L1 拆成"判别（check）"与"组织（route）"两种，建议在计划书里同步这一节，并把消融实验列为：`flat` / `route` / `check(env)` / `route+split`。

---

## 9. 与现有计划书的差异（需要同步的段落）

| 计划书位置 | 现状 | 本设计的修正 |
|---|---|---|
| §2.1 L1 定义 | 只承认"可观测判别谓词" | 增加 `route` 作为组织层；判别谓词仅用于环境维度 |
| §2.3 四种演进操作 | 裂分与收窄并列 | 裂分降为可选优化；收窄保留但收紧门槛；新增"归位（Regroup）"作为第五种结构操作 |
| §3.2 步骤 4 第 2 类 | "仅修父摘要、判别条件或挂载位置" | 挂载位置由 `regroup` 确定性决定，不再作为需要复验的修复项 |
| §5 实施路线 | 未列 L1 生长 | 增加 P0–P3 四个阶段与验收测试 |
