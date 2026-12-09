"""Two independently navigable views of the pre-task skill snapshots."""
from dataclasses import replace
from pathlib import Path
import re

import yaml

from rsi import ROOT
from rsi.skills.progressive_tree import _directory_row, render_node, validate_tree

GENERAL_SEED = 'skills/progressive/general-strategies.yaml'


def enabled(config):
    options = config.get('progressive_tree') or {}
    return options.get('enabled') and options.get('allocation') == 'dual_tree'


def seed_document(config):
    name = config['progressive_tree'].get('general_tree', GENERAL_SEED)
    doc = yaml.safe_load((ROOT / Path(name)).read_text(encoding='utf-8'))
    tree = validate_tree(doc)
    if any(tree.nodes[k].kind != 'route' for k in tree.nodes[tree.root].children):
        raise ValueError('General tree needs strategy routes at level 1')
    return doc


def general_for(config):
    # The run pins the snapshot before planning. Pending candidates stay private.
    doc = config.get('_general_document')
    return scoped_tree(validate_tree(doc if doc is not None else seed_document(config)), 'general')


def scoped_tree(tree, scope):
    # Adapt legacy seed instructions without modifying the versioned tree.
    def clean(text):
        text = re.sub(r'rsi-tree other(?: 进入树外探索| 自主探索| 探索)?', '自行调查', text)
        return re.sub(r'rsi-tree (show|expand|back)\b', rf'rsi-tree {scope} \1', text)

    return replace(tree, nodes={
        k: replace(n, summary=clean(n.summary), body=clean(n.body))
        for k, n in tree.nodes.items()})


def directory(tree, *, route_summary=True):
    return '\n'.join(_directory_row(tree, tree.nodes[k], compact=True, route_summary=route_summary)
                     for k in tree.nodes[tree.root].children)


def dual_guide(specific, general, index, direction, *, route_summary=True, preloaded=None):
    text = (
        '## Skill toolkit (two independent trees)\n'
        '具体树 specific（What to investigate — 按问题机制查找历史修复与避坑经验）：\n' + directory(specific, route_summary=route_summary) +
        '\n通用树 general（How to investigate — 按探索/实现/验证/恢复/预算阶段选择策略）：\n' + directory(general, route_summary=route_summary) +
        '\n\n### 双树渐进式披露导航指引\n'
        '- 上方是两棵树的 L0 目录。已加载分支的树从该 L1 开始，其余从 L0 开始。改代码前分别判断问题机制和当前阶段。\n'
        '- L0 → L1 → L2：根据 L1 的分支指引和子节点线索决定是否展开。L2 正文未预加载。若某片叶子可能相关，'
        '优先再展开它到 L2，核对适用条件、操作和验证方法。无匹配时可直接继续调查，遇到新线索时可回来查。\n'
        '- 两棵树的位置互相独立。从 L0 可执行 `rsi-tree specific expand <L1-ID>`。'
        '已在 L1 时直接用 child 列表里的 ID 执行 `rsi-tree specific expand <L2-ID>`。'
        '通用树同理，命令中的 specific 换为 general。\n'
        '- expand 只能打开当前位置列出的 child 或 see_also。show 查看当前位置，back 每次退一层。'
        '例如从通用树 L2 换到另一个 L1，先执行 `rsi-tree general back && rsi-tree general back` 回到根目录。\n'
        '- 导航命令单独用一个 bash 块。只写 rsi-tree 命令，不加 cd、管道或重定向，Python 和其他 shell 命令另起一轮。'
        '可用 && 串联最多 3 条纯导航命令。\n'
        '- **证据优先**：历史经验可能来自成功修复或失败纠错；以本题代码、需求和测试为准，不匹配时果断放弃建议，勿因历史经验扩大修改范围。独立完成整个任务，检查原有行为，留出提交预算。'
    )
    if index == 4:
        return text
    if direction is None:
        fallback = ('沿输入和参数路径正向检查', '从输出与异常反向定位',
                    '用边界用例区分竞争假设', '检查相邻调用入口的兼容性')
        return text + '\n规划不可用，优先' + fallback[index] + '。'
    # Only an actual L1 branch can be preloaded. A loose L2 stays on demand at L0.
    starts = {}
    blocks = []
    for scope, tree in (('specific', specific), ('general', general)):
        path = direction.get(scope + '_path') or []
        node = tree.nodes.get(path[0]) if path else None
        if node is None or node.level != 1 or node.kind == 'skill':
            continue
        starts[scope] = node.id
        blocks.append(f'#### {scope} · {node.id}\n{render_node(tree, node.id)}')
        if preloaded is not None:
            preloaded.setdefault(scope, []).append(node.id)
    preload_text = ''
    if blocks:
        preload_text = ('\n\n### 本路已加载的 L1 分支\n'
                        '可直接展开下列分支中的相关 L2。要换分支，先用对应树的 back 回到 L0。\n'
                        + '\n'.join(blocks))
    return (text + '\n\n### 本路探索方向\n具体树起点：' + starts.get('specific', 'L0') +
            '\n通用树起点：' + starts.get('general', 'L0') +
            '\n待验证假设：' + direction['hypothesis'] + '\n调查方法：' + direction['strategy'] +
            '\n首个只读检查：' + direction['first_check'] + '\n换方向条件：' + direction['switch_if'] +
            preload_text +
            '\n先验证上述方向，再根据观测决定是否换枝。与代码证据冲突时放弃建议。')
