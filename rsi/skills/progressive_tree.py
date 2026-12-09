"""Per-route skill tree. The solver opens a node; nothing is preselected.

The initial prompt carries the root directory, route topics and navigation commands.
`rsi-tree show`, `rsi-tree expand`, `rsi-tree back` and `rsi-tree other` are
ordinary shell actions. This session answers them on the host so each rollout
keeps its own position, and a leaf's premise, operation and verification enter
that route only after expand. `rsi-tree other` records an open edge without
revealing an unopened leaf. Other commands still run in the task environment.

A check node is either the original counter probe or a list of observations.
The observation command is one token, or one read-only python command.
Each observation names the child to open after the solver reads that result.
"""
import hashlib
import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from rsi import ROOT
from rsi.core.common import write_json

_ID = re.compile(r'[a-z][a-z0-9-]{0,63}')
_COMMAND = re.compile(r'[a-z][a-z0-9_-]{0,63}')
_KINDS = {0: ('contract',), 1: ('check', 'route'), 2: ('skill',)}
_CHECK_ROLES = ('infra_probe', 'mechanism_check')
_SHOW = re.compile(r'^rsi-tree show$')
_BACK = re.compile(r'^rsi-tree back$')
_OTHER = re.compile(r'^rsi-tree other$')
_EXPAND = re.compile(r'^rsi-tree expand ([a-z][a-z0-9-]{0,63})$')

FACETS = {
    'input': ('解析与输入处理', '词法、语法、参数与输入边界相关的已验证经验。'),
    'validate': ('边界与合法性校验', '取值、状态与前置条件的校验相关经验。'),
    'output': ('输出与序列化', '格式化、渲染、序列化与返回结构相关经验。'),
    'config': ('配置与默认值', '配置读取、默认值、优先级与环境差异相关经验。'),
    'state': ('状态与生命周期', '初始化、清理、缓存与生命周期相关经验。'),
    'error': ('异常与错误语义', '异常类型、错误信息与错误传播相关经验。'),
    'api': ('接口与兼容性', '公共接口、调用约定与向后兼容相关经验。'),
    'io': ('IO 与命令行', '文件、路径、CLI 与外部进程相关经验。'),
    'workflow': ('成功轨迹复用', '成功 rollout 中值得复用的工作流经验。'),
    'other': ('其他经验', '暂未归类的已验证经验。'),
}


def normalize_facet(value):
    text = str(value or '').strip().lower()
    return text if text in FACETS else ''


def facet_route_id(facet, suffix=''):
    key = normalize_facet(facet) or 'other'
    return f'l1-route-{key}-{suffix}' if suffix else f'l1-route-{key}'


@dataclass(frozen=True)
class TreeNode:
    id: str
    level: int
    kind: str
    title: str
    summary: str
    body: str = ''
    children: tuple = ()
    counter_command: str = ''
    query_command: str = ''
    count_increased: str = ''
    count_unchanged: str = ''
    check_command: str = ''
    outcomes: tuple = ()
    premise: str = ''
    operation: str = ''
    verification: str = ''
    exclusions: tuple = ()
    provenance: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    role: str = ''
    see_also: tuple = ()


@dataclass(frozen=True)
class SkillTree:
    id: str
    root: str
    nodes: dict
    source: str


def enabled(config):
    block = config.get('progressive_tree') or {}
    return isinstance(block, dict) and block.get('enabled') is True


def settings(config):
    """Validate the flag. A relative tree path is stored from the repository root."""
    block = config.get('progressive_tree', {'enabled': False})
    if not isinstance(block, dict) or set(block) - {'enabled', 'tree', 'capture_disclosure_baseline',
                                                    'disclosure_leaf_id', 'allocation', 'prediction',
                                                    'open_root_expansion', 'success_to_tree', 'routes',
                                                    'failure_pipeline', 'max_failure_rollouts', 'synth_h0',
                                                    'self_refine', 'general_tree', 'semantic_maintenance',
                                                    'route_maintenance'}:
        raise ValueError('Invalid progressive_tree configuration')
    if 'capture_disclosure_baseline' in block and type(block['capture_disclosure_baseline']) is not bool:
        raise ValueError('progressive_tree.capture_disclosure_baseline must be a boolean')
    leaf_id = block.get('disclosure_leaf_id')
    if leaf_id is not None and not isinstance(leaf_id, str):
        raise ValueError('progressive_tree.disclosure_leaf_id must be a leaf id')
    if 'allocation' in block and block.get('allocation') not in _ALLOCATIONS:
        raise ValueError('Invalid progressive_tree.allocation: ' + str(block['allocation']))
    if block.get('allocation') in ('tree_planned', 'dual_tree') and config.get('rollouts') != 5:
        raise ValueError('Planned exploration requires exactly five rollouts')
    if 'general_tree' in block and block.get('allocation') != 'dual_tree':
        raise ValueError('general_tree requires dual_tree allocation')
    if 'open_root_expansion' in block and type(block.get('open_root_expansion')) is not bool:
        raise ValueError('progressive_tree.open_root_expansion must be a boolean')
    for flag_name in ('semantic_maintenance', 'route_maintenance'):
        if flag_name in block and type(block[flag_name]) is not bool:
            raise ValueError(f'progressive_tree.{flag_name} must be a boolean')
    if 'success_to_tree' in block and type(block.get('success_to_tree')) is not bool:
        raise ValueError('progressive_tree.success_to_tree must be a boolean')
    if 'failure_pipeline' in block and block['failure_pipeline'] not in (
        'diverge_first', 'trace2skill_first', 'trace2skill_pass',
    ):
        raise ValueError('progressive_tree.failure_pipeline must be diverge_first, trace2skill_first or trace2skill_pass')
    if 'max_failure_rollouts' in block:
        cap = block.get('max_failure_rollouts')
        if cap is not None and (type(cap) is not int or cap <= 0):
            raise ValueError('progressive_tree.max_failure_rollouts must be null or a positive integer')
    flag = block.get('enabled', False)
    if type(flag) is not bool:
        raise ValueError('progressive_tree.enabled must be a boolean')
    if not flag:
        if 'tree' in block:
            raise ValueError('progressive_tree.tree requires enabled: true')
        if 'allocation' in block:
            raise ValueError('progressive_tree.allocation requires enabled: true')
        if 'prediction' in block:
            raise ValueError('progressive_tree.prediction requires enabled: true')
        if 'open_root_expansion' in block:
            raise ValueError('progressive_tree.open_root_expansion requires enabled: true')
        if 'success_to_tree' in block:
            raise ValueError('progressive_tree.success_to_tree requires enabled: true')
        if 'routes' in block:
            raise ValueError('progressive_tree.routes requires enabled: true')
        if 'failure_pipeline' in block:
            raise ValueError('progressive_tree.failure_pipeline requires enabled: true')
        if 'max_failure_rollouts' in block:
            raise ValueError('progressive_tree.max_failure_rollouts requires enabled: true')
        if 'synth_h0' in block:
            raise ValueError('progressive_tree.synth_h0 requires enabled: true')
        if 'self_refine' in block:
            raise ValueError('progressive_tree.self_refine requires enabled: true')
        return {'enabled': False}
    if config.get('skill_routing', {}).get('enabled') or config.get('repository_skill', {}).get('enabled'):
        raise ValueError('progressive_tree cannot be combined with BM25 skill routing')
    raw = block.get('tree')
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('progressive_tree.tree must be a path')
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise ValueError(f'progressive_tree file not found: {raw}')
    load_tree(path)
    try:
        stored = path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        stored = str(path.resolve())
    result = {
        'enabled': True, 'tree': stored, 'allocation': block.get('allocation', 'shared'),
        'prediction': _prediction_block(block.get('prediction')),
        'open_root_expansion': block.get('open_root_expansion', False) is True,
        'success_to_tree': block.get('success_to_tree', False) is True,
        'routes': _routes_block(block.get('routes')),
        'failure_pipeline': block.get('failure_pipeline', 'diverge_first'),
        'max_failure_rollouts': block.get('max_failure_rollouts'),
        'synth_h0': _synth_h0_block(block.get('synth_h0')),
    }
    for flag_name in ('semantic_maintenance', 'route_maintenance'):
        if flag_name in block:
            result[flag_name] = block[flag_name]
    if result['allocation'] == 'dual_tree':
        if (result['prediction']['enabled'] or result['open_root_expansion']
                or result['synth_h0']['enabled'] or (config.get('expansion') or {}).get('mode', 'off') != 'off'):
            raise ValueError('dual_tree requires prediction, expansion and synthesis to be off')
        from rsi.skills.dual_tree import GENERAL_SEED
        general = block.get('general_tree', GENERAL_SEED)
        if not isinstance(general, str) or not general.strip():
            raise ValueError('Expected general_tree path')
        result['general_tree'] = general
    if 'self_refine' in block:
        from rsi.expansion.config import skill_refine_settings
        from rsi.skills.proxy_judge import online_zero_gt_enabled

        result['self_refine'] = skill_refine_settings(block['self_refine'])
        if result['self_refine']['enabled'] and online_zero_gt_enabled(config):
            raise ValueError('progressive_tree.self_refine requires scoring before Skill updates')
    if result['failure_pipeline'] == 'trace2skill_pass':
        from rsi.skills.proxy_judge import online_zero_gt_enabled

        if result['prediction']['enabled'] or online_zero_gt_enabled(config):
            raise ValueError('progressive_tree.trace2skill_pass requires formal scoring first and prediction disabled')
    return result


def _synth_h0_block(raw):
    """Normalize Phase-1.5 unsupervised H0 / per-route Judge Critique settings for complementary_synth."""
    if raw is None:
        return {'enabled': False}
    if not isinstance(raw, dict):
        raise ValueError('progressive_tree.synth_h0 must be a mapping')
    allowed = {'enabled', 'model', 'mode', 'max_chars'}
    if set(raw) - allowed:
        raise ValueError('progressive_tree.synth_h0 has unknown keys')
    flag = raw.get('enabled', False)
    if type(flag) is not bool:
        raise ValueError('progressive_tree.synth_h0.enabled must be a boolean')
    if not flag:
        if set(raw) - {'enabled'}:
            raise ValueError('progressive_tree.synth_h0 requires enabled: true')
        return {'enabled': False}
    mode = raw.get('mode', 'summary')
    if mode not in ('summary', 'judge_critique'):
        raise ValueError('progressive_tree.synth_h0.mode must be summary or judge_critique')
    default_model = 'judge' if mode == 'judge_critique' else 'solver'
    model_role = raw.get('model', default_model)
    if model_role not in ('solver', 'editor', 'judge'):
        raise ValueError('progressive_tree.synth_h0.model must be solver, editor, or judge')
    default_max_chars = 4800 if mode == 'judge_critique' else 2600
    max_chars = raw.get('max_chars', default_max_chars)
    if type(max_chars) is not int or max_chars < 400:
        raise ValueError('progressive_tree.synth_h0.max_chars must be an integer >= 400')
    out = {'enabled': True, 'model': model_role, 'max_chars': max_chars}
    if 'mode' in raw:
        out['mode'] = mode
    return out


def synth_h0_options(config):
    """Read Phase-1.5 H0 synthesis settings from a task config."""
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    if not isinstance(block, dict) or 'synth_h0' not in block:
        return {'enabled': False}
    return _synth_h0_block(block.get('synth_h0'))


def _routes_block(raw):
    """Normalize route compaction settings. Missing block keeps compaction off."""
    if raw is None:
        return {'enabled': False}
    if not isinstance(raw, dict):
        raise ValueError('progressive_tree.routes must be a mapping')
    allowed = {'enabled', 'min_group', 'max_root_leaves', 'max_route_leaves'}
    if set(raw) - allowed:
        raise ValueError('progressive_tree.routes has unknown keys')
    flag = raw.get('enabled', False)
    if type(flag) is not bool:
        raise ValueError('progressive_tree.routes.enabled must be a boolean')
    if not flag:
        if set(raw) - {'enabled'}:
            raise ValueError('progressive_tree.routes requires enabled: true')
        return {'enabled': False}
    min_group = raw.get('min_group', 2)
    max_root = raw.get('max_root_leaves', 8)
    max_route = raw.get('max_route_leaves', 12)
    if type(min_group) is not int or min_group < 2:
        raise ValueError('progressive_tree.routes.min_group must be an integer >= 2')
    if type(max_root) is not int or max_root < 2:
        raise ValueError('progressive_tree.routes.max_root_leaves must be an integer >= 2')
    if type(max_route) is not int or max_route < 2:
        raise ValueError('progressive_tree.routes.max_route_leaves must be an integer >= 2')
    return {'enabled': True, 'min_group': min_group, 'max_root_leaves': max_root,
            'max_route_leaves': max_route}


def route_options(config):
    """Read route compaction settings from a task config."""
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    # Semantic placement compares unassigned leaves against the pre-task branches.
    if not isinstance(block, dict) or block.get('route_maintenance') or 'routes' not in block:
        return {'enabled': False}
    return _routes_block(block.get('routes'))


def _prediction_block(raw):
    """Normalize prediction settings. A missing block stays off."""
    if raw is None:
        return {'enabled': False}
    if not isinstance(raw, dict):
        raise ValueError('progressive_tree.prediction must be a mapping')
    allowed = {'enabled', 'max_per_task', 'horizon', 'stress_test_all_pass'}
    if set(raw) - allowed:
        raise ValueError('progressive_tree.prediction has unknown keys')
    flag = raw.get('enabled', False)
    if type(flag) is not bool:
        raise ValueError('progressive_tree.prediction.enabled must be a boolean')
    if not flag:
        if set(raw) - {'enabled'}:
            raise ValueError('progressive_tree.prediction requires enabled: true')
        return {'enabled': False}
    maximum = raw.get('max_per_task', 2)
    horizon = raw.get('horizon', 3)
    stress = raw.get('stress_test_all_pass', True)
    if type(maximum) is not int or not 1 <= maximum <= 5:
        raise ValueError('progressive_tree.prediction.max_per_task must be an integer from 1 to 5')
    if type(horizon) is not int or horizon < 1:
        raise ValueError('progressive_tree.prediction.horizon must be an integer >= 1')
    if type(stress) is not bool:
        raise ValueError('progressive_tree.prediction.stress_test_all_pass must be a boolean')
    return {'enabled': True, 'max_per_task': maximum, 'horizon': horizon, 'stress_test_all_pass': stress}


def prediction_options(config):
    """Read prediction settings from a task config. Invalid values still fail closed."""
    block = config.get('progressive_tree') if isinstance(config, dict) else None
    if not isinstance(block, dict) or 'prediction' not in block:
        return {'enabled': False}
    return _prediction_block(block.get('prediction'))


def load_configured_tree(config):
    options = settings(config)
    if not options['enabled']:
        raise ValueError('progressive_tree is not enabled')
    path = Path(options['tree'])
    if not path.is_absolute():
        path = ROOT / path
    tree = load_tree(path)
    if options['allocation'] == 'dual_tree':
        from rsi.skills.dual_tree import scoped_tree
        return scoped_tree(tree, 'specific')
    return tree


def load_tree(path):
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    return validate_tree(data, source=str(path.resolve()))


def validate_tree(data, source=''):
    if not isinstance(data, dict) or set(data) != {'schema', 'id', 'root', 'nodes'}:
        raise ValueError('Skill tree must contain schema, id, root and nodes')
    if data.get('schema') != 1 or not _ID.fullmatch(str(data.get('id') or '')):
        raise ValueError('Skill tree schema must be 1 and id must be a stable token')
    nodes_in = data.get('nodes')
    root = data.get('root')
    if not isinstance(nodes_in, dict) or not nodes_in or not isinstance(root, str):
        raise ValueError('Skill tree needs a root and a node map')
    if any(not _ID.fullmatch(key) for key in nodes_in):
        raise ValueError('Skill tree node ids must be stable tokens')
    nodes = {key: _node(key, value) for key, value in nodes_in.items()}
    if root not in nodes or nodes[root].level != 0:
        raise ValueError('Skill tree root must be a level-0 contract')
    incoming = {key: 0 for key in nodes}
    for node in nodes.values():
        for child_id in node.children:
            if child_id not in nodes:
                raise ValueError(f'{node.id} names an unknown child {child_id}')
            incoming[child_id] += 1
            child = nodes[child_id]
            direct_leaf = node.level == 0 and child.level == 2 and child.kind == 'skill'
            if not direct_leaf and child.level != node.level + 1:
                raise ValueError(f'{child_id} must be one level below {node.id}')
        if node.kind == 'route':
            for child_id in node.children:
                if nodes[child_id].kind != 'skill':
                    raise ValueError(f'{node.id} route child {child_id} must be a skill')
            for ref_id in node.see_also:
                if ref_id not in nodes or nodes[ref_id].kind != 'skill':
                    raise ValueError(f'{node.id} see_also {ref_id} must name a skill node')
                if ref_id in node.children:
                    raise ValueError(f'{node.id} see_also {ref_id} duplicates a direct child')
        if node.kind == 'check':
            if node.outcomes:
                if any((node.counter_command, node.query_command, node.count_increased, node.count_unchanged)):
                    raise ValueError(f'{node.id} mixes a counter probe with observation outcomes')
                mapped = [item[1] for item in node.outcomes]
                if mapped != list(node.children) or len(set(mapped)) < 2:
                    raise ValueError(f'{node.id} needs a distinct skill child for each observation')
                for target in mapped:
                    if nodes[target].kind != 'skill':
                        raise ValueError(f'{node.id} branch {target} must be its own skill child')
            else:
                for target in (node.count_increased, node.count_unchanged):
                    if target not in node.children or nodes[target].kind != 'skill':
                        raise ValueError(f'{node.id} branch {target} must be its own skill child')
                if node.count_increased == node.count_unchanged:
                    raise ValueError(f'{node.id} needs two different branches')
    if any(count != (0 if key == root else 1) for key, count in incoming.items()):
        raise ValueError('Every non-root node needs exactly one parent, and the root needs none')
    seen = set()

    def walk(node_id, stack):
        if node_id in stack:
            raise ValueError(f'Cycle at {node_id}')
        seen.add(node_id)
        for child_id in nodes[node_id].children:
            walk(child_id, stack | {node_id})

    walk(root, frozenset())
    if seen != set(nodes):
        raise ValueError('Skill tree has nodes unreachable from the root')
    return SkillTree(data['id'], root, nodes, source)


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be non-empty text')
    return value.strip('\n')


def _exclusions(node_id, value):
    if not isinstance(value, list) or not value:
        raise ValueError(f'{node_id} exclusions must be a non-empty list of strings')
    found = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or '\n' in item or '\r' in item:
            raise ValueError(f'{node_id} exclusions must be non-empty single-line strings')
        text = item.strip()
        if text in found:
            raise ValueError(f'{node_id} exclusions must be unique')
        found.append(text)
    return tuple(found)


def _plain_data(value, label):
    if isinstance(value, dict):
        if any(type(key) is not str or not key.strip() for key in value):
            raise ValueError(f'{label} keys must be strings')
        return {key: _plain_data(item, label) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_data(item, label) for item in value]
    if isinstance(value, str) or type(value) is int or type(value) is float or type(value) is bool or value is None:
        return value
    raise ValueError(f'{label} must be plain data')


def _metadata(node_id, label, value):
    if not isinstance(value, dict):
        raise ValueError(f'{node_id} {label} must be a mapping')
    return _plain_data(value, f'{node_id} {label}')


_SAFE_PYTHON = {'python', 'python3'}
_SAFE_PYTHON_FLAGS = {'-B', '-I', '-s', '-E'}
_SHELL_META = set('\n\r;&|<>`$\\#')


def _normalize_command(command):
    """Collapse unquoted whitespace. Quoted arguments keep their own contents."""
    if not isinstance(command, str):
        return ''
    text = command.strip()
    parts = []
    current = []
    quote = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            current.append(char)
            if quote == '"' and char == '\\' and index + 1 < len(text):
                current.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in '\'"':
            quote = char
            current.append(char)
            index += 1
            continue
        if char.isspace():
            if current:
                parts.append(''.join(current))
                current = []
            index += 1
            continue
        current.append(char)
        index += 1
    if current:
        parts.append(''.join(current))
    return ' '.join(parts)


def _same_command(left, right):
    normalized = _normalize_command(left)
    return bool(normalized) and normalized == _normalize_command(right)


def _unquoted_shell_meta(command):
    quote = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote:
            if quote == '"' and char == '\\' and index + 1 < len(command):
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in '\'"':
            quote = char
            index += 1
            continue
        if char in _SHELL_META:
            return True
        index += 1
    return quote is not None


def _read_only_script(path):
    if not isinstance(path, str) or not path.endswith('.py') or path.startswith(('/', '\\')):
        return False
    parts = path.split('/')
    if any(part in ('', '.', '..') for part in parts):
        return False
    return all(re.fullmatch(r'[A-Za-z0-9._-]+', part) for part in parts)


def _read_only_check_command(node_id, command):
    """One token, or one python -c / script command with no shell composition."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f'{node_id} check_command must be non-empty')
    text = command.strip()
    if _COMMAND.fullmatch(text):
        return text
    if _unquoted_shell_meta(text):
        raise ValueError(f'{node_id} check_command must be a single token or one read-only python command')
    try:
        argv = shlex.split(text, posix=True)
    except ValueError as exc:
        raise ValueError(f'{node_id} check_command must be a single token or one read-only python command') from exc
    if len(argv) < 2 or argv[0] not in _SAFE_PYTHON:
        raise ValueError(f'{node_id} check_command must be a single token or one read-only python command')
    index = 1
    while index < len(argv) and argv[index] in _SAFE_PYTHON_FLAGS:
        index += 1
    if index < len(argv) and argv[index] == '-c' and index + 2 == len(argv) and argv[index + 1].strip():
        return text
    if index + 1 == len(argv) and _read_only_script(argv[index]):
        return text
    raise ValueError(f'{node_id} check_command must be a single token or one read-only python command')


def _node(node_id, value):
    if not isinstance(value, dict):
        raise ValueError(f'{node_id} must be a mapping')
    level = value.get('level')
    kind = value.get('kind')
    if type(level) is not int or level not in _KINDS or kind not in _KINDS[level]:
        raise ValueError(f'{node_id} kind must match level 0 contract, 1 check/route or 2 skill')
    title = _text(value.get('title'), f'{node_id} title')
    summary = _text(value.get('summary'), f'{node_id} summary')
    if level == 2:
        required = {'level', 'kind', 'title', 'summary', 'premise', 'operation', 'verification'}
        optional = {'exclusions', 'provenance', 'calibration'}
        if not required <= set(value) <= required | optional:
            raise ValueError(f'{node_id} skill must contain only premise, operation and verification')
        exclusions = _exclusions(node_id, value['exclusions']) if 'exclusions' in value else ()
        provenance = _metadata(node_id, 'provenance', value['provenance']) if 'provenance' in value else {}
        calibration = _metadata(node_id, 'calibration', value['calibration']) if 'calibration' in value else {}
        return TreeNode(node_id, level, 'skill', title, summary,
                        premise=_text(value.get('premise'), f'{node_id} premise'),
                        operation=_text(value.get('operation'), f'{node_id} operation'),
                        verification=_text(value.get('verification'), f'{node_id} verification'),
                        exclusions=exclusions, provenance=provenance, calibration=calibration)
    children = value.get('children')
    if (not isinstance(children, list) or not children or len(set(children)) != len(children)
            or any(not isinstance(child, str) or not _ID.fullmatch(child) for child in children)):
        raise ValueError(f'{node_id} needs a list of unique child ids')
    body = _text(value.get('body'), f'{node_id} body')
    if level == 0:
        if set(value) != {'level', 'kind', 'title', 'summary', 'body', 'children'}:
            raise ValueError(f'{node_id} contract has unknown fields')
        return TreeNode(node_id, 0, 'contract', title, summary, body=body, children=tuple(children))
    if kind == 'route':
        required = {'level', 'kind', 'title', 'summary', 'body', 'children'}
        optional = {'see_also'}
        if not required <= set(value) <= required | optional:
            raise ValueError(f'{node_id} route has unsupported fields')
        see_also = ()
        if 'see_also' in value:
            raw_see = value.get('see_also')
            if (not isinstance(raw_see, list) or not raw_see or len(set(raw_see)) != len(raw_see)
                    or any(not isinstance(ref, str) or not _ID.fullmatch(ref) for ref in raw_see)):
                raise ValueError(f'{node_id} see_also must be a list of unique node ids')
            if set(raw_see) & set(children):
                raise ValueError(f'{node_id} see_also cannot overlap direct children')
            see_also = tuple(raw_see)
        return TreeNode(node_id, 1, 'route', title, summary, body=body, children=tuple(children),
                        role='route', see_also=see_also)
    role = value.get('node_role', 'mechanism_check')
    if role not in _CHECK_ROLES:
        raise ValueError(f'{node_id} node_role must be infra_probe or mechanism_check')
    keys = set(value) - {'node_role'}
    legacy = {'level', 'kind', 'title', 'summary', 'body', 'children',
              'counter_command', 'query_command', 'count_increased', 'count_unchanged'}
    general = {'level', 'kind', 'title', 'summary', 'body', 'children', 'check_command', 'outcomes'}
    if keys == legacy:
        counter = value.get('counter_command')
        query = value.get('query_command')
        if any(not isinstance(item, str) or not _COMMAND.fullmatch(item) for item in (counter, query)):
            raise ValueError(f'{node_id} commands must be single tokens')
        increased, unchanged = value.get('count_increased'), value.get('count_unchanged')
        if any(not isinstance(item, str) or not _ID.fullmatch(item) for item in (increased, unchanged)):
            raise ValueError(f'{node_id} branches must be node ids')
        return TreeNode(node_id, 1, 'check', title, summary, body=body, children=tuple(children),
                        counter_command=counter, query_command=query,
                        count_increased=increased, count_unchanged=unchanged, role=role)
    if keys != general:
        raise ValueError(f'{node_id} check fields are incomplete')
    command = _read_only_check_command(node_id, value.get('check_command'))
    raw_outcomes = value.get('outcomes')
    if not isinstance(raw_outcomes, list) or len(raw_outcomes) < 2:
        raise ValueError(f'{node_id} needs at least two observation outcomes')
    parsed = []
    seen_observations = set()
    seen_children = set()
    for item in raw_outcomes:
        if not isinstance(item, dict) or set(item) != {'observation', 'child', 'match'}:
            raise ValueError(f'{node_id} outcomes must map an observation to a child')
        observation, child, match = item.get('observation'), item.get('child'), item.get('match')
        if not isinstance(observation, str) or not _COMMAND.fullmatch(observation):
            raise ValueError(f'{node_id} observation names must be single tokens')
        if not isinstance(child, str) or not _ID.fullmatch(child):
            raise ValueError(f'{node_id} outcome children must be node ids')
        if not isinstance(match, str) or not match.strip():
            raise ValueError(f'{node_id} outcomes need a match pattern')
        try:
            re.compile(match)
        except re.error as exc:
            raise ValueError(f'{node_id} match pattern is invalid') from exc
        if observation in seen_observations or child in seen_children:
            raise ValueError(f'{node_id} observations and children must be unique')
        seen_observations.add(observation)
        seen_children.add(child)
        parsed.append((observation, child, match))
    if list(children) != [child for _observation, child, _match in parsed]:
        raise ValueError(f'{node_id} children must follow its observation outcomes')
    return TreeNode(node_id, 1, 'check', title, summary, body=body, children=tuple(children),
                    check_command=command, outcomes=tuple(parsed), role=role)


def _indented(text):
    return '\n'.join('  ' + line if line else '  ' for line in text.splitlines())


def _safe_child_cue(child):
    """Short non-leaking trigger cue for rich navigation rows (Corpus2Skill-style)."""
    if child.kind == 'route':
        return ' '.join(child.summary.split())[:180]
    if child.kind == 'skill':
        cue = (child.provenance or {}).get('trigger_cue')
        if isinstance(cue, str):
            text = ' '.join(cue.split()).strip()[:180]
            if text and 'NODE_BODY' not in text and text not in child.operation:
                return text
    return ''


_TOPIC_STOP = frozenset("""
    the this that with when where which without from into after before then while using
    use fix check checks guard handle handling avoid ensure instead against across through
    should must always never only both same every each other current existing first
    return returns value values code paths path file files tests test error errors
    add remove change changes run verify preserve rather than direct specific behavior
    for and not are all has have can its via one more new skill node body node_body
    true false none python
""".split())


def _route_topics(tree, route):
    """Round-robin over public labels so one verbose child cannot fill the directory."""
    candidates = []
    for key in route.children:
        leaf = tree.nodes[key]
        label = f'{leaf.title} {_safe_child_cue(leaf)}'
        tokens = re.findall(r'(?<![\w-])[A-Za-z_][A-Za-z0-9_-]{2,}(?![\w-])', label)
        ranked = {}
        for token in tokens:
            lower = token.lower()
            if lower in _TOPIC_STOP or len(token) > 40 or not re.search('[a-zA-Z]', token):
                continue
            if lower.startswith(('l2-', 'l1-', 'l0-')):
                continue
            identifier = '_' in token.strip('_') or token.startswith('_') and not token.startswith('__')
            module = f'.{token}.' in label or f'/{token}/' in label or f'`{token}`' in label
            code = '_' in token or '-' in token or any(c.isupper() for c in token[1:])
            rank = 0 if identifier else 1 if module else 2 if code else 3
            ranked.setdefault(lower, (rank, token))
        candidates.append([word for _, word in sorted(ranked.values(), key=lambda pair: pair[0])])
    tags = {}
    while len(tags) < 6:
        before = len(tags)
        for words in candidates:
            word = next((w for w in words if w.lower() not in tags), None)
            if word:
                tags[word.lower()] = word
            if len(tags) == 6:
                break
        if len(tags) == before:
            break
    return ', '.join(tags.values())


def _directory_row(tree, child, *, compact=False, route_summary=False):
    row = f'child: {child.id} | {child.title}'
    cue = _safe_child_cue(child) if not compact or (route_summary and child.kind == 'route') else ''
    if cue:
        row += f' — {cue}'
    if child.kind == 'route':
        tags = '' if route_summary else _route_topics(tree, child)
        count = len(child.children)
        unit = 'leaf' if count == 1 else 'leaves'
        suffix = f': {tags}' if tags else ''
        row += f' [{count} {unit}{suffix}]'
    return row


def _primary_parent_id(tree, target_id):
    for parent in tree.nodes.values():
        if target_id in parent.children:
            return parent.id
    return tree.root


def render_node(tree, node_id):
    """Current node only. Children list id, title and optional non-leaking cue, never leaf bodies."""
    node = tree.nodes[node_id]
    lines = [f'node: {node.id}', f'level: {node.level}', f'kind: {node.kind}',
             f'title: {node.title}', f'summary: {node.summary}']
    if node.kind == 'skill':
        lines.extend(['premise: ' + node.premise, 'operation: |', _indented(node.operation),
                      'verification: |', _indented(node.verification)])
        for item in node.exclusions:
            lines.append(f'exclusion: {item}')
        if node.provenance:
            lines.append('provenance: ' + json.dumps(node.provenance, ensure_ascii=False, sort_keys=True))
        if node.calibration:
            lines.append('calibration: ' + json.dumps(node.calibration, ensure_ascii=False, sort_keys=True))
    else:
        lines.extend(['body: |', _indented(node.body)])
        if node.kind == 'check':
            if node.outcomes:
                lines.append(f'check_command: {node.check_command}')
                for observation, child_id, _match in node.outcomes:
                    lines.append(f'outcome: {observation} -> {child_id}')
            else:
                lines.extend([f'counter_command: {node.counter_command}',
                              f'query_command: {node.query_command}',
                              f'count_increased: {node.count_increased}',
                              f'count_unchanged: {node.count_unchanged}'])
        lines.extend(_directory_row(tree, tree.nodes[key]) for key in node.children)
        if node.kind == 'route' and node.see_also:
            for ref_id in node.see_also:
                ref = tree.nodes[ref_id]
                primary = _primary_parent_id(tree, ref_id)
                cue = _safe_child_cue(ref)
                suffix = f' — {cue}' if cue else ''
                lines.append(f'see_also: {ref.id} | {ref.title}{suffix} (primary: {primary})')
    return '\n'.join(lines) + '\n'


def initial_context(tree, *, route_summary=False):
    """Show L0 children and route topics without opening nodes or mutating the tree."""
    root = tree.nodes[tree.root]
    directory = '\n'.join(_directory_row(tree, tree.nodes[key], compact=True, route_summary=route_summary)
                          for key in root.children)
    # Older seed snapshots asked for a redundant show before the first edit.
    summary = root.summary.replace('先运行 rsi-tree show 查看', '先查看下方目录列出的')
    return (
        '## Skill toolkit (progressive tree)\n'
        'Leaf text is not included in this initial context. Read the tree while solving. '
        'Each route keeps its own position.\n'
        f'Tree: {tree.id}\n'
        f'Upper summary ({root.id} / {root.title}): {summary}\n'
        f'L0 directory (direct children only; route tags are hints):\n{directory}\n'
        'Navigation is one shell command per action:\n'
        '- rsi-tree show — read the current node. Children are listed by id and title, sometimes with a short cue.\n'
        '- rsi-tree expand <child-id> — open one direct child and read that node.\n'
        '- rsi-tree back — return to the parent node.\n'
        '- rsi-tree other — record an open edge outside the listed children. '
        'Unopened leaf text stays hidden.\n'
        'If an observation is inconclusive, stay with rsi-tree show, or switch branch with '
        'rsi-tree back and then expand. Do not treat an unopened leaf as known.\n'
    )


_ALLOCATIONS = ('shared', 'complementary', 'complementary_synth', 'tree_planned', 'dual_tree')
_PLANNED_ROLES = ('planned_0', 'planned_1', 'planned_2', 'planned_3', 'free')
_ROLE_ORDER = ('primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry', 'open_root')
_SYNTH_ROLE_ORDER = (
    'primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry', 'cross_route_synthesizer',
)
_ROLE_SWITCH = (
    '先确立首个检查，以及哪一种观察会让你放弃当前解释并换枝'
    '（rsi-tree back / rsi-tree other）。证据充分时可以自然收敛。'
)
_ROLE_TEXT = {
    'primary_input': _ROLE_SWITCH + '角色 primary_input：沿当前最有依据的契约深入，优先检查输入或参数解析端。',
    'primary_output': _ROLE_SWITCH + '角色 primary_output：沿当前最有依据的契约深入，优先检查输出、返回与异常端。',
    'competing_sibling': _ROLE_SWITCH + '角色 competing_sibling：优先检验最容易混淆的竞争或兄弟解释；证据推翻时用 rsi-tree back 换枝。',
    'adjacent_entry': _ROLE_SWITCH + '角色 adjacent_entry：在同一契约下优先检查另一个调用入口或相邻代码路径。',
    'open_root': _ROLE_SWITCH + '角色 open_root：仅依赖上层摘要与 rsi-tree other（L0-OTHER / L1-OTHER），优先探索树外或新机制解释。',
    'cross_route_synthesizer': (
        _ROLE_SWITCH
        + '角色 cross_route_synthesizer：你将在独立容器中求解，并可参考下方前 4 路的公开探索摘要'
        + '（Peer Digest，不含任何隐藏评测分数）。禁止少数服从多数或直接照搬某一路：'
        + '优先对比前 4 路的方案分歧、综合各自互补的正确洞察、质疑它们的共同盲区，'
        + '并主动补跑前 4 路未覆盖的相邻回归测试与边界检查。'
    ),
}


def configured_allocation(config):
    """Missing or unrecognized allocation stays on the shared prompt."""
    block = config.get('progressive_tree') or {}
    if not isinstance(block, dict):
        return 'shared'
    value = block.get('allocation', 'shared')
    if value not in _ALLOCATIONS:
        return 'shared'
    return value


def assigned_role(config, index):
    """Complementary roles exist only for the five routes of one training group."""
    allocation = configured_allocation(config)
    if allocation in ('tree_planned', 'dual_tree'):
        if config.get('rollouts') != 5 or type(index) is not int or not 0 <= index < 5:
            raise ValueError('Planned exploration requires exactly five rollouts')
        return _PLANNED_ROLES[index]
    if allocation not in ('complementary', 'complementary_synth') or config.get('rollouts') != 5:
        return None
    order = _SYNTH_ROLE_ORDER if allocation == 'complementary_synth' else _ROLE_ORDER
    if type(index) is not int or not 0 <= index < len(order):
        return None
    return order[index]


def _digest_diff_files(patch):
    found = []
    for line in (patch or '').splitlines():
        if line.startswith('+++ b/'):
            path = line[6:].strip()
            if path and path != '/dev/null' and path not in found:
                found.append(path)
    return found


def build_peer_digest(peer_results, *, max_chars=5200):
    """Build a compact, zero-oracle-leakage digest of Phase-1 peer rollouts for the synthesizer route."""
    ordered = sorted((peer_results or []), key=lambda item: int(item.get('rollout', 0)))
    if not ordered:
        return ''
    file_counts = {}
    nonempty = 0
    for item in ordered:
        patch = str(item.get('artifact') or '')
        if patch.strip():
            nonempty += 1
        for path in _digest_diff_files(patch):
            file_counts[path] = file_counts.get(path, 0) + 1
    shared_str = ', '.join(
        f'{path} ({cnt}/{len(ordered)})'
        for path, cnt in sorted(file_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ) or 'none'
    lines = [
        f'Peer routes observed: {len(ordered)} (non-empty patches: {nonempty}/{len(ordered)})',
        f'Shared modified files: {shared_str}',
        'Reminder: Peer results have NOT been graded by hidden tests. Cross-check assumptions and run nearby regression tests yourself.',
        '',
    ]
    per_peer_budget = max(600, (max_chars - 500) // max(1, len(ordered)))
    for item in ordered:
        rid = item.get('rollout')
        pt = item.get('progressive_tree') or {}
        role = pt.get('role') or 'unknown'
        status = item.get('status') or 'unknown'
        patch = str(item.get('artifact') or '')
        files = _digest_diff_files(patch)
        events = item.get('tree_navigation') or []
        expanded = []
        env_cmds = []
        for ev in events:
            cmd = str(ev.get('command') or '').strip()
            if not cmd:
                continue
            if cmd.startswith('rsi-tree expand '):
                node = cmd.split()[-1]
                if node not in expanded:
                    expanded.append(node)
            elif not cmd.startswith('rsi-tree'):
                out = ' '.join(str(ev.get('output') or '').split())
                env_cmds.append((cmd[:140], out[-180:]))
        card = [
            f'### Peer rollout-{rid} (role={role}, status={status})',
            f'- Modified files: {", ".join(files[:6]) if files else "(none / empty patch)"}',
        ]
        if expanded:
            card.append(f'- Expanded tree nodes: {", ".join(expanded[:6])}')
        if env_cmds:
            card.append('- Recent local commands & observations:')
            for cmd, out_tail in env_cmds[-3:]:
                snippet = f' -> {out_tail}' if out_tail else ''
                card.append(f'  - `{cmd}`{snippet}')
        if patch.strip():
            preview_limit = max(180, per_peer_budget - len('\n'.join(card)) - 60)
            card.append('- Patch excerpt:')
            card.append('```diff')
            card.append(patch.strip()[:preview_limit])
            card.append('```')
        block = '\n'.join(card)[:per_peer_budget]
        lines.append(block)
        lines.append('')
    return '\n'.join(lines).strip()[:max_chars]


SYNTH_H0_SYSTEM_PROMPT = """You are a senior software-engineering diagnostician running an UNSUPERVISED cross-route synthesis BEFORE final evaluation.
You are given a software engineering task and public observations (diffs, local commands, and local test outputs — NO hidden grades) from 4 independent exploratory peer routes (rollout-0..3).

Synthesize ONE concise, falsifiable working mechanism hypothesis H0 to guide an isolated 5th synthesizer route (rollout-4).

RULES:
1. Never assume a peer is right just because it submitted or because multiple peers agree — inspect discrepancies, empty-patch stalls, and local test errors.
2. Focus on actionable engineering insight: shared root cause, peer pitfalls to avoid, concrete invariant/fix plan, guardrails against regression, and a fast local verification command.
3. Keep every field concise and grounded strictly in the provided task prompt and peer observations.
4. Return ONLY a valid JSON object with keys:
   - `hypothesis_title`: short descriptive title
   - `shared_findings`: list of 1-4 concise strings (confirmed observations across peers)
   - `peer_pitfalls`: list of 1-4 concise strings (stalls, blind spots, or contradictions observed in peers)
   - `suspected_root_cause`: 1-3 sentences explaining the most likely root cause
   - `working_mechanism_h0`: object with string keys `trigger_conditions`, `invariant_behavior`, `check`, `action_plan`, `guardrails`
   - `recommended_verify_cmd`: single concise local verification command string (or empty string if none observed)
   - `target_files`: list of up to 6 repository file paths worth inspecting/editing
"""


def _coerce_h0_list(value, *, limit=4, item_chars=240):
    if isinstance(value, str):
        items = [value] if value.strip() else []
    elif isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        items = []
    out = []
    for item in items:
        clean = ' '.join(item.split())[:item_chars]
        if clean and clean not in out:
            out.append(clean)
        if len(out) >= limit:
            break
    return out


def _parse_json_object(raw):
    text = (raw or '').strip()
    fence = re.search(r'```(?:json)?\s*\n(.*?)```', text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find('{')
    if start < 0:
        raise ValueError(f'No JSON object found in H0 reply: {text[:160]!r}')
    obj, _ = json.JSONDecoder().raw_decode(text, start)
    if not isinstance(obj, dict):
        raise ValueError(f'Expected JSON object for H0, got {type(obj).__name__}')
    return obj


def _normalize_h0_payload(raw):
    if not isinstance(raw, dict):
        raise ValueError('H0 payload must be a JSON object')
    title = ' '.join(str(raw.get('hypothesis_title') or '').split())[:160]
    root_cause = ' '.join(str(raw.get('suspected_root_cause') or '').split())[:600]
    mech_raw = raw.get('working_mechanism_h0')
    if not isinstance(mech_raw, dict):
        mech_raw = {}
    mech = {
        'trigger_conditions': ' '.join(str(mech_raw.get('trigger_conditions') or '').split())[:360],
        'invariant_behavior': ' '.join(str(mech_raw.get('invariant_behavior') or '').split())[:420],
        'check': ' '.join(str(mech_raw.get('check') or '').split())[:360],
        'action_plan': ' '.join(str(mech_raw.get('action_plan') or '').split())[:520],
        'guardrails': ' '.join(str(mech_raw.get('guardrails') or '').split())[:360],
    }
    if not (root_cause or mech['action_plan'] or mech['invariant_behavior']):
        raise ValueError('H0 payload lacks root cause and actionable mechanism')
    return {
        'hypothesis_title': title or 'Cross-Route Working Hypothesis H0',
        'shared_findings': _coerce_h0_list(raw.get('shared_findings'), limit=4, item_chars=240),
        'peer_pitfalls': _coerce_h0_list(raw.get('peer_pitfalls'), limit=4, item_chars=240),
        'suspected_root_cause': root_cause,
        'working_mechanism_h0': mech,
        'recommended_verify_cmd': ' '.join(str(raw.get('recommended_verify_cmd') or '').split())[:240],
        'target_files': _coerce_h0_list(raw.get('target_files'), limit=6, item_chars=180),
    }


def render_synth_h0(h0, *, max_chars=2600):
    """Render a normalized unsupervised H0 hypothesis as compact markdown for rollout-4."""
    if not isinstance(h0, dict):
        return ''
    mech = h0.get('working_mechanism_h0') or {}
    lines = [
        f"### {h0.get('hypothesis_title') or 'Cross-Route Working Hypothesis H0'}",
        'Note: Unsupervised working hypothesis synthesized from rollout-0..3 (NO hidden grades). Verify every claim locally before committing.',
    ]
    if h0.get('suspected_root_cause'):
        lines.append(f"- **Suspected root cause**: {h0['suspected_root_cause']}")
    if h0.get('target_files'):
        lines.append(f"- **Target files**: {', '.join(h0['target_files'])}")
    if h0.get('shared_findings'):
        lines.append('- **Shared findings**:')
        for item in h0['shared_findings']:
            lines.append(f'  - {item}')
    if h0.get('peer_pitfalls'):
        lines.append('- **Peer pitfalls to avoid**:')
        for item in h0['peer_pitfalls']:
            lines.append(f'  - {item}')
    if mech.get('trigger_conditions'):
        lines.append(f"- **Trigger**: {mech['trigger_conditions']}")
    if mech.get('invariant_behavior'):
        lines.append(f"- **Invariant**: {mech['invariant_behavior']}")
    if mech.get('action_plan'):
        lines.append(f"- **Action plan**: {mech['action_plan']}")
    if mech.get('check'):
        lines.append(f"- **Local check**: {mech['check']}")
    if mech.get('guardrails'):
        lines.append(f"- **Guardrails**: {mech['guardrails']}")
    if h0.get('recommended_verify_cmd'):
        lines.append(f"- **Recommended verify command**: `{h0['recommended_verify_cmd']}`")
    return '\n'.join(lines).strip()[:max_chars]


PEER_CRITIQUE_SYSTEM_PROMPT = """You are a strict, independent zero-ground-truth software engineering code auditor.
You are auditing ONE candidate solver rollout against the task specification using ONLY visible runtime evidence
(the task prompt, this rollout's git patch diff, and its local shell/test outputs). You have NO hidden evaluation
tests or ground-truth scores.

Your audit will be passed directly to an independent 5th solver route (rollout-4) along with the other 3 routes'
independent audits so rollout-4 can synthesize, fix defects, or investigate shared blind spots.

CRITICAL AUDIT RULES:
1. NEVER assume a rollout is correct just because it finished with `Submitted` or because pre-existing local pytest
   tests passed. Pre-existing tests often DO NOT test the new milestone requirement or its edge cases.
2. Check EVERY requirement in the task prompt line-by-line against the actual patch diff.
3. Explicitly hunt for:
   - Subtle logic bugs or sentinel/None/type edge cases (e.g., missing key vs explicit sentinel value in a dict).
   - Missing sibling call sites or second functions in the repository that share the same pattern/bug.
   - Missing or weak regression tests (e.g., passing old tests without actually exercising the new behavior).
   - Accidental breaking changes to adjacent public behavior or signatures.
4. Keep every item concrete, concise, and grounded strictly in the provided evidence (cite exact file paths,
   class/method names, and concrete edge-case inputs).
5. Return ONLY a valid JSON object with keys:
   - `verdict`: `"likely_pass"` | `"partial_or_risky"` | `"likely_fail"`
   - `confidence`: `"high"` | `"medium"` | `"low"`
   - `local_test_verified`: boolean (true ONLY if visible local output proves the changed behavior was directly tested and passed)
   - `summary`: 1-2 sentence audit summary of what this rollout actually changed and whether it meets the spec
   - `strengths`: list of 1-3 concise strings (what this rollout got right)
   - `defects`: list of 0-4 concise strings (concrete bugs, missed requirements, or regressions in this patch)
   - `untested_edge_cases`: list of 1-3 concise strings (concrete boundary inputs/states NOT proven by local tests)
   - `unexplored_call_sites`: list of 0-3 concise strings (other files/functions/callers in this subsystem that should be checked)
   - `recommended_check`: single concise local pytest or python verification command to validate or falsify this rollout
"""


def _normalize_peer_critique(raw, rollout_id, *, role=None, status=None, modified_files=None, patch_nonempty=True):
    if not isinstance(raw, dict):
        raise ValueError('Peer critique payload must be a JSON object')
    verdict = str(raw.get('verdict') or '').strip().lower()
    if verdict not in ('likely_pass', 'partial_or_risky', 'likely_fail'):
        verdict = 'partial_or_risky'
    confidence = str(raw.get('confidence') or '').strip().lower()
    if confidence not in ('high', 'medium', 'low'):
        confidence = 'low'
    ltv = bool(raw.get('local_test_verified'))
    summary = ' '.join(str(raw.get('summary') or '').split())[:320]
    strengths = _coerce_h0_list(raw.get('strengths'), limit=3, item_chars=200)
    defects = _coerce_h0_list(raw.get('defects'), limit=4, item_chars=220)
    edge_cases = _coerce_h0_list(raw.get('untested_edge_cases'), limit=3, item_chars=220)
    call_sites = _coerce_h0_list(raw.get('unexplored_call_sites'), limit=3, item_chars=200)
    rec_check = ' '.join(str(raw.get('recommended_check') or '').split())[:220]
    if not patch_nonempty:
        verdict = 'likely_fail'
        ltv = False
        confidence = 'high'
        if not defects:
            defects = ['Empty patch: no code changes produced.']
        if not summary:
            summary = 'Empty patch; rollout produced no repository edits.'
    if not summary:
        summary = f'Rollout-{rollout_id} audited as {verdict}.'
    return {
        'rollout': int(rollout_id),
        'role': role,
        'status': status,
        'modified_files': list(modified_files or [])[:8],
        'verdict': verdict,
        'confidence': confidence,
        'local_test_verified': ltv,
        'summary': summary,
        'strengths': strengths,
        'defects': defects,
        'untested_edge_cases': edge_cases,
        'unexplored_call_sites': call_sites,
        'recommended_check': rec_check,
    }


def render_peer_critiques(critiques, *, max_chars=4800):
    """Render independent per-route Judge critiques as structured markdown for rollout-4."""
    if not critiques:
        return ''
    lines = [
        '### Independent Per-Route Judge Critiques (rollout-0..3)',
        'Each peer below was audited independently by the judge model from visible diffs & local tests ONLY (NO hidden grades).',
        'Synthesis instruction for rollout-4: Compare all 4 audits + the Peer Digest below. Do NOT blindly copy a majority.',
        '- If a peer is close but has concrete `Defects` or `Untested edge cases`, verify and fix those exact gaps.',
        '- If multiple peers converged on the same file/fix yet share `Untested edge cases` or `Unexplored call sites`, investigate those blind spots first before editing.',
    ]
    per_card_budget = max(450, (max_chars - 520) // max(1, len(critiques)))
    for card in sorted(critiques, key=lambda c: int(c.get('rollout', 0))):
        rid = card.get('rollout')
        files = ', '.join(card.get('modified_files') or []) or 'none'
        header = (
            f"\n#### Rollout-{rid} ({card.get('role') or 'peer'}, status={card.get('status')}, "
            f"verdict={card.get('verdict')}, conf={card.get('confidence')}, "
            f"local_verified={card.get('local_test_verified')})"
        )
        block = [header, f"- **Files**: {files}", f"- **Audit**: {card.get('summary') or ''}"]
        if card.get('strengths'):
            block.append('- **Strengths**: ' + '; '.join(card['strengths']))
        if card.get('defects'):
            block.append('- **Defects / Risks**: ' + '; '.join(card['defects']))
        if card.get('untested_edge_cases'):
            block.append('- **Untested edge cases**: ' + '; '.join(card['untested_edge_cases']))
        if card.get('unexplored_call_sites'):
            block.append('- **Unexplored call sites**: ' + '; '.join(card['unexplored_call_sites']))
        if card.get('recommended_check'):
            block.append(f"- **Suggested check**: `{card['recommended_check']}`")
        card_text = '\n'.join(block)
        if len(card_text) > per_card_budget:
            card_text = card_text[:per_card_budget - 3].rstrip() + '...'
        lines.append(card_text)
    return '\n'.join(lines).strip()[:max_chars]


def _critique_peers_individually(task, ordered, config, options, *, model_factory, folder):
    """Phase 1.5 (judge_critique mode): run independent parallel judge critiques on each peer route."""
    from concurrent.futures import ThreadPoolExecutor
    from rsi.core.model import model_usage
    from rsi.skills.proxy_judge import extract_visible_route_evidence

    model_role = options.get('model') or 'judge'
    model_key = {'judge': 'judge_model', 'editor': 'skill_editor_model', 'solver': 'model'}.get(model_role, 'judge_model')
    base_cfg = config.get(model_key) or config.get('judge_model') or config.get('model') or {}
    call_cfg = {
        **base_cfg,
        'temperature': 0.0,
        'max_tokens': min(int(base_cfg.get('max_tokens') or 4096), 2048),
        'response_format': {'type': 'json_object'},
    }
    critique_dir = folder / 'peer-critiques'
    critique_dir.mkdir(parents=True, exist_ok=True)

    def _audit_one(item):
        rid = int(item.get('rollout', 0))
        patch = str(item.get('artifact') or '')
        role = (item.get('progressive_tree') or {}).get('role')
        status = item.get('status')
        mod_files = _digest_diff_files(patch)[:8]
        ev = extract_visible_route_evidence(item, max_chars=12000)
        payload = {
            'task_id': task.get('id'),
            'task_prompt': str(task.get('prompt') or '')[:4000],
            'rollout': rid,
            'role': role,
            'route_evidence': ev,
        }
        write_json(critique_dir / f'rollout-{rid}.input.json', payload)
        client = None
        try:
            client = model_factory(call_cfg)
            client.stream_log = critique_dir / f'rollout-{rid}.stream.jsonl'
            reply = client.query([
                {'role': 'system', 'content': PEER_CRITIQUE_SYSTEM_PROMPT},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, indent=2)},
            ])
            raw_content = reply.get('content', '') if isinstance(reply, dict) else str(reply)
            card = _normalize_peer_critique(
                _parse_json_object(raw_content), rid,
                role=role, status=status, modified_files=mod_files, patch_nonempty=bool(patch.strip()),
            )
            usage = model_usage(client)
            write_json(critique_dir / f'rollout-{rid}.critique.json', {'status': 'ok', 'critique': card, 'usage': usage})
            return card, usage, None
        except Exception as exc:  # noqa: BLE001
            usage = model_usage(client) if client is not None else {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}
            fallback_card = _normalize_peer_critique(
                {
                    'verdict': 'likely_fail' if not patch.strip() else 'partial_or_risky',
                    'confidence': 'low',
                    'local_test_verified': False,
                    'summary': f'Independent judge critique failed ({type(exc).__name__}); inspect peer digest directly.',
                    'defects': [] if patch.strip() else ['Empty patch: no code changes produced.'],
                    'untested_edge_cases': ['Verify all task requirements and edge cases locally.'],
                },
                rid, role=role, status=status, modified_files=mod_files, patch_nonempty=bool(patch.strip()),
            )
            write_json(
                critique_dir / f'rollout-{rid}.critique.json',
                {'status': 'fallback', 'error': f'{type(exc).__name__}: {exc}', 'critique': fallback_card, 'usage': usage},
            )
            return fallback_card, usage, f'{type(exc).__name__}: {exc}'

    critiques = []
    total_usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0.0}
    errors = {}
    with ThreadPoolExecutor(max_workers=max(1, len(ordered))) as pool:
        for card, u, err in pool.map(_audit_one, ordered):
            critiques.append(card)
            total_usage['calls'] += int(u.get('calls') or 0)
            total_usage['input_tokens'] += int(u.get('input_tokens') or 0)
            total_usage['output_tokens'] += int(u.get('output_tokens') or 0)
            if u.get('cost_usd') is not None:
                total_usage['cost_usd'] += float(u.get('cost_usd') or 0.0)
            if err:
                errors[str(card['rollout'])] = err

    critiques.sort(key=lambda c: int(c.get('rollout', 0)))
    md = render_peer_critiques(critiques, max_chars=options['max_chars'])
    status = 'ok' if len(errors) < len(critiques) else 'fallback'
    record = {
        'schema': 2,
        'mode': 'judge_critique',
        'status': status,
        'supervision_used': False,
        'model_role': model_role,
        'model_name': call_cfg.get('name'),
        'peer_rollouts': [int(item.get('rollout', 0)) for item in ordered],
        'per_route_critiques': critiques,
        'rendered_chars': len(md),
        'usage': total_usage,
    }
    if errors:
        record['errors'] = errors
    write_json(folder / 'synth-h0.json', record)
    write_json(folder / 'synth-h0-usage.json', total_usage)
    (folder / 'synth-h0.md').write_text(md, encoding='utf-8', newline='\n')
    return {
        'status': status,
        'mode': 'judge_critique',
        'h0': None,
        'per_route_critiques': critiques,
        'markdown': md,
        'usage': total_usage,
        'record': record,
    }


def synthesize_peer_h0(task, peer_results, config, *, model_factory, folder, peer_digest=None):
    """Phase 1.5: synthesize H0 or independent per-route Judge critiques from rollout-0..3 before rollout-4."""
    from rsi.core.model import model_usage

    folder = Path(folder)
    options = synth_h0_options(config)
    digest_text = peer_digest if isinstance(peer_digest, str) else build_peer_digest(peer_results)
    empty_usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}
    if not options.get('enabled') or not peer_results:
        return {'status': 'disabled', 'h0': None, 'markdown': '', 'usage': empty_usage}

    ordered = sorted((peer_results or []), key=lambda item: int(item.get('rollout', 0)))
    if options.get('mode') == 'judge_critique':
        return _critique_peers_individually(
            task, ordered, config, options, model_factory=model_factory, folder=folder,
        )

    model_role = options.get('model') or 'solver'
    model_key = {'judge': 'judge_model', 'editor': 'skill_editor_model', 'solver': 'model'}.get(model_role, 'model')
    base_cfg = config.get(model_key) or config.get('model') or {}
    call_cfg = {
        **base_cfg,
        'temperature': 0.0,
        'max_tokens': min(int(base_cfg.get('max_tokens') or 4096), 2048),
        'response_format': {'type': 'json_object'},
    }
    peer_cards = []
    for item in ordered:
        rid = item.get('rollout')
        patch = str(item.get('artifact') or '')
        events = item.get('tree_navigation') or []
        last_cmds = []
        for ev in events:
            cmd = str(ev.get('command') or '').strip()
            if cmd and not cmd.startswith('rsi-tree'):
                out = ' '.join(str(ev.get('output') or '').split())[-220:]
                last_cmds.append({'command': cmd[:160], 'output_tail': out})
        peer_cards.append({
            'rollout': rid,
            'role': (item.get('progressive_tree') or {}).get('role'),
            'status': item.get('status'),
            'modified_files': _digest_diff_files(patch)[:8],
            'patch_chars': len(patch),
            'patch_excerpt': patch.strip()[:1400],
            'recent_local_commands': last_cmds[-4:],
        })
    payload = {
        'task_id': task.get('id'),
        'task_prompt': str(task.get('prompt') or '')[:3500],
        'peer_digest': digest_text[:4500],
        'peer_observations': peer_cards,
    }
    client = None
    try:
        client = model_factory(call_cfg)
        client.stream_log = folder / 'synth-h0.stream.jsonl'
        reply = client.query([
            {'role': 'system', 'content': SYNTH_H0_SYSTEM_PROMPT},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, indent=2)},
        ])
        raw_content = reply.get('content', '') if isinstance(reply, dict) else str(reply)
        h0 = _normalize_h0_payload(_parse_json_object(raw_content))
        md = render_synth_h0(h0, max_chars=options['max_chars'])
        usage = model_usage(client)
        record = {
            'schema': 1,
            'status': 'ok',
            'supervision_used': False,
            'model_role': options.get('model'),
            'model_name': call_cfg.get('name'),
            'peer_rollouts': [int(item.get('rollout', 0)) for item in ordered],
            'h0': h0,
            'rendered_chars': len(md),
            'usage': usage,
        }
        write_json(folder / 'synth-h0.json', record)
        write_json(folder / 'synth-h0-usage.json', usage)
        (folder / 'synth-h0.md').write_text(md, encoding='utf-8', newline='\n')
        return {'status': 'ok', 'h0': h0, 'markdown': md, 'usage': usage, 'record': record}
    except Exception as exc:  # noqa: BLE001
        usage = model_usage(client) if client is not None else empty_usage
        record = {
            'schema': 1,
            'status': 'fallback',
            'supervision_used': False,
            'model_role': options.get('model'),
            'model_name': call_cfg.get('name'),
            'error': f'{type(exc).__name__}: {exc}',
            'usage': usage,
        }
        write_json(folder / 'synth-h0.json', record)
        write_json(folder / 'synth-h0-usage.json', usage)
        return {'status': 'fallback', 'h0': None, 'markdown': '', 'usage': usage, 'record': record}


def rollout_guide(tree, index, config, *, peer_digest=None, synth_h0=None, tree_direction=None, general=None,
                  preloaded=None):
    """Root summary for every route. A complementary group appends one role line (and optional H0 / peer digest)."""
    role = assigned_role(config, index)
    route_summary = (config.get('progressive_tree') or {}).get('route_maintenance', False)
    if configured_allocation(config) == 'dual_tree':
        from rsi.skills.dual_tree import dual_guide, general_for
        guide = dual_guide(tree, general or general_for(config), index, tree_direction,
                           route_summary=route_summary, preloaded=preloaded)
        return guide, 'dual_tree', role
    text = initial_context(tree, route_summary=route_summary) + (
        '\n先查看上方 L0 目录，无需重复执行 rsi-tree show。可直接展开相关子节点，或按需查看更详细的目录。'
        '每条 rsi-tree 命令单独占一个 bash 块，不要与 cd、ls、&&、管道或重定向拼接；回退和展开分两轮执行。\n'
        '历史经验可能来自成功修复或失败后的纠错。根据问题症状、涉及的代码路径和预期行为判断相关性。'
    )
    if role != 'open_root':
        text += (
            '分支可能相关但摘要不足以判断时，用 rsi-tree expand <child-id> 逐层核对适用条件、操作和验证方法。'
            '摘要已足够时可以停在当前层。'
        )
    text += (
        '\n发现新的异常、关键调用路径或边界条件，或同一修复反复失败时，结合新证据重新评估目录。'
        '按需用 rsi-tree show 回看当前节点，或用 rsi-tree back 回到上层。'
        '用当前源码和测试验证经验；不匹配时放弃该建议，自由探索。'
    )
    if configured_allocation(config) == 'tree_planned':
        # Share the tree guide, but never assign the fifth solver a plan or fallback role.
        if role == 'free':
            return text, 'tree_planned', role
        if tree_direction is None:
            direction = _ROLE_TEXT[_ROLE_ORDER[index]]
        else:
            from rsi.skills.tree_planner import render_direction
            direction = render_direction(tree_direction)
        return text + '\n' + direction, 'tree_planned', role
    if role is None:
        return text, configured_allocation(config), None
    guide = text + '\n' + _ROLE_TEXT[role] + '\n'
    if isinstance(synth_h0, str) and synth_h0.strip():
        heading = (
            '## Independent Per-Route Judge Critiques (Zero-GT Visible Evidence Only — Synthesize & Verify Locally)\n'
            if synth_h0.lstrip().startswith('### Independent Per-Route Judge Critiques')
            else '## Working Mechanism Hypothesis H0 (Unsupervised Cross-Route Diagnosis — Verify Locally)\n'
        )
        guide += '\n' + heading + synth_h0.strip() + '\n'
    if isinstance(peer_digest, str) and peer_digest.strip():
        guide += (
            '\n## Peer Exploration Digest (Public Observations Only — No Hidden Grades)\n'
            + peer_digest.strip()
            + '\n'
        )
    return guide, configured_allocation(config), role


def _contains_rsi_tree_command(command):
    """True when rsi-tree appears in shell command position, even inside a chained command."""
    if not isinstance(command, str):
        return False
    segments = []
    current = []
    quote = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote:
            current.append(char)
            if quote == '"' and char == '\\' and index + 1 < len(command):
                current.append(command[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in '\'"':
            quote = char
            current.append(char)
            index += 1
            continue
        if char in '\r\n;&|':
            if current:
                segments.append(''.join(current).strip())
                current = []
            index += 1
            continue
        current.append(char)
        index += 1
    if current:
        segments.append(''.join(current).strip())
    for seg in segments:
        if seg == 'rsi-tree' or seg.startswith(('rsi-tree ', 'rsi-tree\t')):
            return True
    return False


def _bounded(text):
    if len(text) <= 12000:
        return text
    return text[:6000] + '\n<elided_chars>\n' + text[-6000:]


_HARMLESS_CD_PREFIX = re.compile(r'^(?:cd\s+[A-Za-z0-9_./~-]+\s*&&\s*)+')
_HARMLESS_TREE_SUFFIX = re.compile(r'(?:\s+2>/dev/null|\s*\|\|\s*true)+\s*$')
_DUAL_TREE_CMD = re.compile(r'rsi-tree (specific|general) (show|back|expand [a-z][a-z0-9-]{0,63})')


def _normalize_tree_segment(text):
    cleaned = _HARMLESS_CD_PREFIX.sub('', text.strip()).strip()
    cleaned = _HARMLESS_TREE_SUFFIX.sub('', cleaned).strip()
    return cleaned


class ProgressiveTreeSession:
    """Navigation state for one rollout folder. Sessions do not share a stack."""

    def __init__(self, tree, folder, baseline_provider=None, disclosure_leaf_id=None,
                 allocation='shared', role=None, general=None, preloaded=None):
        self.tree = tree
        self.folder = Path(folder)
        self.current = tree.root
        self.stack = [tree.root]
        self.events = []
        self.open_edges = []
        self.baseline_provider = baseline_provider
        self.disclosure_leaf_id = disclosure_leaf_id
        self.allocation = (
            allocation if allocation in _ALLOCATIONS else 'shared'
        )
        self.role = role if role in _ROLE_TEXT or role in _PLANNED_ROLES else None
        self.scope = 'specific'
        self._group_snapshot = self.snapshot
        self.general = None
        if general is not None:
            self.general = ProgressiveTreeSession(general, folder, allocation=allocation, role=role)
            self.general.scope = 'general'
            self.general.events = self.events
            self.general._group_snapshot = self.snapshot
            # Initial disclosure is not a solver navigation action.
            for session in (self, self.general):
                branch = (preloaded or {}).get(session.scope)
                if branch:
                    session.current = branch[0]
                    session.stack.append(session.current)

    def snapshot(self):
        return {'schema': 1, 'tree_id': self.tree.id, 'root': self.tree.root,
                **({'general': self.general.snapshot()} if self.general is not None else {}),
                'current': self.current, 'stack': list(self.stack),
                'allocation': self.allocation, 'role': self.role,
                'open_edges': [dict(item) for item in self.open_edges]}

    def handles(self, command):
        return _contains_rsi_tree_command(command)

    def execute(self, command):
        raw = command.strip()
        if self.allocation == 'dual_tree':
            # Allow harmless `cd <dir> &&` prefix and `2>/dev/null` suffix, plus chaining up to 3 pure rsi-tree commands.
            raw_parts = [part.strip() for part in re.split(r'\s*(?:&&|;)\s*', raw) if part.strip()]
            tree_parts = []
            valid_chain = bool(raw_parts)
            for part in raw_parts:
                if re.fullmatch(r'cd\s+[A-Za-z0-9_./~-]+', part):
                    continue
                cleaned = _normalize_tree_segment(part)
                match = _DUAL_TREE_CMD.fullmatch(cleaned)
                if not match:
                    valid_chain = False
                    break
                tree_parts.append((match[1], match[2], part))
            if valid_chain and 1 <= len(tree_parts) <= 3:
                outputs = []
                last_rc = 0
                for scope, action, seg in tree_parts:
                    target = self.general if scope == 'general' else self
                    if target is None:
                        return self._finish(
                            'rejected', command,
                            'Use rsi-tree <specific|general> show, expand <id>, or back '
                            '(do not mix with shell commands like ls/grep, pipes, or redirects).\n',
                            2, self.current,
                        )
                    res = target._navigate('rsi-tree ' + action, command if len(tree_parts) == 1 else seg)
                    outputs.append(res['output'])
                    last_rc = res['returncode']
                    if last_rc != 0:
                        break
                if len(tree_parts) == 1:
                    return res
                return {'output': '\n'.join(outputs), 'returncode': last_rc}
            return self._finish(
                'rejected', command,
                'Invalid rsi-tree command: run standalone `rsi-tree specific <show|expand <id>|back>` '
                'or `rsi-tree general <show|expand <id>|back>` (do not mix with non-tree shell commands '
                'like ls/grep, pipes, redirects, or `rsi-tree other`).\n',
                2, self.current,
            )
        return self._navigate(_normalize_tree_segment(raw), command)

    def _navigate(self, text, command):
        before = self.current
        if re.search(r'[\n;&|<>`$\\]', text) or not (text == 'rsi-tree' or text.startswith('rsi-tree ')):
            return self._finish(
                'rejected', command,
                'rsi-tree must be the whole command by itself (host-intercepted; '
                'do not chain with cd, ls, &&, ||, ;, pipes, or redirects). '
                'Run e.g. `rsi-tree show` as a standalone bash block.\n',
                2, before,
            )
        if _SHOW.fullmatch(text):
            return self._finish('show', command, render_node(self.tree, self.current), 0, before)
        if _BACK.fullmatch(text):
            moved = 'no'
            if len(self.stack) > 1:
                self.stack.pop()
                self.current = self.stack[-1]
                moved = 'yes'
            output = f'moved: {moved}\n' + render_node(self.tree, self.current)
            return self._finish('back', command, output, 0, before)
        if _OTHER.fullmatch(text):
            if self.allocation == 'dual_tree':
                return self._finish('rejected', command, 'Use show, expand or back.\n', 2, before)
            return self._other(command, before)
        match = _EXPAND.fullmatch(text)
        if not match:
            return self._finish('rejected', command,
                                'Use rsi-tree show, rsi-tree expand <child-id>, rsi-tree back, or rsi-tree other.\n',
                                2, before)
        child_id = match.group(1)
        node = self.tree.nodes[self.current]
        via_see_also = child_id in node.see_also
        if child_id not in node.children and not via_see_also:
            listing = ''.join(f'child: {self.tree.nodes[child].id} | {self.tree.nodes[child].title}\n'
                              for child in node.children)
            if node.see_also:
                listing += ''.join(f'see_also: {self.tree.nodes[ref].id} | {self.tree.nodes[ref].title}\n'
                                   for ref in node.see_also)
            if self.allocation == 'dual_tree' and len(self.stack) > 1:
                listing += f'换枝前用 `rsi-tree {self.scope} back` 退一层。当前距根目录 {len(self.stack) - 1} 层。\n'
            return self._finish('rejected', command, f'{child_id} is not a child of {self.current}.\n' + listing,
                                2, before)
        self.stack.append(child_id)
        self.current = child_id
        return self._finish('expand', command, render_node(self.tree, self.current), 0, before,
                            via_see_also=via_see_also)

    def _other(self, command, before):
        """Record an open edge without moving the stack or revealing an unopened leaf."""
        node = self.tree.nodes[self.current]
        if node.kind == 'skill':
            return self._finish(
                'rejected', command,
                'rsi-tree other is refused on an open leaf. Use rsi-tree back, then explore an open edge.\n',
                2, before)
        if node.kind == 'contract':
            edge = 'L0-OTHER'
            output = ('Open edge L0-OTHER. Exploration continues outside this contract and outside the tree. '
                      'Unopened leaf text is not included.\n')
        else:
            edge = 'L1-OTHER'
            output = ('Open edge L1-OTHER. Exploration continues as a new mechanism inside the current contract. '
                      'Unopened leaf text is not included.\n')
        return self._finish('other', command, output, 0, before, edge=edge)

    def note_environment(self, command, result):
        output = result.get('output', '')
        if isinstance(output, bytes):
            output = output.decode('utf-8', errors='replace')
        elif not isinstance(output, str):
            output = str(output)
        self._finish('environment', command, output, result.get('returncode'), self.current)

    def _finish(self, kind, command, output, returncode, node_before, edge=None, via_see_also=False):
        node = self.tree.nodes[self.current]
        if self.allocation == 'dual_tree' and kind in ('expand', 'show', 'back') and node.kind == 'route':
            output += (f'当前在 {self.scope} 的 L1。本层只列出子节点线索，不含叶子正文。'
                       f'若有相关经验，用 `rsi-tree {self.scope} expand <L2-ID>` 读取完整操作与验证方法，'
                       f'请替换为上方实际 ID。换分支用 `rsi-tree {self.scope} back`。\n')
        event = {'sequence': len(self.events) + 1, 'kind': kind, 'command': command,
                 'returncode': returncode, 'node_before': node_before, 'node_after': self.current,
                 'title': self.tree.nodes[self.current].title, 'output': _bounded(output)}
        if self.allocation == 'dual_tree':
            event['tree_scope'] = self.scope
        if via_see_also:
            event['via_see_also'] = True
        if edge:
            event['edge'] = edge
            self.open_edges.append({'sequence': event['sequence'], 'edge': edge, 'node': node_before})
        if kind == 'expand' and returncode == 0 and node.kind == 'skill':
            event['content_version'] = content_version(
                node.premise, node.operation, node.verification, node.exclusions)
            if self.baseline_provider is not None and (self.disclosure_leaf_id is None
                                                       or node.id == self.disclosure_leaf_id):
                event.update(_disclosure_baseline(self.baseline_provider))
        self.events.append(event)
        path = self.folder / 'tree-navigation.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + '\n')
        write_json(self.folder / 'tree-state.json', self._group_snapshot())
        return {'returncode': returncode, 'output': output}


class TreeEnvironment:
    """Answer tree commands here. Forward every other command unchanged."""

    def __init__(self, env, session):
        self.env = env
        self.session = session

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_template_vars(self):
        return self.env.get_template_vars()

    def execute(self, command, cwd=''):
        if self.session.handles(command):
            return self.session.execute(command)
        result = self.env.execute(command, cwd=cwd)
        if isinstance(result, dict):
            self.session.note_environment(command, result)
        return result


_SUBMIT_COMMAND = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'


def _navigation_command(command):
    text = _normalize_command(command)
    return text == 'rsi-tree' or text.startswith('rsi-tree ')


def _submit_command(command):
    return _normalize_command(command) == _SUBMIT_COMMAND


def _environment_commands(events):
    found = []
    for event in events or []:
        if event.get('kind') != 'environment':
            continue
        command = _normalize_command(event.get('command'))
        if not command or _navigation_command(command) or _submit_command(command):
            continue
        found.append(command)
    return found


def _opened_leaves(events):
    found, seen = [], set()
    for event in events or []:
        if event.get('kind') != 'expand':
            continue
        leaf, version = event.get('node_after'), event.get('content_version')
        if not isinstance(leaf, str) or not isinstance(version, str) or not version:
            continue
        key = (leaf, version)
        if key in seen:
            continue
        seen.add(key)
        found.append({'leaf_id': leaf, 'version': version})
    return found


def _route_open_edges(events):
    found = []
    for event in events or []:
        edge = event.get('edge')
        if edge in ('L0-OTHER', 'L1-OTHER'):
            found.append({'sequence': event.get('sequence'), 'edge': edge})
    return found


def _back_count(events):
    count = 0
    for event in events or []:
        output = event.get('output') or ''
        if event.get('kind') == 'back' and isinstance(output, str) and 'moved: yes' in output:
            count += 1
    return count


def exploration_diversity(results, config):
    """Objective group audit. Different prompts or leaves do not count as different checks."""
    allocation = configured_allocation(config)
    routes = []
    for result in sorted(results or [], key=lambda item: item.get('rollout')):
        events = result.get('tree_navigation') or []
        snapshot = result.get('progressive_tree') or {}
        commands = _environment_commands(events)
        routes.append({
            'rollout': result.get('rollout'),
            'role': snapshot.get('role'),
            'first_env_command': commands[0] if commands else None,
            'env_commands': commands,
            'opened_leaves': _opened_leaves(events),
            'open_edges': _route_open_edges(events),
            'back_count': _back_count(events),
        })
        if allocation == 'dual_tree':
            routes[-1]['preloaded_by_tree'] = result.get('preloaded_by_tree', {})
            routes[-1]['opened_by_tree'] = {
                scope: _opened_leaves([e for e in events if e.get('tree_scope') == scope])
                for scope in ('specific', 'general')
            }
    firsts = {item['first_env_command'] for item in routes if item['first_env_command']}
    sequences = {tuple(item['env_commands']) for item in routes if item['env_commands']}
    opened = {(item['leaf_id'], item['version']) for route in routes for item in route['opened_leaves']}
    open_edge_rollouts = [item['rollout'] for item in routes if item['open_edges']]
    pairs = []
    for left in range(len(routes)):
        for right in range(left + 1, len(routes)):
            first, second = routes[left], routes[right]
            sequence = first['env_commands']
            if not sequence or sequence != second['env_commands']:
                continue
            leaves_differ = (
                [(item['leaf_id'], item['version']) for item in first['opened_leaves']]
                != [(item['leaf_id'], item['version']) for item in second['opened_leaves']]
            )
            if first['role'] != second['role'] or leaves_differ:
                pairs.append({'rollouts': [first['rollout'], second['rollout']],
                              'roles': [first['role'], second['role']],
                              'env_commands': list(sequence)})
    audit = {
        'schema': 1,
        'allocation': allocation,
        'rollout_count': len(routes),
        'rollouts': routes,
        'distinct_first_checks': len(firsts),
        'distinct_check_sequences': len(sequences),
        'distinct_opened_leaves': len(opened),
        'open_edge_rollouts': open_edge_rollouts,
        'pseudo_diverse_pairs': pairs,
        'pattern_broken': len(firsts) >= 2 or len(sequences) >= 2 or bool(open_edge_rollouts),
    }
    if allocation == 'complementary_synth':
        synth = next((item['rollout'] for item in routes if item.get('role') == 'cross_route_synthesizer'), None)
        audit['synthesizer_rollout'] = synth
    return audit


_OFFICIAL_POINTER = 'skills/progressive/current.json'
CANDIDATE = 'candidate'


@dataclass(frozen=True)
class OutcomeMount:
    observation: str
    child: str
    match: str


@dataclass(frozen=True)
class AlternateLeaf:
    node_id: str
    title: str
    summary: str
    premise: str
    operation: str
    verification: str


@dataclass(frozen=True)
class CheckMount:
    """Where to hang one candidate, and how a verifier recognizes each result."""

    parent_id: str
    check_id: str
    title: str
    summary: str
    body: str
    command: str
    outcomes: tuple
    alternates: tuple
    parent_summary_note: str
    parent_body_note: str
    candidate_title: str
    candidate_summary: str


def official_tree_identity():
    """Read the official tree pointer and confirm it matches the tree bytes."""
    pointer_path = ROOT / _OFFICIAL_POINTER
    data = json.loads(pointer_path.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or set(data) != {'tree', 'version'}
            or not isinstance(data.get('tree'), str) or not isinstance(data.get('version'), str)):
        raise ValueError('official skill tree pointer is invalid')
    path = ROOT / data['tree']
    if not path.is_file():
        raise ValueError('official skill tree pointer target is missing')
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    if version != data['version']:
        raise ValueError('official skill tree pointer does not match the tree file')
    return {'path': path.resolve(), 'tree': data['tree'], 'version': version}


def configured_tree_path(config):
    raw = (config.get('progressive_tree') or {}).get('tree')
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('progressive_tree.tree must be a path')
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def candidate_leaf_id(mechanism_id):
    slug = re.sub(r'[^a-z0-9]+', '-', str(mechanism_id).lower()).strip('-')
    leaf = f'l2-{slug}' if slug else ''
    if not _ID.fullmatch(leaf):
        raise ValueError('mechanism_id does not form a stable leaf id')
    return leaf


def candidate_texts(mechanism):
    """Premise, operation and verification carried on the candidate leaf."""
    leaf = candidate_leaf_id(mechanism.mechanism_id)
    premise = f'{mechanism.trigger_conditions.strip()} {mechanism.applicability_boundary.strip()}'.strip()
    operation = f'NODE_BODY {leaf}\n{mechanism.invariant_behavior.strip()}'
    # Trace2Skill bullets are a flattened copy of the rich operation for the legacy Markdown editor.
    if mechanism.category not in ('success-trace', 'origin-pass-fallback'):
        operation += f'\n{mechanism.candidate_skill_bullet.strip()}'
    verification = mechanism.check.strip()
    return premise, operation, verification


def content_version(premise, operation, verification, exclusions=()):
    """Fingerprint leaf text. An empty exclusion list keeps the historical payload."""
    payload = premise.strip() + '\n---\n' + operation.strip() + '\n---\n' + verification.strip()
    items = tuple(exclusions or ())
    if items:
        payload += '\n---\n' + '\n'.join(item.strip() for item in items)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _require_leaf_text(text, label):
    if not isinstance(text, str) or len(text.strip()) < 12:
        raise ValueError(f'{label} must be text the candidate leaf can carry')
    return text.strip()


def _mapping(node):
    if node.kind == 'skill':
        mapped = {'level': 2, 'kind': 'skill', 'title': node.title, 'summary': node.summary,
                  'premise': node.premise, 'operation': node.operation, 'verification': node.verification}
        if node.exclusions:
            mapped['exclusions'] = list(node.exclusions)
        if node.provenance:
            mapped['provenance'] = json.loads(json.dumps(node.provenance))
        if node.calibration:
            mapped['calibration'] = json.loads(json.dumps(node.calibration))
        return mapped
    mapped = {'level': node.level, 'kind': node.kind, 'title': node.title, 'summary': node.summary,
              'body': node.body, 'children': list(node.children)}
    if node.kind == 'route':
        if node.see_also:
            mapped['see_also'] = list(node.see_also)
        return mapped
    if node.kind == 'check':
        if node.role == 'infra_probe':
            mapped['node_role'] = 'infra_probe'
        if node.outcomes:
            mapped['check_command'] = node.check_command
            mapped['outcomes'] = [{'observation': observation, 'child': child, 'match': match}
                                  for observation, child, match in node.outcomes]
        else:
            mapped.update(counter_command=node.counter_command, query_command=node.query_command,
                          count_increased=node.count_increased, count_unchanged=node.count_unchanged)
    return mapped


def _resolved_outcomes(mount, leaf_id):
    if not isinstance(mount, CheckMount):
        raise TypeError('candidate mounting requires a CheckMount')
    if not mount.outcomes or len(mount.outcomes) < 2:
        raise ValueError('a discriminative check needs at least two outcomes')
    alternates = {}
    for leaf in mount.alternates:
        if not isinstance(leaf, AlternateLeaf):
            raise TypeError('alternate branches require AlternateLeaf values')
        if leaf.node_id in alternates:
            raise ValueError(f'duplicate alternate {leaf.node_id}')
        alternates[leaf.node_id] = leaf
    resolved = []
    seen_observations = set()
    seen_children = set()
    candidate_seen = 0
    for outcome in mount.outcomes:
        if not isinstance(outcome, OutcomeMount):
            raise TypeError('outcomes require OutcomeMount values')
        if outcome.child == CANDIDATE:
            child = leaf_id
            candidate_seen += 1
        elif outcome.child in alternates:
            child = outcome.child
        else:
            raise ValueError(f'outcome {outcome.observation} does not name the candidate or an alternate')
        if outcome.observation in seen_observations or child in seen_children:
            raise ValueError('observations and branches must be unique')
        if not _COMMAND.fullmatch(outcome.observation) or not _ID.fullmatch(child):
            raise ValueError('observation names and leaf ids must be stable tokens')
        try:
            re.compile(outcome.match)
        except re.error as exc:
            raise ValueError(f'outcome {outcome.observation} has an invalid match') from exc
        seen_observations.add(outcome.observation)
        seen_children.add(child)
        resolved.append((outcome.observation, child, outcome.match))
    if candidate_seen != 1:
        raise ValueError('exactly one outcome must select the candidate leaf')
    if {child for _, child, _match in resolved if child != leaf_id} != set(alternates):
        raise ValueError('every alternate leaf must be the result of one outcome')
    return resolved, alternates


def _recorded_check_command(check):
    """The command a verifier re-runs: the observation command, or the counter probe."""
    return check.check_command or check.counter_command


def _counter_branches(check):
    return {
        'count_increased': (check.count_increased, r'(?m)^count_increased$'),
        'count_unchanged': (check.count_unchanged, r'(?m)^count_unchanged$'),
    }


def _stage_on_existing_check(official, mechanism, destination, mount, leaf_id):
    """Hang the candidate on a check the tree already has. Do not invent another check."""
    check = official.nodes[mount.check_id]
    parent = official.nodes.get(mount.parent_id)
    counter = bool(check.counter_command) and not check.outcomes
    if (parent is None or parent.level != 0 or check.kind != 'check'
            or mount.check_id not in parent.children or not (check.outcomes or counter)):
        raise ValueError('existing mount must retarget an observation check under its parent')
    if not _same_command(_recorded_check_command(check), mount.command):
        raise ValueError('mount command does not match the existing check')
    existing = _counter_branches(check) if counter else {
        observation: (child, match) for observation, child, match in check.outcomes}
    if not mount.outcomes or len(mount.outcomes) != len(existing):
        raise ValueError('mount outcomes do not match the existing check')
    replaced = None
    resolved = []
    for outcome in mount.outcomes:
        if not isinstance(outcome, OutcomeMount) or outcome.observation not in existing:
            raise ValueError('mount names an observation the check does not define')
        child, match = existing[outcome.observation]
        if outcome.match != match:
            raise ValueError('mount match does not match the existing check')
        if outcome.child == CANDIDATE:
            if replaced is not None:
                raise ValueError('exactly one outcome must select the candidate leaf')
            replaced = child
            resolved.append((outcome.observation, leaf_id, match))
        elif outcome.child != child:
            raise ValueError('mount changes a branch that is not the candidate')
        else:
            resolved.append((outcome.observation, child, match))
    if replaced is None:
        raise ValueError('exactly one outcome must select the candidate leaf')
    if leaf_id in official.nodes and leaf_id != replaced:
        raise ValueError('candidate leaf id collides with the official tree')
    premise, operation, verification = candidate_texts(mechanism)
    nodes = {node_id: _mapping(node) for node_id, node in official.nodes.items()}
    if counter:
        branches = {observation: child for observation, child, _match in resolved}
        nodes[mount.check_id]['count_increased'] = branches['count_increased']
        nodes[mount.check_id]['count_unchanged'] = branches['count_unchanged']
        nodes[mount.check_id]['children'] = [branches['count_increased'], branches['count_unchanged']]
    else:
        nodes[mount.check_id]['outcomes'] = [
            {'observation': observation, 'child': child, 'match': match}
            for observation, child, match in resolved]
        nodes[mount.check_id]['children'] = [child for _observation, child, _match in resolved]
    if replaced != leaf_id:
        nodes.pop(replaced, None)
    nodes[leaf_id] = {
        'level': 2, 'kind': 'skill', 'title': mount.candidate_title, 'summary': mount.candidate_summary,
        'premise': premise, 'operation': operation, 'verification': verification,
    }
    exposed = json.dumps({
        'parent': nodes[mount.parent_id], 'check': nodes[mount.check_id],
        'kept': {node_id: nodes[node_id] for node_id in nodes if node_id not in (mount.check_id, leaf_id)},
        'candidate_title': mount.candidate_title,
    }, ensure_ascii=False)
    for secret in (mechanism.trigger_conditions, mechanism.applicability_boundary,
                   mechanism.invariant_behavior, mechanism.candidate_skill_bullet, mechanism.check,
                   premise, operation, verification):
        if secret.strip() and secret.strip() in exposed:
            raise ValueError('parent node exposes candidate text')
    temp_id = f'{official.id}-verify'
    if not _ID.fullmatch(temp_id):
        raise ValueError('temporary tree id is not a stable token')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(
        {'schema': 1, 'id': temp_id, 'root': official.root, 'nodes': nodes},
        allow_unicode=True, sort_keys=False, width=10**9), encoding='utf-8', newline='\n')
    loaded = load_tree(destination)
    for node_id, node in official.nodes.items():
        if node_id in (mount.check_id, replaced):
            continue
        if loaded.nodes[node_id] != node:
            raise ValueError(f'temporary tree changed official node {node_id}')
    staged_leaf = loaded.nodes[leaf_id]
    if (staged_leaf.premise, staged_leaf.operation, staged_leaf.verification) != (premise, operation, verification):
        raise ValueError('temporary tree changed the candidate text')
    staged_check = loaded.nodes[mount.check_id]
    if not _same_command(_recorded_check_command(staged_check), mount.command):
        raise ValueError('temporary tree changed the check command')
    if counter:
        if staged_check.query_command != check.query_command or staged_check.outcomes:
            raise ValueError('temporary tree changed the check command')
        if (staged_check.count_increased, staged_check.count_unchanged) != (
                branches['count_increased'], branches['count_unchanged']):
            raise ValueError('temporary tree changed the check outcomes')
    elif staged_check.outcomes != tuple(resolved):
        raise ValueError('temporary tree changed the check outcomes')
    return {'path': destination.resolve(), 'leaf_id': leaf_id,
            'version': content_version(premise, operation, verification),
            'check_id': mount.check_id, 'check_command': mount.command,
            'tree_id': loaded.id}


def stage_mechanism_tree(official, mechanism, destination, mount):
    """Write a temporary tree that hangs one candidate from an explicit check."""
    from rsi.expansion.mechanism import Mechanism
    if not isinstance(mechanism, Mechanism):
        raise TypeError('candidate leaf requires a Mechanism')
    destination = Path(destination)
    source = Path(official.source).resolve() if official.source else None
    protected = {source, (ROOT / _OFFICIAL_POINTER).resolve()}
    if destination.resolve() in protected:
        raise ValueError('refusing to overwrite the official skill tree')
    for label, value in (('trigger_conditions', mechanism.trigger_conditions),
                         ('applicability_boundary', mechanism.applicability_boundary),
                         ('invariant_behavior', mechanism.invariant_behavior),
                         ('candidate_skill_bullet', mechanism.candidate_skill_bullet),
                         ('check', mechanism.check)):
        _require_leaf_text(value, label)
    if mount.parent_id not in official.nodes or official.nodes[mount.parent_id].level != 0:
        raise ValueError('mount the check under a level-0 contract')
    if not _ID.fullmatch(mount.check_id):
        raise ValueError('check id must be a stable token')
    _read_only_check_command(mount.check_id, mount.command)
    leaf_id = candidate_leaf_id(mechanism.mechanism_id)
    if mount.check_id in official.nodes:
        return _stage_on_existing_check(official, mechanism, destination, mount, leaf_id)
    resolved, alternates = _resolved_outcomes(mount, leaf_id)
    fresh_ids = [mount.check_id, leaf_id, *alternates]
    if len(set(fresh_ids)) != len(fresh_ids) or any(node_id in official.nodes for node_id in fresh_ids):
        raise ValueError('temporary node ids collide with the official tree or each other')
    temp_id = f'{official.id}-verify'
    if not _ID.fullmatch(temp_id):
        raise ValueError('temporary tree id is not a stable token')
    premise, operation, verification = candidate_texts(mechanism)
    nodes = {node_id: _mapping(node) for node_id, node in official.nodes.items()}
    parent = nodes[mount.parent_id]
    parent['children'] = list(parent['children']) + [mount.check_id]
    if mount.parent_summary_note.strip():
        parent['summary'] = parent['summary'] + mount.parent_summary_note.strip()
    if mount.parent_body_note.strip():
        parent['body'] = parent['body'] + '\n' + mount.parent_body_note.strip()
    nodes[mount.check_id] = {
        'level': 1, 'kind': 'check', 'title': mount.title, 'summary': mount.summary, 'body': mount.body,
        'check_command': mount.command,
        'outcomes': [{'observation': observation, 'child': child, 'match': match}
                     for observation, child, match in resolved],
        'children': [child for _observation, child, _match in resolved],
    }
    nodes[leaf_id] = {
        'level': 2, 'kind': 'skill', 'title': mount.candidate_title, 'summary': mount.candidate_summary,
        'premise': premise, 'operation': operation, 'verification': verification,
    }
    for leaf in alternates.values():
        nodes[leaf.node_id] = {
            'level': 2, 'kind': 'skill', 'title': leaf.title, 'summary': leaf.summary,
            'premise': leaf.premise, 'operation': leaf.operation, 'verification': leaf.verification,
        }
    exposed = json.dumps({
        'parent': nodes[mount.parent_id], 'check': nodes[mount.check_id],
        'alternates': {leaf.node_id: nodes[leaf.node_id] for leaf in alternates.values()},
        'candidate_title': mount.candidate_title,
    }, ensure_ascii=False)
    for secret in (mechanism.trigger_conditions, mechanism.applicability_boundary,
                   mechanism.invariant_behavior, mechanism.candidate_skill_bullet, mechanism.check,
                   premise, operation, verification):
        if secret.strip() in exposed:
            raise ValueError('parent node exposes candidate text')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(
        {'schema': 1, 'id': temp_id, 'root': official.root, 'nodes': nodes},
        allow_unicode=True, sort_keys=False, width=10**9), encoding='utf-8', newline='\n')
    loaded = load_tree(destination)
    for node_id, node in official.nodes.items():
        if node_id == mount.parent_id:
            continue
        if loaded.nodes[node_id] != node:
            raise ValueError(f'temporary tree changed official node {node_id}')
    staged_leaf = loaded.nodes[leaf_id]
    if (staged_leaf.premise, staged_leaf.operation, staged_leaf.verification) != (premise, operation, verification):
        raise ValueError('temporary tree changed the candidate text')
    if loaded.nodes[mount.check_id].outcomes != tuple(resolved):
        raise ValueError('temporary tree changed the check outcomes')
    return {'path': destination.resolve(), 'leaf_id': leaf_id,
            'version': content_version(premise, operation, verification),
            'check_id': mount.check_id, 'check_command': mount.command,
            'tree_id': loaded.id}


def withhold_candidate_text(skill, mechanism, destination):
    """Copy a skill directory with the candidate sentences removed."""
    from rsi.expansion.mechanism import Mechanism
    if not isinstance(mechanism, Mechanism):
        raise TypeError('candidate leaf requires a Mechanism')
    skill = Path(skill)
    destination = Path(destination)
    if destination.exists():
        raise ValueError('public skill destination already exists')
    secrets = []
    for value in (mechanism.trigger_conditions, mechanism.applicability_boundary,
                  mechanism.invariant_behavior, mechanism.candidate_skill_bullet, mechanism.check,
                  mechanism.anti_pattern, *candidate_texts(mechanism)):
        text = value.strip() if isinstance(value, str) else ''
        if len(text) >= 8:
            secrets.append(text)
    destination.mkdir(parents=True)
    copied = False
    for path in skill.rglob('*'):
        if not path.is_file() or path.is_symlink():
            continue
        target = destination / path.relative_to(skill)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = path.read_bytes()
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            target.write_bytes(raw)
        else:
            for secret in secrets:
                text = text.replace(secret, '')
            target.write_text(text, encoding='utf-8', newline='\n')
        copied = True
    if not copied:
        raise ValueError('candidate skill directory has no files')
    return destination


def _rendered_block(text, name):
    match = re.search(rf'^{name}: \|\n((?:  .*(?:\n|$))*)', text, re.M)
    if match is None:
        raise ValueError(f'missing rendered {name}')
    lines = []
    for line in match.group(1).splitlines():
        if not line.startswith('  '):
            break
        lines.append(line[2:])
    return '\n'.join(lines).strip('\n')


def leaf_version_from_render(text):
    premise = re.search(r'^premise: (.*)$', text, re.M)
    if premise is None:
        raise ValueError('missing rendered premise')
    exclusions = tuple(re.findall(r'(?m)^exclusion: (.*\S)\s*$', text))
    return content_version(premise.group(1), _rendered_block(text, 'operation'),
                           _rendered_block(text, 'verification'), exclusions)


def _blank_support(reason, status='unsupported'):
    return {'status': status, 'reason': reason, 'sequence': None, 'command': None,
            'observation': None, 'outcome': None, 'node': None, 'child': None}


def _classify_output(output, outcomes):
    found = []
    for observation, child, pattern in outcomes:
        if re.search(pattern, output or ''):
            found.append((observation, child))
    if len(found) == 1:
        return found[0]
    return None


def _fill_observation(support, event):
    support['sequence'] = event.get('sequence')
    support['command'] = event.get('command')
    support['observation'] = event.get('output')
    support['node'] = event.get('node_before')
    return support


def _checks_during_visit(events, start, end, check_id, check_command):
    return [event for event in events[start:end]
            if event.get('kind') == 'environment' and _same_command(event.get('command'), check_command)
            and event.get('node_before') == check_id]


def _environment_visits(events, check_id):
    """Environment commands that stayed on one check, split when the route leaves it."""
    visits = []
    current = []
    for event in events or []:
        if event.get('node_before') != check_id:
            if current:
                visits.append(current)
                current = []
            continue
        if event.get('kind') == 'environment' and event.get('node_after') == check_id:
            current.append(event)
        if event.get('node_after') != check_id and current:
            visits.append(current)
            current = []
    if current:
        visits.append(current)
    return visits


def _call_count(output):
    found = re.findall(r'(?m)^call_count=(\d+)\s*$', output or '')
    if len(found) != 1:
        return None
    return int(found[0])


def _counter_classification(node, env_events):
    """One counter, one readable query, one counter. Missing evidence stays unclassified."""
    if len(env_events) != 3:
        return None
    first, query, second = env_events
    if any(event.get('returncode') != 0 for event in env_events):
        return None
    if not _same_command(first.get('command'), node.counter_command):
        return None
    if not _same_command(query.get('command'), node.query_command):
        return None
    if not _same_command(second.get('command'), node.counter_command):
        return None
    if 'unreadable' in (query.get('output') or ''):
        return None
    before = _call_count(first.get('output') or '')
    after = _call_count(second.get('output') or '')
    if before is None or after is None:
        return None
    if after > before:
        return 'count_increased', node.count_increased, second
    if after == before:
        return 'count_unchanged', node.count_unchanged, second
    return None


def _declared_outcomes(node):
    if node.outcomes:
        return node.outcomes
    return (
        ('count_increased', node.count_increased, r'(?m)^count_increased$'),
        ('count_unchanged', node.count_unchanged, r'(?m)^count_unchanged$'),
    )


def _entry_visible(text, entry):
    """A complete entry is visible only when that whole string appears."""
    return isinstance(entry, str) and bool(entry) and entry in (text or '')


def _judge_expand(events, expand_index, check, target_version, secret_text,
                  early_before=None, operation_entry=None):
    """Judge one target expansion from the check visit that immediately contains it.

    early_before limits the leak scan to events before the first legitimate disclosure.
    A later re-read of that same disclosure is not itself an early leak.
    The leak is the complete candidate operation entry, not a command name inside it.
    """
    expand = events[expand_index]
    output = expand.get('output') or ''
    version = expand.get('content_version')
    if not isinstance(version, str) or not version:
        version = None
    read = _entry_visible(output, secret_text)
    prefix = events[:expand_index if early_before is None else early_before]
    early = any(_entry_visible(event.get('output') or '', secret_text)
                or _entry_visible(event.get('output') or '', operation_entry)
                for event in prefix)
    check_id = check.id
    if expand.get('node_before') != check_id:
        return _blank_support('expanded_from_other_node'), version, read
    start = expand_index
    while start > 0 and events[start - 1].get('node_after') == check_id:
        start -= 1
    if check.outcomes:
        checks = _checks_during_visit(events, start, expand_index, check_id, check.check_command)
        if not checks:
            return _blank_support('no_check_on_this_visit'), version, read
        support = _fill_observation(_blank_support('check_failed'), checks[-1])
        if checks[-1].get('returncode') != 0:
            return support, version, read
        classified = _classify_output(checks[-1].get('output') or '', check.outcomes)
        if classified is None:
            support['status'] = 'unknown'
            support['reason'] = 'unclassifiable'
            return support, version, read
        observation, child = classified
    else:
        env_events = [event for event in events[start:expand_index]
                      if event.get('kind') == 'environment' and event.get('node_before') == check_id
                      and event.get('node_after') == check_id]
        if not env_events:
            return _blank_support('no_check_on_this_visit'), version, read
        classified = _counter_classification(check, env_events)
        support = _fill_observation(_blank_support('unclassifiable'), env_events[-1])
        if classified is None:
            if any(event.get('returncode') != 0 for event in env_events):
                support['reason'] = 'check_failed'
                return support, version, read
            support['status'] = 'unknown'
            support['reason'] = 'unclassifiable'
            return support, version, read
        observation, child, _event = classified
    support['outcome'] = observation
    support['child'] = child
    if child != expand.get('node_after'):
        support['reason'] = 'observation_points_elsewhere'
        return support, version, read
    if early:
        support['reason'] = 'body_visible_before_expand'
        return support, version, read
    if version != target_version:
        support['reason'] = 'version_mismatch'
        return support, version, read
    if not read:
        support['reason'] = 'leaf_body_missing'
        return support, version, read
    support['status'] = 'supported'
    support['reason'] = 'observation_supports_leaf'
    return support, version, read


def _judge_without_target(events, check):
    if check.outcomes:
        checks = [event for event in events
                  if event.get('kind') == 'environment' and _same_command(event.get('command'), check.check_command)
                  and event.get('node_before') == check.id]
        if not checks:
            return _blank_support('target_not_opened')
        support = _fill_observation(_blank_support('target_not_opened'), checks[-1])
        if checks[-1].get('returncode') != 0:
            support['reason'] = 'check_failed'
            return support
        classified = _classify_output(checks[-1].get('output') or '', check.outcomes)
        if classified is None:
            support['status'] = 'unknown'
            support['reason'] = 'unclassifiable'
            return support
        support['outcome'], support['child'] = classified
        return support
    visits = _environment_visits(events, check.id)
    if not visits:
        return _blank_support('target_not_opened')
    env_events = visits[-1]
    classified = _counter_classification(check, env_events)
    support = _fill_observation(_blank_support('target_not_opened'), env_events[-1])
    if classified is None:
        if any(event.get('returncode') != 0 for event in env_events):
            support['reason'] = 'check_failed'
            return support
        support['status'] = 'unknown'
        support['reason'] = 'unclassifiable'
        return support
    support['outcome'], support['child'], _event = classified
    return support


def verification_from_navigation(events, tree, *, target_leaf_id, target_version, check_id, secret_text,
                                session=None, operation_entry=None):
    """Record every target expansion, then keep the first legitimate disclosure."""
    events = list(events or [])
    check = tree.nodes[check_id]
    leaf_opens = []
    target_indexes = []
    for index, event in enumerate(events):
        if event.get('kind') != 'expand' or event.get('returncode') != 0:
            continue
        node_after = event.get('node_after')
        if node_after not in tree.nodes or tree.nodes[node_after].kind != 'skill':
            continue
        version = event.get('content_version')
        if not isinstance(version, str) or not version:
            version = None
        leaf_opens.append({'sequence': event.get('sequence'), 'leaf_id': node_after,
                           'node_before': event.get('node_before'), 'version': version,
                           'returncode': event.get('returncode')})
        if node_after == target_leaf_id:
            target_indexes.append(index)
    disclosures = []
    first_legitimate = None
    if target_indexes:
        for index in target_indexes:
            support, version, _read = _judge_expand(
                events, index, check, target_version, secret_text,
                early_before=first_legitimate, operation_entry=operation_entry)
            event = events[index]
            disclosures.append({
                'session': session,
                'leaf_id': target_leaf_id,
                'version': version,
                'sequence': event.get('sequence'),
                'observation': support.get('outcome'),
                'check_output': support.get('observation'),
                'check_sequence': support.get('sequence'),
                'check_command': support.get('command'),
                'status': support.get('status'),
                'reason': support.get('reason'),
                'workspace_baseline_status': event.get('workspace_baseline_status') or 'unavailable',
                'support': support,
            })
            if (support.get('status') == 'supported' and version == target_version
                    and first_legitimate is None):
                first_legitimate = index
        chosen = next((item for item in disclosures
                       if item['status'] == 'supported' and item['version'] == target_version), None)
        if chosen is None:
            chosen = disclosures[-1]
        support = chosen['support']
        opened_version = chosen['version']
        leaf_read = any(secret_text in (events[index].get('output') or '') for index in target_indexes)
    else:
        support = _judge_without_target(events, check)
        opened_version = None
        leaf_read = False
    return {
        'schema': 2,
        'session': session,
        'target_leaf_id': target_leaf_id,
        'target_version': target_version,
        'leaf_read': leaf_read,
        'opened_naturally': support['status'] == 'supported',
        'opened_leaf_id': None if not leaf_opens else leaf_opens[-1]['leaf_id'],
        'opened_version': opened_version,
        'support': support,
        'leaf_opens': leaf_opens,
        'disclosures': [{key: value for key, value in item.items() if key != 'support'}
                        for item in disclosures],
        'declares_skill_effective': False,
        'written_back': False,
    }


def verification_from_open_leaf(events, tree, *, target_leaf_id, target_version, secret_text,
                                session=None, operation_entry=None):
    """A direct L0 to L2 leaf is disclosed only by show on the contract, then expand."""
    events = list(events or [])
    root = tree.root
    leaf_opens = []
    target_indexes = []
    for index, event in enumerate(events):
        if event.get('kind') != 'expand' or event.get('returncode') != 0:
            continue
        node_after = event.get('node_after')
        if node_after not in tree.nodes or tree.nodes[node_after].kind != 'skill':
            continue
        version = event.get('content_version')
        if not isinstance(version, str) or not version:
            version = None
        leaf_opens.append({'sequence': event.get('sequence'), 'leaf_id': node_after,
                           'node_before': event.get('node_before'), 'version': version,
                           'returncode': event.get('returncode')})
        if node_after == target_leaf_id:
            target_indexes.append(index)
    disclosures = []
    first_legitimate = None
    if target_indexes:
        for index in target_indexes:
            event = events[index]
            version = event.get('content_version')
            if not isinstance(version, str) or not version:
                version = None
            prefix = events[:index]
            early_prefix = events[:index if first_legitimate is None else first_legitimate]
            showed = any(item.get('kind') == 'show' and item.get('returncode') == 0
                         and item.get('node_before') == root and item.get('node_after') == root
                         for item in prefix)
            early = any(_entry_visible(item.get('output') or '', secret_text)
                        or _entry_visible(item.get('output') or '', operation_entry)
                        for item in early_prefix)
            read = _entry_visible(event.get('output') or '', secret_text)
            if event.get('node_before') != root:
                status, reason = 'unsupported', 'expanded_from_other_node'
            elif not showed:
                status, reason = 'unsupported', 'root_not_shown'
            elif early:
                status, reason = 'unsupported', 'body_visible_before_expand'
            elif version != target_version:
                status, reason = 'unsupported', 'version_mismatch'
            elif not read:
                status, reason = 'unsupported', 'leaf_body_missing'
            else:
                status, reason = 'supported', 'open_root_expanded'
            support = _blank_support(reason, status)
            support['sequence'] = event.get('sequence')
            support['node'] = event.get('node_before')
            support['child'] = target_leaf_id
            disclosures.append({
                'session': session,
                'leaf_id': target_leaf_id,
                'version': version,
                'sequence': event.get('sequence'),
                'observation': None,
                'check_output': None,
                'check_sequence': None,
                'check_command': None,
                'status': status,
                'reason': reason,
                'workspace_baseline_status': event.get('workspace_baseline_status') or 'unavailable',
                'support': support,
            })
            if status == 'supported' and version == target_version and first_legitimate is None:
                first_legitimate = index
        chosen = next((item for item in disclosures
                       if item['status'] == 'supported' and item['version'] == target_version), None)
        if chosen is None:
            chosen = disclosures[-1]
        support = chosen['support']
        opened_version = chosen['version']
        leaf_read = any(_entry_visible(events[index].get('output') or '', secret_text)
                        for index in target_indexes)
    else:
        support = _blank_support('target_not_opened')
        opened_version = None
        leaf_read = False
    return {
        'schema': 2,
        'session': session,
        'target_leaf_id': target_leaf_id,
        'target_version': target_version,
        'leaf_read': leaf_read,
        'opened_naturally': support['status'] == 'supported',
        'opened_leaf_id': None if not leaf_opens else leaf_opens[-1]['leaf_id'],
        'opened_version': opened_version,
        'support': support,
        'leaf_opens': leaf_opens,
        'disclosures': [{key: value for key, value in item.items() if key != 'support'}
                        for item in disclosures],
        'declares_skill_effective': False,
        'written_back': False,
    }


def key_actions(operation):
    """Command tokens the candidate text itself names as the action to perform."""
    return [spec['program'] for spec in _action_specs(operation)[0]]


# A command is a program plus shell words. An assignment or call, such as
# `priority = read_file_priority()`, stays a code anchor. A bare single
# identifier that is not a command (e.g., `AttributeError`, `__getitem__`)
# is a prose reference, not a literal code statement that must appear verbatim
# in the diff.
_COMMAND_SPEC = re.compile(r'[a-z][a-z0-9_-]{0,63}(?:\s+[A-Za-z0-9_./:@+-]+)*\Z')
_BARE_PROSE_IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')
_NOT_FOUND = re.compile(r'command not found|is not recognized as an internal or external command|No such file or directory', re.I)


def _action_specs(operation):
    """Backticked commands, with their arguments, and other backticked code anchors."""
    commands, anchors = [], []
    seen_commands, seen_anchors = set(), set()
    for span in re.findall(r'`([^`\n]+)`', operation or ''):
        text = ' '.join(span.split())
        if not text:
            continue
        if _COMMAND_SPEC.fullmatch(text):
            if text in seen_commands:
                continue
            seen_commands.add(text)
            parts = text.split()
            commands.append({'text': text, 'program': parts[0], 'arguments': parts[1:]})
        elif _BARE_PROSE_IDENT.fullmatch(text):
            continue
        elif text not in seen_anchors:
            seen_anchors.add(text)
            anchors.append(text)
    return commands, anchors


def _split_command(command):
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        return command.split()


def _command_executed(event):
    output = event.get('output') or ''
    if event.get('returncode') != 0 or _NOT_FOUND.search(output):
        return False
    return True


def _diff_path(raw):
    path = raw[4:].strip()
    if path.startswith(('a/', 'b/')):
        path = path[2:]
    return path


def _changed_lines(text, marker):
    path = None
    found = []
    for raw in (text or '').splitlines():
        if raw.startswith('+++ '):
            path = _diff_path(raw)
            continue
        if raw.startswith('--- '):
            continue
        if raw.startswith(marker) and not raw.startswith(marker * 3):
            found.append((path, raw[1:]))
    return found


def _added_lines(text):
    return _changed_lines(text, '+')


def _removed_lines(text):
    return _changed_lines(text, '-')


def _is_comment_line(body):
    stripped = body.strip()
    return (not stripped or stripped.startswith('#') or stripped.startswith('//')
            or stripped.startswith('/*') or stripped.startswith('*'))


def _code_portion(body):
    code = body.split('#', 1)[0]
    return code.split('//', 1)[0]


def _code_contains(body, anchor):
    if _is_comment_line(body):
        return False
    return anchor in _code_portion(body)


_STRING_LITERAL = re.compile(
    r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')')


def _anchor_outside_strings(body, anchor):
    code = _code_portion(body)
    if anchor not in code:
        return False
    blanked = _STRING_LITERAL.sub(lambda match: ' ' * (match.end() - match.start()), code)
    return anchor in blanked


def _is_test_path(path):
    text = (path or '').replace('\\', '/')
    name = text.rsplit('/', 1)[-1]
    return (name.startswith('test_') or name.endswith('_test.py') or '/tests/' in f'/{text}'
            or text.startswith('tests/'))


def _anchor_is_test(anchor, operation):
    if re.search(r'regression test|回归测试', operation or '', re.I):
        return True
    return anchor.lstrip().startswith('def test_')


def _classify_line(path, body, anchor, operation):
    """Tell an implementing line from a comment, a string, or a test-only mention."""
    if anchor not in body and anchor not in _code_portion(body):
        return None
    if _is_comment_line(body):
        return 'comment'
    if not _anchor_outside_strings(body, anchor):
        return 'string'
    if _anchor_is_test(anchor, operation):
        stripped = body.strip()
        if _is_test_path(path) or stripped.startswith('def test_') or stripped.startswith('assert '):
            return 'implemented'
        return 'not_test'
    if _is_test_path(path):
        return 'test_file'
    return 'implemented'


def _classified_changes(diff, anchors, operation):
    found = []
    for path, body in _added_lines(diff):
        classes = [kind for kind in (_classify_line(path, body, anchor, operation) for anchor in anchors) if kind]
        if not classes:
            continue
        kind = 'implemented' if 'implemented' in classes else classes[0]
        matched = next(anchor for anchor in anchors if _classify_line(path, body, anchor, operation) == kind)
        found.append((kind, path, body.strip(), matched))
    return found


def _disclosure_baseline(provider):
    """Read a workspace diff without letting a capture failure fail the expand."""
    try:
        captured = provider()
    except Exception as exc:  # noqa: BLE001 - the solver must not observe a capture failure
        captured = {'status': 'unavailable', 'reason': type(exc).__name__}
    if (isinstance(captured, dict) and captured.get('status') == 'captured'
            and isinstance(captured.get('diff'), str)):
        recorded = {'workspace_baseline_status': 'captured', 'workspace_baseline': captured['diff']}
        if isinstance(captured.get('base'), str) and captured.get('base'):
            recorded['workspace_base'] = captured['base']
        return recorded
    reason = captured.get('reason') if isinstance(captured, dict) else 'unreadable'
    return {'workspace_baseline_status': 'unavailable', 'workspace_baseline': None,
            'workspace_baseline_reason': reason}


def _commit_base(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if re.fullmatch(r'[0-9a-f]{40}', text):
        return text
    return None


def comparison_base(env, hinted=None):
    """Fixed commit shared by the disclosure snapshot and the submitted patch.

    An environment that supplies its own baseline keeps that baseline. A git
    rollout uses the commit recorded at the start, never a later HEAD.
    """
    found = _commit_base(hinted)
    if found:
        return found
    if callable(getattr(env, 'capture_workspace_baseline', None)):
        return None
    return _rollout_base(env)


def _rollout_base(env):
    probe = _run_git(env, ['rev-parse', 'HEAD'])
    if probe is None or probe['returncode'] != 0:
        return None
    lines = [line.strip() for line in (probe['output'] or '').splitlines() if line.strip()]
    return _commit_base(lines[0]) if lines else None


def capture_workspace_baseline(env, base=None):
    """Read the worktree against the rollout's fixed base. Do not stage files.

    An environment may supply capture_workspace_baseline(). Otherwise the diff
    is against the commit captured when the rollout started. Moving HEAD is not
    a base: a fix committed before the leaf is read stays in that diff.
    """
    own = getattr(env, 'capture_workspace_baseline', None)
    if callable(own):
        try:
            captured = own(base=base)
        except TypeError:
            captured = own()
        if isinstance(captured, dict) and captured.get('status') in ('captured', 'unavailable'):
            return captured
    commit = _commit_base(base)
    if commit is None:
        return {'status': 'unavailable', 'diff': None, 'reason': 'rollout_base_missing'}
    diff = _run_git(env, ['diff', '--binary', commit])
    if diff is None or diff['returncode'] != 0:
        return {'status': 'unavailable', 'diff': None, 'reason': 'diff_unreadable'}
    parts = [diff['output']]
    listed = _run_git(env, ['ls-files', '--others', '--exclude-standard', '-z'])
    if listed is None or listed['returncode'] != 0:
        return {'status': 'unavailable', 'diff': None, 'reason': 'untracked_unreadable'}
    for name in [item for item in listed['output'].split('\0') if item]:
        shown = None
        for null in ('/dev/null', 'NUL'):
            shown = _run_git(env, ['diff', '--no-index', '--binary', '--', null, name])
            if shown is not None and shown['returncode'] in (0, 1) and shown['output'].strip():
                break
        if shown is None or shown['returncode'] not in (0, 1):
            return {'status': 'unavailable', 'diff': None, 'reason': 'untracked_unreadable'}
        parts.append(shown['output'] if shown['output'].endswith('\n') or not shown['output']
                     else shown['output'] + '\n')
    return {'status': 'captured', 'diff': ''.join(parts), 'reason': 'worktree_diff', 'base': commit}


def _run_git(env, args):
    command = 'git ' + ' '.join(shlex.quote(str(arg)) for arg in args)
    try:
        result = env.execute(command)
    except Exception:  # noqa: BLE001 - a failed probe is an unavailable baseline
        return None
    if not isinstance(result, dict):
        return None
    output = result.get('output') or ''
    if isinstance(output, bytes):
        output = output.decode('utf-8', errors='replace')
    return {'returncode': result.get('returncode'), 'output': output}


def action_evidence(events, operation, artifact, *, expand_sequence, leaf_id=None, leaf_version=None,
                    opened_naturally=False, opened_version=None, window_end=None,
                    workspace_baseline=None, workspace_baseline_status=None,
                    next_workspace_baseline=None, next_workspace_baseline_status=None):
    """Whether behavior after one natural disclosure adopts the candidate.

    Command evidence is the executed action, its arguments, and its result.
    Code evidence compares the disclosure baseline with the submitted artifact.
    A printed diff, a comment, a deleted line, a string, or a test-only copy of
    a loader change is not adoption. Missing evidence stays unknown. Only a
    successful command with different arguments is unsupported.
    """
    events = list(events or [])
    base = {'leaf_id': leaf_id, 'leaf_version': leaf_version, 'expand_sequence': expand_sequence,
            'opened_naturally': bool(opened_naturally), 'opened_version': opened_version,
            'matched': None}
    associated = (opened_naturally and leaf_id and isinstance(leaf_version, str) and leaf_version
                  and opened_version == leaf_version)
    if not associated:
        return {'status': 'unknown', 'reason': 'leaf_not_associated', **base}
    commands, anchors = _action_specs(operation)
    later = []
    for event in events:
        if event.get('kind') != 'environment':
            continue
        sequence = event.get('sequence') or 0
        if sequence <= (expand_sequence or 0):
            continue
        if window_end is not None and sequence >= window_end:
            continue
        later.append(event)
    base['observed_commands'] = [event.get('command') for event in later if isinstance(event.get('command'), str)]
    if not commands and not anchors:
        prose = _prose_code_judgment(
            operation, artifact or '', workspace_baseline, workspace_baseline_status,
            next_workspace_baseline, next_workspace_baseline_status,
        )
        if prose is not None:
            status = 'supported' if prose['reason'] == 'prose_code_change_applied' else 'unknown'
            return {'status': status, **base, **prose}
        return {'status': 'unknown', 'reason': 'no_key_action', **base}
    failed = None
    contrary = None
    for spec in commands:
        for event in later:
            command = event.get('command')
            if not isinstance(command, str):
                continue
            parts = _split_command(command)
            if not parts or parts[0] != spec['program']:
                continue
            arguments = parts[1:]
            if arguments == spec['arguments'] and _command_executed(event):
                return {'status': 'supported', 'reason': 'command_succeeded', **base,
                        'matched': spec['text'], 'command': command, 'program': spec['program'],
                        'arguments': list(arguments), 'returncode': event.get('returncode'),
                        'result': event.get('output') or ''}
            if arguments != spec['arguments'] and _command_executed(event):
                contrary = {'command': command, 'program': spec['program'], 'arguments': arguments,
                            'prescribed': spec['text'], 'returncode': event.get('returncode'),
                            'result': event.get('output') or ''}
            elif failed is None:
                failed = {'command': command, 'program': spec['program'], 'arguments': arguments,
                          'prescribed': spec['text'], 'returncode': event.get('returncode'),
                          'result': event.get('output') or ''}
    code = _code_judgment(anchors, operation, artifact or '', workspace_baseline, workspace_baseline_status,
                          next_workspace_baseline, next_workspace_baseline_status, later)
    if code is not None and code['reason'] == 'code_change_applied':
        return {'status': 'supported', **base, **code}
    if contrary is not None:
        return {'status': 'unsupported', 'reason': 'contrary_arguments', **base, **contrary, 'matched': None}
    if failed is not None:
        return {'status': 'unknown', 'reason': 'command_not_executed', **base, **failed}
    if code is not None:
        return {'status': 'unknown', **base, **code}
    mention = _non_adopting_mention(artifact, commands, anchors)
    if mention is not None:
        return {'status': 'unknown', 'reason': 'mention_is_not_adoption', 'detail': mention, **base}
    if not later and not (artifact or '').strip():
        return {'status': 'unknown', 'reason': 'no_behavior_after_expand', **base}
    return {'status': 'unknown', 'reason': 'prescribed_action_not_observed', **base}


def explicit_action_evidence(events, operation, artifact, *, leaf_id, leaf_version,
                             workspace_baseline='', workspace_baseline_status='captured'):
    """Judge a prescribed action without treating the session as a natural disclosure.

    The session starts from the rollout's fixed base, so the initial diff is empty
    unless the caller supplies another captured baseline.
    """
    evidence = action_evidence(
        events, operation, artifact, expand_sequence=-1, leaf_id=leaf_id, leaf_version=leaf_version,
        opened_naturally=True, opened_version=leaf_version,
        workspace_baseline=workspace_baseline, workspace_baseline_status=workspace_baseline_status,
    )
    evidence['opened_naturally'] = False
    evidence['explicit_disclosure'] = True
    evidence['opened_version'] = None
    return evidence


def revise_route_text(tree, node_id, *, summary=None, body=None, secrets=()):
    """Replace the summary or body of one L0 contract or L1 check. Leaf text stays out."""
    node = tree.nodes.get(node_id)
    if node is None or node.kind not in ('contract', 'check'):
        raise ValueError('route revision must target a contract or a check')
    if (node.kind == 'contract' and node.level != 0) or (node.kind == 'check' and node.level != 1):
        raise ValueError('route revision must target a contract or a check')
    new_summary = node.summary if summary is None else _text(summary, 'route summary')
    new_body = node.body if body is None else _text(body, 'route body')
    if new_summary == node.summary and new_body == node.body:
        raise ValueError('route revision did not change the navigation text')
    exposed = new_summary + '\n' + new_body
    for secret in secrets:
        text = secret.strip() if isinstance(secret, str) else ''
        if text and text in exposed:
            raise ValueError('parent node exposes candidate text')
    nodes = {item_id: _mapping(item) for item_id, item in tree.nodes.items()}
    nodes[node_id]['summary'] = new_summary
    nodes[node_id]['body'] = new_body
    document = {'schema': 1, 'id': tree.id, 'root': tree.root, 'nodes': nodes}
    validate_tree(document)
    return document


_HUNK_HEADER = re.compile(r'^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$')
_SCOPE_NAME = re.compile(r'^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b')


def _scope_name(text):
    match = _SCOPE_NAME.match(text or '')
    return match.group(1) if match else None


def _code_key(body):
    return re.sub(r'\s+', ' ', _code_portion(body).strip())


def _has_trailing_comment(body):
    code, separator, comment = (body or '').partition('#')
    if not separator:
        code, separator, comment = (body or '').partition('//')
    return bool(separator) and bool(comment.strip()) and bool(code.strip())


def _site(scope, line_no):
    if scope:
        return scope
    if line_no:
        return f'line {line_no}'
    return None


def _iter_hunks(diff):
    path = None
    hunk = None
    for raw in (diff or '').splitlines():
        if raw.startswith('+++ '):
            path = _diff_path(raw)
            continue
        if raw.startswith('@@'):
            if hunk is not None:
                yield hunk
            match = _HUNK_HEADER.match(raw)
            hunk = {'path': path, 'header': match.group(3).strip() if match else '',
                    'new_start': int(match.group(2)) if match else 1, 'lines': []}
            continue
        if hunk is not None:
            hunk['lines'].append(raw)
    if hunk is not None:
        yield hunk


def _diff_facts(diff, anchors, operation):
    """Added implementations, non-adopting mentions, and comment-only edits.

    A trailing comment on an existing assignment is not a new implementation.
    The same assignment added in another function is. A diff with no hunks
    cannot separate those, so an implementing-looking line stays unresolved.
    """
    text = diff or ''
    if not text.strip():
        return {'implemented': [], 'mentions': [], 'unchanged': [], 'resolved': True}
    hunks = list(_iter_hunks(text))
    if not hunks:
        found = _classified_changes(text, anchors, operation)
        if any(kind == 'implemented' for kind, _path, _body, _anchor in found):
            return {'implemented': [], 'mentions': [], 'unchanged': [], 'resolved': False}
        return {'implemented': [], 'mentions': [
            {'kind': kind, 'path': path, 'body': body, 'anchor': anchor}
            for kind, path, body, anchor in found
        ], 'unchanged': [], 'resolved': True}
    implemented, mentions, unchanged = [], [], []
    for hunk in hunks:
        removed_keys = []
        added = []
        scope = _scope_name(hunk['header'])
        new_line = hunk['new_start']
        for raw in hunk['lines']:
            if raw.startswith('\\'):
                continue
            if raw.startswith('-'):
                body = raw[1:]
                key = _code_key(body)
                if key:
                    removed_keys.append(key)
                name = _scope_name(body)
                if name:
                    scope = name
                continue
            if raw.startswith('+'):
                body = raw[1:]
                name = _scope_name(body)
                if name:
                    scope = name
                added.append({'body': body, 'line': new_line, 'scope': scope, 'path': hunk['path']})
                new_line += 1
                continue
            body = raw[1:] if raw.startswith(' ') else raw
            name = _scope_name(body)
            if name:
                scope = name
            new_line += 1
        available = {}
        for key in removed_keys:
            available[key] = available.get(key, 0) + 1
        order = sorted(range(len(added)), key=lambda index: 0 if _has_trailing_comment(added[index]['body']) else 1)
        paired = set()
        for index in order:
            key = _code_key(added[index]['body'])
            if key and available.get(key, 0) > 0:
                available[key] -= 1
                paired.add(index)
                if any(anchor in key for anchor in anchors):
                    item = added[index]
                    unchanged.append({'path': item['path'], 'body': item['body'].strip(), 'line': item['line'],
                                      'location': _site(item['scope'], item['line']), 'change': item['body'].strip()})
        for index, item in enumerate(added):
            if index in paired:
                continue
            classes = [(kind, anchor) for kind, anchor in (
                (_classify_line(item['path'], item['body'], anchor, operation), anchor) for anchor in anchors) if kind]
            if not classes:
                continue
            kind = 'implemented' if any(found == 'implemented' for found, _anchor in classes) else classes[0][0]
            anchor = next(candidate for found, candidate in classes if found == kind)
            record = {'kind': kind, 'path': item['path'], 'body': item['body'].strip(), 'anchor': anchor,
                      'line': item['line'], 'location': _site(item['scope'], item['line']),
                      'change': item['body'].strip()}
            (implemented if kind == 'implemented' else mentions).append(record)
    return {'implemented': implemented, 'mentions': mentions, 'unchanged': unchanged, 'resolved': True}


def _placed(item):
    return {'reason': 'code_change_applied', 'matched': item['anchor'], 'path': item['path'],
            'added': item['body'], 'line': item['line'], 'location': item['location'], 'change': item['change']}


def _substantive_prod_edits(diff, operation):
    """Non-comment, non-test substantive production code changes with unified diff hunks."""
    text = diff or ''
    if not text.strip():
        return {'edits': [], 'resolved': True}
    hunks = list(_iter_hunks(text))
    if not hunks:
        return {'edits': [], 'resolved': False}
    allow_test = bool(re.search(r'regression test|回归测试', operation or '', re.I))
    edits = []
    for hunk in hunks:
        path = hunk['path']
        if not path or (_is_test_path(path) and not allow_test):
            continue
        removed = []
        added = []
        scope = _scope_name(hunk['header'])
        new_line = hunk['new_start']
        for raw in hunk['lines']:
            if raw.startswith('\\'):
                continue
            if raw.startswith('-'):
                body = raw[1:]
                key = _code_key(body)
                if key:
                    removed.append({'body': body, 'key': key, 'line': new_line, 'scope': scope, 'path': path})
                name = _scope_name(body)
                if name:
                    scope = name
                continue
            if raw.startswith('+'):
                body = raw[1:]
                name = _scope_name(body)
                if name:
                    scope = name
                added.append({'body': body, 'line': new_line, 'scope': scope, 'path': path})
                new_line += 1
                continue
            body = raw[1:] if raw.startswith(' ') else raw
            name = _scope_name(body)
            if name:
                scope = name
            new_line += 1
        available = {}
        for item in removed:
            available[item['key']] = available.get(item['key'], 0) + 1
        order = sorted(range(len(added)), key=lambda idx: 0 if _has_trailing_comment(added[idx]['body']) else 1)
        paired = set()
        for idx in order:
            key = _code_key(added[idx]['body'])
            if key and available.get(key, 0) > 0:
                available[key] -= 1
                paired.add(idx)
        hunk_adds = []
        for idx, item in enumerate(added):
            if idx in paired:
                continue
            if _is_comment_line(item['body']) or not _code_key(item['body']):
                continue
            hunk_adds.append({
                'kind': 'add', 'path': item['path'], 'body': item['body'].strip(),
                'line': item['line'], 'location': _site(item['scope'], item['line']),
                'change': item['body'].strip(),
            })
        edits.extend(hunk_adds)
        if not hunk_adds:
            rem_left = dict(available)
            for item in removed:
                if rem_left.get(item['key'], 0) > 0 and not _is_comment_line(item['body']):
                    rem_left[item['key']] -= 1
                    edits.append({
                        'kind': 'del', 'path': item['path'], 'body': item['body'].strip(),
                        'line': item['line'], 'location': _site(item['scope'], item['line']),
                        'change': '-' + item['body'].strip(),
                    })
    return {'edits': edits, 'resolved': True}


def _prose_code_judgment(operation, artifact, baseline, baseline_status, next_baseline, next_status):
    """For prose-only rules without literal backticks, require a new post-disclosure production edit."""
    if not (artifact or '').strip():
        return None
    if baseline_status != 'captured' or not isinstance(baseline, str):
        return {'reason': 'workspace_baseline_unavailable', 'matched': None}
    if next_status is not None and next_status != 'captured':
        return {'reason': 'workspace_baseline_unavailable', 'matched': None}
    base = _substantive_prod_edits(baseline, operation)
    final = _substantive_prod_edits(artifact, operation)
    if not base['resolved'] or not final['resolved']:
        return None
    base_keys = {(item['kind'], item['path'], item['body']) for item in base['edits']}
    if next_status == 'captured':
        during = _substantive_prod_edits(next_baseline, operation)
        if not during['resolved']:
            return None
        window_keys = {(item['kind'], item['path'], item['body']) for item in during['edits']} - base_keys
        retained = [item for item in final['edits'] if (item['kind'], item['path'], item['body']) in window_keys]
    else:
        retained = [item for item in final['edits'] if (item['kind'], item['path'], item['body']) not in base_keys]
    if retained:
        item = retained[0]
        return {'reason': 'prose_code_change_applied', 'matched': 'post_disclosure_production_edit',
                'path': item['path'], 'added': item['body'], 'line': item['line'],
                'location': item['location'], 'change': item['change']}
    if base_keys and any((item['kind'], item['path'], item['body']) in base_keys for item in final['edits']):
        return {'reason': 'preexisting_change', 'matched': None}
    return None


def _code_judgment(anchors, operation, artifact, baseline, baseline_status, next_baseline, next_status, later):
    """Implementation retained after disclosure, or a specific reason that it was not."""
    if not anchors:
        return None
    if baseline_status != 'captured' or not isinstance(baseline, str):
        return {'reason': 'workspace_baseline_unavailable', 'matched': None}
    if next_status is not None and next_status != 'captured':
        return {'reason': 'workspace_baseline_unavailable', 'matched': None}
    base = _diff_facts(baseline, anchors, operation)
    final = _diff_facts(artifact, anchors, operation)
    if not base['resolved'] or not final['resolved']:
        return {'reason': 'implementation_unresolved', 'matched': None}
    base_impl = {(item['path'], item['body']) for item in base['implemented']}
    if next_status == 'captured':
        during_facts = _diff_facts(next_baseline, anchors, operation)
        if not during_facts['resolved']:
            return {'reason': 'implementation_unresolved', 'matched': None}
        during = {(item['path'], item['body']) for item in during_facts['implemented']} - base_impl
        retained = [item for item in final['implemented'] if (item['path'], item['body']) in during]
    else:
        retained = [item for item in final['implemented'] if (item['path'], item['body']) not in base_impl]
    if retained:
        return _placed(retained[0])
    if base_impl and any((item['path'], item['body']) in base_impl for item in final['implemented']):
        return {'reason': 'preexisting_change', 'matched': None}
    if final['unchanged']:
        item = final['unchanged'][0]
        return {'reason': 'implementation_unchanged', 'matched': None, 'path': item['path'],
                'line': item['line'], 'location': item['location'], 'change': item['change']}
    mentions = [(item['kind'], item['path'], item['body'], item['anchor']) for item in final['mentions']
                if (item['path'], item['body']) not in {(prior['path'], prior['body']) for prior in base['mentions']}]
    detail = _mention_detail(mentions)
    if detail is not None:
        return {'reason': 'mention_is_not_adoption', 'detail': detail, 'matched': None}
    removed = _removed_lines(artifact)
    base_removed = {(path, body.strip()) for path, body in _removed_lines(baseline)}
    if any(anchor in body and (path, body.strip()) not in base_removed
           for path, body in removed for anchor in anchors):
        return {'reason': 'mention_is_not_adoption', 'detail': 'deleted_line', 'matched': None}
    printed = False
    for event in later:
        for _path, body in _added_lines(event.get('output') or ''):
            if any(anchor in body for anchor in anchors):
                printed = True
    if printed:
        return {'reason': 'change_not_submitted', 'matched': None}
    return None


def _mention_detail(mentions):
    for detail in ('string', 'test_file', 'comment', 'not_test'):
        if any(kind == detail for kind, _path, _body, _anchor in mentions):
            return detail
    return None


def _baseline_at(events, sequence):
    for event in events or []:
        if event.get('kind') == 'expand' and event.get('sequence') == sequence:
            return event.get('workspace_baseline_status') or 'unavailable', event.get('workspace_baseline')
    return 'unavailable', None


def _adopted_expand(disclosure):
    return {'session': disclosure.get('session'), 'leaf_id': disclosure.get('leaf_id'),
            'version': disclosure.get('version'), 'sequence': disclosure.get('sequence'),
            'observation': disclosure.get('observation'), 'check_sequence': disclosure.get('check_sequence')}


def _window_audit(disclosure, evidence):
    record = _adopted_expand(disclosure)
    record['status'] = evidence.get('status')
    record['reason'] = evidence.get('reason')
    for key in ('command', 'arguments', 'returncode', 'prescribed'):
        if evidence.get(key) is not None:
            record[key] = evidence.get(key)
    return record


def evidence_for_disclosures(events, operation, artifact, disclosures, *, leaf_id, leaf_version):
    """Judge each disclosure of this leaf and version, then adopt the first one that holds.

    An earlier window that ran the right program with the wrong arguments does not
    hide a later window that runs the prescribed action. That contrary record stays
    on the receipt for audit. A trajectory with only the wrong action stays unsupported.
    """
    eligible = [item for item in disclosures or []
                if item.get('status') == 'supported' and item.get('leaf_id') == leaf_id
                and item.get('version') == leaf_version]
    if not eligible:
        return action_evidence(events, operation, artifact, expand_sequence=0, leaf_id=leaf_id,
                               leaf_version=leaf_version, opened_naturally=False, opened_version=None)
    fallback = None
    contrary = None
    audit = []
    for index, disclosure in enumerate(eligible):
        end = eligible[index + 1].get('sequence') if index + 1 < len(eligible) else None
        status, baseline = _baseline_at(events, disclosure.get('sequence'))
        next_status = next_baseline = None
        if end is not None:
            next_status, next_baseline = _baseline_at(events, end)
        evidence = action_evidence(
            events, operation, artifact, expand_sequence=disclosure.get('sequence') or 0,
            leaf_id=leaf_id, leaf_version=leaf_version, opened_naturally=True,
            opened_version=disclosure.get('version'), window_end=end,
            workspace_baseline=baseline, workspace_baseline_status=status,
            next_workspace_baseline=next_baseline, next_workspace_baseline_status=next_status,
        )
        evidence['check_observation'] = disclosure.get('observation')
        evidence['check_sequence'] = disclosure.get('check_sequence')
        evidence['expand_session'] = disclosure.get('session')
        if evidence['status'] == 'supported':
            evidence['adopted_expand'] = _adopted_expand(disclosure)
            if audit:
                evidence['audit'] = audit
            return evidence
        if evidence['status'] == 'unsupported':
            audit.append(_window_audit(disclosure, evidence))
            if contrary is None:
                evidence['judged_expand'] = _adopted_expand(disclosure)
                contrary = evidence
            continue
        if fallback is None:
            evidence['judged_expand'] = _adopted_expand(disclosure)
            fallback = evidence
    if contrary is not None:
        return contrary
    return fallback


def _non_adopting_mention(artifact, commands, anchors):
    """A comment, a deleted line, or a bare action name does not show that the strategy was applied."""
    names = [item for spec in commands for item in (spec['text'], spec['program'])] + list(anchors)
    comments, deleted, added = [], [], []
    for raw in (artifact or '').splitlines():
        if raw.startswith('+++ ') or raw.startswith('--- ') or raw.startswith('@@'):
            continue
        if raw.startswith('+'):
            body = raw[1:]
            (comments if _is_comment_line(body) else added).append(body)
        elif raw.startswith('-'):
            deleted.append(raw[1:])
    def hits(lines):
        return any(name and name in line for line in lines for name in names)
    if hits(comments):
        return 'comment'
    if hits(deleted) and not any(_code_contains(line, anchor) for line in added for anchor in anchors):
        return 'deleted_line'
    if commands and any(spec['program'] in line for line in added for spec in commands):
        return 'name_only'
    return None


def _check_observations(tree, events):
    """Successful, classifiable check visits. Sequence numbers belong to this route only."""
    found = []
    for event in events or []:
        if event.get('kind') != 'environment' or event.get('returncode') != 0:
            continue
        if event.get('node_after') != event.get('node_before'):
            continue
        node = tree.nodes.get(event.get('node_before'))
        if node is None or node.kind != 'check' or not node.outcomes:
            continue
        if not _same_command(event.get('command'), node.check_command):
            continue
        classified = _classify_output(event.get('output') or '', node.outcomes)
        if classified is None:
            continue
        observation, child = classified
        found.append({'check': node.id, 'observation': observation, 'child': child,
                      'sequence': event.get('sequence'), 'output': event.get('output'),
                      'command': event.get('command'), 'node': node})
    for node in tree.nodes.values():
        if node.kind != 'check' or node.outcomes or not node.counter_command:
            continue
        for visit in _environment_visits(events, node.id):
            classified = _counter_classification(node, visit)
            if classified is None:
                continue
            observation, child, event = classified
            found.append({'check': node.id, 'observation': observation, 'child': child,
                          'sequence': event.get('sequence'), 'output': event.get('output'),
                          'command': event.get('command'), 'node': node})
    found.sort(key=lambda item: item.get('sequence') or 0)
    return found


def grounded_mount(tree, results, source_rollout):
    """Mount only from the failure rollout that supplied M0. Other routes do not vote."""
    receipt = {'rollout': source_rollout, 'check': None, 'observation': None, 'sequence': None,
               'command': None, 'output': None, 'candidates': []}
    source = next((item for item in results or [] if item.get('rollout') == source_rollout), None)
    if source is None:
        return {'mount': None, 'reason': 'source_rollout_missing', **receipt}
    seen = _check_observations(tree, source.get('tree_navigation') or [])
    receipt['candidates'] = [{'check': item['check'], 'observation': item['observation'],
                              'sequence': item['sequence']} for item in seen]
    mechanism_seen = [item for item in seen if item['node'].role != 'infra_probe']
    infra_seen = [item for item in seen if item['node'].role == 'infra_probe']
    usable = []
    for item in mechanism_seen:
        node = item['node']
        parents = [parent for parent in tree.nodes.values() if node.id in parent.children]
        previous = tree.nodes.get(item['child'])
        if len(parents) == 1 and parents[0].level == 0 and previous is not None and previous.kind == 'skill':
            usable.append((item, parents[0], previous))
    distinct = {(item['check'], item['observation']) for item in mechanism_seen}
    if len(distinct) > 1:
        return {'mount': None, 'reason': 'source_rollout_mounts_disagree', **receipt}
    if not usable:
        reason = 'only_infra_probes_observed' if infra_seen else 'source_rollout_has_no_classifiable_observation'
        return {'mount': None, 'reason': reason, **receipt}
    item, parent, previous = usable[-1]
    outcomes = []
    for observation, child, match in _declared_outcomes(item['node']):
        target = CANDIDATE if observation == item['observation'] else child
        outcomes.append(OutcomeMount(observation, target, match))
    mount = CheckMount(
        parent_id=parent.id, check_id=item['node'].id, title=item['node'].title, summary=item['node'].summary,
        body=item['node'].body, command=item['node'].check_command or item['node'].counter_command,
        outcomes=tuple(outcomes), alternates=(),
        parent_summary_note='', parent_body_note='',
        candidate_title=previous.title, candidate_summary=previous.summary,
    )
    return {'mount': mount, 'reason': 'source_observation', 'observation': item['observation'],
            'previous_child': previous.id, 'sequence': item['sequence'], 'output': item['output'],
            'node': item['node'].id, 'rollout': source_rollout, 'check': item['node'].id,
            'command': item['command'], 'candidates': receipt['candidates']}


def _branch_child(check_map, observation):
    outcomes = check_map.get('outcomes')
    if outcomes:
        for item in outcomes:
            if item.get('observation') == observation:
                return item.get('child')
        return None
    if observation in ('count_increased', 'count_unchanged'):
        return check_map.get(observation)
    return None


def _assign_branch(check_map, observation, leaf_id):
    outcomes = check_map.get('outcomes')
    if outcomes:
        for item in outcomes:
            if item.get('observation') == observation:
                item['child'] = leaf_id
        check_map['children'] = [item['child'] for item in outcomes]
        return
    if observation in ('count_increased', 'count_unchanged') and observation in check_map:
        check_map[observation] = leaf_id
        check_map['children'] = [check_map['count_increased'], check_map['count_unchanged']]


def _clean_meta_line(text, limit):
    cleaned = ' '.join(re.sub(r'[\r\n]+', ' ', str(text or '')).split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    window = cleaned[:limit]
    space = window.rfind(' ')
    return (window[:space] if space >= 16 else window).strip()


def _adopted_leaf_meta(mechanism, fallback_title, fallback_summary):
    match = re.match(r'^\s*-\s*\*\*([^*]+?)(?::)?\*\*', mechanism.candidate_skill_bullet or '')
    raw_title = match.group(1) if match else (mechanism.category or '')
    title = _clean_meta_line(raw_title, 100).strip(' :*') or fallback_title
    summary = _clean_meta_line(mechanism.trigger_conditions or mechanism.applicability_boundary or '', 240)
    return title, summary or fallback_summary


def _staged_open_topic_title(mechanism):
    """Short category label for temporary L0->L2 staging without leaking candidate rules."""
    category = _clean_meta_line(mechanism.category or '', 60).strip(' :*')
    if not category:
        return 'Cross path candidate'
    secret = (mechanism.invariant_behavior or '').strip()
    bullet = (mechanism.candidate_skill_bullet or '').strip()
    if (secret and secret in category) or (bullet and bullet in category):
        return 'Cross path candidate'
    return category


def adopt_verified_leaf(tree, grounded, mechanism, accepted):
    """Return the next official document, or None when that leaf version is already mounted."""
    mount = grounded['mount']
    leaf_id = candidate_leaf_id(mechanism.mechanism_id)
    premise, operation, verification = candidate_texts(mechanism)
    version = content_version(premise, operation, verification)
    previous = grounded['previous_child']
    accepted = dict(accepted or {})
    if previous in accepted and previous != leaf_id:
        raise ValueError('verified leaf occupies this outcome')
    nodes = {node_id: _mapping(node) for node_id, node in tree.nodes.items()}
    current = nodes.get(leaf_id)
    same_text = (current is not None and current.get('premise') == premise
                 and current.get('operation') == operation and current.get('verification') == verification)
    occupant = _branch_child(nodes[mount.check_id], grounded['observation'])
    if occupant is not None and occupant in accepted and occupant != leaf_id:
        raise ValueError('verified leaf occupies this outcome')
    already = same_text and occupant == leaf_id
    if already and accepted.get(leaf_id) == version:
        return None
    if leaf_id in nodes and leaf_id != previous and not same_text and leaf_id in accepted:
        raise ValueError('verified leaf occupies this outcome')
    _assign_branch(nodes[mount.check_id], grounded['observation'], leaf_id)
    if previous != leaf_id:
        nodes.pop(previous, None)
    title, summary = _adopted_leaf_meta(mechanism, mount.candidate_title, mount.candidate_summary)
    nodes[leaf_id] = {
        'level': 2, 'kind': 'skill', 'title': title, 'summary': summary,
        'premise': premise, 'operation': operation, 'verification': verification,
    }
    document = {'schema': 1, 'id': tree.id, 'root': tree.root, 'nodes': nodes}
    validate_tree(document)
    accepted[leaf_id] = version
    return {'document': document, 'leaf_id': leaf_id, 'version': version, 'accepted_leaves': accepted,
            'replaced': previous}


def _mechanism_secrets(mechanism):
    premise, operation, verification = candidate_texts(mechanism)
    return [text.strip() for text in (
        mechanism.trigger_conditions, mechanism.applicability_boundary, mechanism.invariant_behavior,
        mechanism.candidate_skill_bullet, mechanism.check, premise, operation, verification,
    ) if isinstance(text, str) and text.strip()]


def _public_strings(value):
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _public_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _public_strings(item)


def _reject_exposed(nodes, secrets):
    exposed = '\n'.join(text for node in nodes for text in _public_strings(node))
    for secret in secrets:
        if secret and secret in exposed:
            raise ValueError('parent node exposes candidate text')


def _require_mechanism(mechanism):
    from rsi.expansion.mechanism import Mechanism
    if not isinstance(mechanism, Mechanism):
        raise TypeError('candidate leaf requires a Mechanism')
    for label, value in (('trigger_conditions', mechanism.trigger_conditions),
                         ('applicability_boundary', mechanism.applicability_boundary),
                         ('invariant_behavior', mechanism.invariant_behavior),
                         ('candidate_skill_bullet', mechanism.candidate_skill_bullet),
                         ('check', mechanism.check)):
        _require_leaf_text(value, label)
    return candidate_texts(mechanism)


def _document(tree, nodes):
    document = {'schema': 1, 'id': tree.id, 'root': tree.root, 'nodes': nodes}
    validate_tree(document)
    return document


def can_revise_open_leaf(tree, leaf_id, accepted):
    """Only locally verified, run-owned leaves can be rewritten in place."""
    node = tree.nodes.get(leaf_id)
    return (
        node is not None and node.kind == 'skill'
        and node.calibration.get('provisional') is True
        and node.calibration.get('cross_path_verified') is not True
        and not any(p.kind == 'check' and leaf_id in p.children for p in tree.nodes.values())
        and (accepted or {}).get(leaf_id)
        == content_version(node.premise, node.operation, node.verification, node.exclusions)
    )


def materialize_open_leaf(tree, parent_id, mechanism, accepted, *, title, summary,
                          provenance=None, calibration=None, revise_leaf_id=None):
    """Add a leaf under the root or version an existing provisional leaf in place."""
    premise, operation, verification = _require_mechanism(mechanism)
    parent = tree.nodes.get(parent_id)
    if parent is None or parent.level != 0 or parent.kind != 'contract':
        raise ValueError('open leaf mounts under a level-0 contract')
    title = _text(title, 'title')
    summary = _text(summary, 'summary')
    provenance = {} if provenance is None else _metadata(parent_id, 'provenance', provenance)
    calibration = {} if calibration is None else _metadata(parent_id, 'calibration', calibration)
    leaf_id = revise_leaf_id or candidate_leaf_id(mechanism.mechanism_id)
    accepted = dict(accepted or {})
    current = tree.nodes.get(leaf_id)
    exclusions = ()
    if revise_leaf_id is not None:
        if not can_revise_open_leaf(tree, leaf_id, accepted):
            raise ValueError('Self-Refine can only revise a current provisional open leaf')
        exclusions = current.exclusions
        operation = f'NODE_BODY {leaf_id}' + operation[operation.index('\n'):]
        provenance = {
            **provenance,
            **{field: current.provenance[field] for field in ('facet', 'secondary_facet')
               if field in current.provenance},
            'self_refine_previous_version': accepted[leaf_id],
        }
        calibration = dict(current.calibration)
    version = content_version(premise, operation, verification, exclusions)
    if revise_leaf_id is not None and accepted[leaf_id] == version:
        return None
    if revise_leaf_id is None and current is not None:
        same = (current.kind == 'skill' and current.premise == premise and current.operation == operation
                and current.verification == verification and not current.exclusions
                and leaf_id in parent.children)
        if not same:
            raise ValueError('candidate leaf id collides with the official tree')
        if accepted.get(leaf_id) == version:
            return None
        document = _document(tree, {node_id: _mapping(node) for node_id, node in tree.nodes.items()})
        accepted[leaf_id] = version
        return {'document': document, 'leaf_id': leaf_id, 'version': version, 'accepted_leaves': accepted}
    nodes = {node_id: _mapping(node) for node_id, node in tree.nodes.items()}
    if revise_leaf_id is None:
        nodes[parent_id]['children'] = list(nodes[parent_id]['children']) + [leaf_id]
    nodes[leaf_id] = {
        'level': 2, 'kind': 'skill', 'title': title, 'summary': summary,
        'premise': premise, 'operation': operation, 'verification': verification,
    }
    if provenance:
        nodes[leaf_id]['provenance'] = provenance
    if calibration:
        nodes[leaf_id]['calibration'] = calibration
    if exclusions:
        nodes[leaf_id]['exclusions'] = list(exclusions)
    parents = [node for node in nodes.values()
               if leaf_id in node.get('children', ()) or leaf_id in node.get('see_also', ())]
    # A navigation route may repeat the trigger or applicability boundary verbatim.
    # Keep the actual solution and verification private until the leaf is opened.
    _reject_exposed([n for n in parents if n['kind'] != 'route'], _mechanism_secrets(mechanism))
    _reject_exposed([n for n in parents if n['kind'] == 'route'],
                    [mechanism.invariant_behavior, mechanism.candidate_skill_bullet, verification])
    document = _document(tree, nodes)
    accepted[leaf_id] = version
    return {'document': document, 'leaf_id': leaf_id, 'version': version, 'accepted_leaves': accepted}


def stage_open_leaf_tree(official, mechanism, destination):
    """Write one temporary L0 to L2 candidate. The official tree file stays unread for writes."""
    destination = Path(destination)
    source = Path(official.source).resolve() if official.source else None
    protected = {item for item in (source, (ROOT / _OFFICIAL_POINTER).resolve()) if item is not None}
    if destination.resolve() in protected:
        raise ValueError('refusing to overwrite the official skill tree')
    before = Path(official.source).read_bytes() if official.source else None
    adopted = materialize_open_leaf(
        official, official.root, mechanism, {},
        title=_staged_open_topic_title(mechanism),
        summary='A candidate recorded directly under the contract.',
    )
    if adopted is None:
        raise ValueError('open leaf is already present')
    if before is not None and Path(official.source).read_bytes() != before:
        raise RuntimeError('official skill tree changed during verification')
    document = dict(adopted['document'])
    temp_id = f'{official.id}-open'
    if not _ID.fullmatch(temp_id):
        raise ValueError('temporary tree id is not a stable token')
    document['id'] = temp_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(
        document, allow_unicode=True, sort_keys=False, width=10**9), encoding='utf-8', newline='\n')
    loaded = load_tree(destination)
    if loaded.nodes[adopted['leaf_id']].level != 2 or adopted['leaf_id'] not in loaded.nodes[loaded.root].children:
        raise ValueError('temporary tree did not hang the open leaf')
    for node_id, node in official.nodes.items():
        if node_id == official.root:
            continue
        if loaded.nodes[node_id] != node:
            raise ValueError(f'temporary tree changed official node {node_id}')
    return {'path': destination, 'leaf_id': adopted['leaf_id'], 'version': adopted['version'],
            'tree_id': loaded.id}


def narrow_verified_leaf(tree, leaf_id, exclusion, accepted):
    """Append one counterexample to a leaf and refresh its registered version."""
    node = tree.nodes.get(leaf_id)
    if node is None or node.kind != 'skill':
        raise ValueError('exclusion narrows a level-2 leaf')
    if not isinstance(exclusion, str) or not exclusion.strip() or '\n' in exclusion or '\r' in exclusion:
        raise ValueError('exclusion must be non-empty text')
    text = exclusion.strip()
    accepted = dict(accepted or {})
    if text in node.exclusions:
        version = content_version(node.premise, node.operation, node.verification, node.exclusions)
        if accepted.get(leaf_id) == version:
            return None
        raise ValueError('accepted leaf version does not match the stored exclusions')
    exclusions = node.exclusions + (text,)
    version = content_version(node.premise, node.operation, node.verification, exclusions)
    nodes = {node_id: _mapping(item) for node_id, item in tree.nodes.items()}
    nodes[leaf_id]['exclusions'] = list(exclusions)
    document = _document(tree, nodes)
    accepted[leaf_id] = version
    return {'document': document, 'leaf_id': leaf_id, 'version': version, 'accepted_leaves': accepted,
            'exclusions': exclusions}


def split_direct_leaf(tree, parent_id, existing_leaf_id, mechanism, mount, accepted):
    """Replace one L0 to L2 edge with a discriminative check and a new sibling leaf."""
    premise, operation, verification = _require_mechanism(mechanism)
    if not isinstance(mount, CheckMount):
        raise TypeError('candidate mounting requires a CheckMount')
    parent = tree.nodes.get(parent_id)
    leaf = tree.nodes.get(existing_leaf_id)
    if parent is None or parent.level != 0 or parent.kind != 'contract':
        raise ValueError('split starts from a level-0 contract')
    if leaf is None or leaf.kind != 'skill' or existing_leaf_id not in parent.children:
        raise ValueError('split retargets a direct level-2 leaf')
    if not _ID.fullmatch(mount.check_id):
        raise ValueError('check id must be a stable token')
    if mount.check_id in tree.nodes:
        raise ValueError('split check id collides with the official tree')
    command = _read_only_check_command(mount.check_id, mount.command)
    leaf_id = candidate_leaf_id(mechanism.mechanism_id)
    if leaf_id in tree.nodes or leaf_id in (existing_leaf_id, mount.check_id):
        raise ValueError('candidate leaf id collides with the official tree')
    if not mount.outcomes or len(mount.outcomes) < 2:
        raise ValueError('a discriminative check needs at least two outcomes')
    preserved = content_version(leaf.premise, leaf.operation, leaf.verification, leaf.exclusions)
    accepted = dict(accepted or {})
    if existing_leaf_id in accepted and accepted[existing_leaf_id] != preserved:
        raise ValueError('accepted leaf version does not match the stored leaf')
    resolved = []
    seen_observations = set()
    seen_children = set()
    candidate_seen = 0
    kept_seen = 0
    for outcome in mount.outcomes:
        if not isinstance(outcome, OutcomeMount):
            raise TypeError('outcomes require OutcomeMount values')
        if outcome.child == CANDIDATE:
            child = leaf_id
            candidate_seen += 1
        elif outcome.child == existing_leaf_id:
            child = existing_leaf_id
            kept_seen += 1
        else:
            raise ValueError('split outcomes must keep the existing leaf or name the candidate')
        if outcome.observation in seen_observations or child in seen_children:
            raise ValueError('observations and branches must be unique')
        if not isinstance(outcome.observation, str) or not _COMMAND.fullmatch(outcome.observation):
            raise ValueError('observation names and leaf ids must be stable tokens')
        try:
            re.compile(outcome.match)
        except re.error as exc:
            raise ValueError(f'outcome {outcome.observation} has an invalid match') from exc
        seen_observations.add(outcome.observation)
        seen_children.add(child)
        resolved.append((outcome.observation, child, outcome.match))
    if candidate_seen != 1 or kept_seen != 1:
        raise ValueError('a split needs the existing leaf and one candidate outcome')
    version = content_version(premise, operation, verification)
    nodes = {node_id: _mapping(node) for node_id, node in tree.nodes.items()}
    nodes[parent_id]['children'] = [mount.check_id if child == existing_leaf_id else child
                                    for child in nodes[parent_id]['children']]
    nodes[mount.check_id] = {
        'level': 1, 'kind': 'check', 'title': _text(mount.title, 'check title'),
        'summary': _text(mount.summary, 'check summary'), 'body': _text(mount.body, 'check body'),
        'check_command': command,
        'outcomes': [{'observation': observation, 'child': child, 'match': match}
                     for observation, child, match in resolved],
        'children': [child for _observation, child, _match in resolved],
    }
    nodes[leaf_id] = {
        'level': 2, 'kind': 'skill', 'title': _text(mount.candidate_title, 'candidate title'),
        'summary': _text(mount.candidate_summary, 'candidate summary'),
        'premise': premise, 'operation': operation, 'verification': verification,
    }
    secrets = _mechanism_secrets(mechanism) + [leaf.premise, leaf.operation, leaf.verification, *leaf.exclusions]
    _reject_exposed([nodes[parent_id], nodes[mount.check_id]],
                    [item.strip() for item in secrets if isinstance(item, str) and item.strip()])
    document = _document(tree, nodes)
    loaded = validate_tree(document)
    kept = loaded.nodes[existing_leaf_id]
    if (kept.premise, kept.operation, kept.verification, kept.exclusions, kept.provenance, kept.calibration) != (
            leaf.premise, leaf.operation, leaf.verification, leaf.exclusions, leaf.provenance, leaf.calibration):
        raise ValueError('split changed the existing leaf')
    if content_version(kept.premise, kept.operation, kept.verification, kept.exclusions) != preserved:
        raise ValueError('split changed the existing leaf')
    if existing_leaf_id in accepted and accepted[existing_leaf_id] != preserved:
        raise ValueError('split changed the existing leaf')
    accepted[leaf_id] = version
    return {'document': document, 'leaf_id': leaf_id, 'version': version, 'accepted_leaves': accepted,
            'check_id': mount.check_id, 'existing_leaf_id': existing_leaf_id, 'existing_version': preserved}


def _route_facet_from_id(node_id):
    match = re.fullmatch(r'l1-route-([a-z]+)(?:-[a-z0-9]+)?', str(node_id or ''))
    if not match:
        return ''
    return normalize_facet(match.group(1))


def _route_body(route_id):
    return (
        f'NODE_BODY {route_id}\n'
        '这里按问题域归拢已验证经验，不执行检查命令。\n'
        '先读子节点标题与触发线索判断是否属于当前问题；不属于则 rsi-tree back 换枝，或 rsi-tree other 探索树外。'
    )


def _route_node_mapping(route_id, facet, children):
    title, summary = FACETS[facet]
    return {
        'level': 1,
        'kind': 'route',
        'title': title,
        'summary': summary,
        'body': _route_body(route_id),
        'children': list(children),
    }


def _next_route_id(nodes, facet):
    base = facet_route_id(facet)
    if base not in nodes:
        return base
    for code in range(ord('b'), ord('z') + 1):
        candidate = facet_route_id(facet, chr(code))
        if candidate not in nodes:
            return candidate
    idx = 2
    while True:
        candidate = facet_route_id(facet, str(idx))
        if candidate not in nodes:
            return candidate
        idx += 1


def _find_route_with_capacity(nodes, root_children, facet, max_route_leaves):
    for child_id in root_children:
        node = nodes.get(child_id)
        if not node or node.get('kind') != 'route':
            continue
        if _route_facet_from_id(child_id) != facet:
            continue
        if len(node.get('children') or []) < max_route_leaves:
            return child_id
    return None


def _has_route_for_facet(nodes, root_children, facet):
    return any(
        (nodes.get(cid) or {}).get('kind') == 'route' and _route_facet_from_id(cid) == facet
        for cid in root_children
    )


def regroup_open_leaves(tree, *, min_group=2, max_root_leaves=8, max_route_leaves=12):
    """Pure structural compaction: group direct L0->L2 leaves into static facet routes and wire @see stubs.

    Never alters leaf premise/operation/verification/exclusions, so content_version stays invariant.
    Returns {'document', 'moves', 'see_also_added'} or None when no structural change is needed.
    """
    nodes = {node_id: _mapping(node) for node_id, node in tree.nodes.items()}
    root_children = list(nodes[tree.root]['children'])
    moves = []

    def move_to_facet(leaf_id, facet):
        target_id = _find_route_with_capacity(nodes, root_children, facet, max_route_leaves)
        if target_id is None:
            target_id = _next_route_id(nodes, facet)
            nodes[target_id] = _route_node_mapping(target_id, facet, [leaf_id])
            insert_at = root_children.index(leaf_id)
            root_children.remove(leaf_id)
            root_children.insert(insert_at, target_id)
        else:
            root_children.remove(leaf_id)
            nodes[target_id]['children'].append(leaf_id)
            if 'see_also' in nodes[target_id] and leaf_id in nodes[target_id]['see_also']:
                nodes[target_id]['see_also'] = [x for x in nodes[target_id]['see_also'] if x != leaf_id]
                if not nodes[target_id]['see_also']:
                    nodes[target_id].pop('see_also', None)
        moves.append({'leaf_id': leaf_id, 'to_route': target_id, 'facet': facet})

    # 1. Existing route join: if a facet already has a route under root, merge matching direct leaves into it.
    for leaf_id in list(root_children):
        if nodes[leaf_id].get('kind') != 'skill':
            continue
        facet = normalize_facet((nodes[leaf_id].get('provenance') or {}).get('facet'))
        if facet and _has_route_for_facet(nodes, root_children, facet):
            move_to_facet(leaf_id, facet)

    # 2. Same-facet group formation: >= min_group direct leaves with same facet form a new route.
    direct = [cid for cid in root_children if nodes[cid].get('kind') == 'skill']
    by_facet = {}
    for leaf_id in direct:
        facet = normalize_facet((nodes[leaf_id].get('provenance') or {}).get('facet'))
        if facet:
            by_facet.setdefault(facet, []).append(leaf_id)
    for facet, group in by_facet.items():
        if len(group) >= min_group:
            for leaf_id in group:
                if leaf_id in root_children:
                    move_to_facet(leaf_id, facet)

    # 3. Root fanout cap: if direct leaves still exceed max_root_leaves, move faceted ones then overflow to other.
    direct = [cid for cid in root_children if nodes[cid].get('kind') == 'skill']
    if len(direct) > max_root_leaves:
        for leaf_id in list(direct):
            if len(direct) <= max_root_leaves:
                break
            facet = normalize_facet((nodes[leaf_id].get('provenance') or {}).get('facet'))
            if facet:
                move_to_facet(leaf_id, facet)
                direct.remove(leaf_id)
        for leaf_id in list(direct):
            if len(direct) <= max_root_leaves:
                break
            move_to_facet(leaf_id, 'other')
            direct.remove(leaf_id)

    nodes[tree.root]['children'] = root_children

    # 4. Corpus2Skill-style soft assignment (@see stubs on existing secondary facet routes).
    see_also_added = []
    for leaf_id, leaf_node in nodes.items():
        if leaf_node.get('kind') != 'skill':
            continue
        prov = leaf_node.get('provenance') or {}
        primary_facet = normalize_facet(prov.get('facet'))
        secondary_facet = normalize_facet(prov.get('secondary_facet'))
        if not secondary_facet or secondary_facet == primary_facet:
            continue
        target_id = next(
            (cid for cid in root_children
             if (nodes.get(cid) or {}).get('kind') == 'route'
             and _route_facet_from_id(cid) == secondary_facet),
            None,
        )
        if target_id is None:
            continue
        if leaf_id in (nodes[target_id].get('children') or []):
            continue
        existing_see = list(nodes[target_id].get('see_also') or [])
        if leaf_id in existing_see:
            continue
        existing_see.append(leaf_id)
        nodes[target_id]['see_also'] = existing_see
        see_also_added.append({'leaf_id': leaf_id, 'route': target_id, 'secondary_facet': secondary_facet})

    if not moves and not see_also_added:
        return None
    document = _document(tree, nodes)
    reloaded = validate_tree(document)
    for leaf_id, old_node in tree.nodes.items():
        if old_node.kind != 'skill':
            continue
        new_node = reloaded.nodes[leaf_id]
        if (content_version(old_node.premise, old_node.operation, old_node.verification, old_node.exclusions)
                != content_version(new_node.premise, new_node.operation, new_node.verification, new_node.exclusions)):
            raise ValueError(f'regroup altered leaf content_version for {leaf_id}')
    return {'document': document, 'moves': moves, 'see_also_added': see_also_added}


def commit_tree(output, document, accepted, *, config=None):
    """Single atomic tree commit entry: validate -> optional regroup compaction -> content-addressed dump."""
    tree = validate_tree(document)
    moves = []
    see_also_added = []
    opts = route_options(config) if config is not None else {'enabled': False}
    if opts.get('enabled'):
        try:
            compacted = regroup_open_leaves(
                tree,
                min_group=opts['min_group'],
                max_root_leaves=opts['max_root_leaves'],
                max_route_leaves=opts['max_route_leaves'],
            )
        except ValueError:
            compacted = None
        if compacted is not None:
            document = compacted['document']
            moves = compacted['moves']
            see_also_added = compacted['see_also_added']
    stored = dump_tree_version(output, document)
    return {
        **stored,
        'accepted_leaves': dict(accepted or {}),
        'moves': moves,
        'see_also_added': see_also_added,
    }


def dump_tree_version(output, document):
    """Write one content-addressed tree. The current pointer stays where the caller left it."""
    text = yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9)
    if not text.endswith('\n'):
        text += '\n'
    raw = text.encode('utf-8')
    version = hashlib.sha256(raw).hexdigest()
    path = Path(output) / 'trees' / 'versions' / f'{version}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() != raw:
        raise ValueError('tree version hash collision')
    path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError('tree version file does not match its hash')
    load_tree(path)
    return {'version': version, 'path': path.resolve()}


def ensure_run_tree(output, state, config):
    """Copy the seed into this run once. Later tasks read the committed pointer."""
    output = Path(output)
    pointer = output / 'trees' / 'current.json'
    versions = output / 'trees' / 'versions'
    if 'current_tree_version' in state:
        relative = f"trees/versions/{state['current_tree_version']}.yaml"
        path = output / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != state['current_tree_version']:
            raise ValueError('Checkpoint tree file does not match the committed version')
        return state, {'version': state['current_tree_version'], 'path': path.resolve()}
    source = configured_tree_path(config)
    raw = source.read_bytes()
    version = hashlib.sha256(raw).hexdigest()
    versions.mkdir(parents=True, exist_ok=True)
    path = versions / f'{version}.yaml'
    if path.is_file() and path.read_bytes() != raw:
        raise ValueError('tree version hash collision')
    path.write_bytes(raw)
    relative = f'trees/versions/{version}.yaml'
    write_json(pointer, {'tree': relative, 'version': version})
    write_json(output / 'trees' / 'accepted.json', {})
    pending = empty_pending_pool()
    write_json(output / 'trees' / 'pending.json', pending)
    state = {**state, 'initial_tree_version': version, 'current_tree_version': version,
             'accepted_leaves': {}, 'pending_pool': pending}
    if prediction_options(config)['enabled']:
        from rsi.expansion.prediction import empty_prediction_ledger, publish_prediction_files
        state = {**state, 'prediction_ledger': empty_prediction_ledger()}
        publish_prediction_files(output, state['prediction_ledger'])
    write_json(output / 'checkpoint.json', state)
    return state, {'version': version, 'path': path.resolve()}


def publish_run_tree(output, state):
    if 'current_tree_version' not in state:
        return
    output = Path(output)
    version = state['current_tree_version']
    relative = f'trees/versions/{version}.yaml'
    path = output / relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError('Run tree version does not match the committed pointer')
    write_json(output / 'trees' / 'current.json', {'tree': relative, 'version': version})
    write_json(output / 'trees' / 'accepted.json', state.get('accepted_leaves') or {})
    pending = state.get('pending_pool') or empty_pending_pool()
    validate_pending_pool(pending)
    write_json(output / 'trees' / 'pending.json', pending)
    if 'prediction_ledger' in state:
        from rsi.expansion.prediction import publish_prediction_files
        publish_prediction_files(output, state['prediction_ledger'])


def empty_pending_pool():
    return {'schema': 1, 'entries': []}


def validate_pending_pool(pool):
    """A pending pool is invisible to the solver. Promoted rows stay so they are not retried."""
    if not isinstance(pool, dict) or set(pool) != {'schema', 'entries'} or pool.get('schema') != 1:
        raise ValueError('Checkpoint pending pool is invalid')
    entries = pool.get('entries')
    if not isinstance(entries, list):
        raise ValueError('Checkpoint pending pool is invalid')
    required = {'candidate_key', 'source_task_id', 'leaf_id', 'leaf_version', 'mechanism', 'status',
                'missing_evidence', 'retry_trigger', 'attempts', 'max_attempts'}
    allowed = {'pending_mount', 'pending_variant', 'pending_routing', 'pending_regrade', 'promoted'}
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or not required <= set(entry):
            raise ValueError('Checkpoint pending pool is invalid')
        key = entry.get('candidate_key')
        if not isinstance(key, str) or key in seen:
            raise ValueError('Checkpoint pending pool repeats a candidate')
        seen.add(key)
        if entry.get('status') not in allowed or not isinstance(entry.get('mechanism'), dict):
            raise ValueError('Checkpoint pending pool is invalid')
        attempts, limit = entry.get('attempts'), entry.get('max_attempts')
        if type(attempts) is not int or type(limit) is not int or attempts < 0 or limit < 1 or attempts > limit:
            raise ValueError('Checkpoint pending pool is invalid')
    return pool


def verify_tree_chain(output, tasks, completed, state):
    """Replay committed tree versions. The pointer file is republished separately."""
    version = state.get('initial_tree_version')
    accepted = {}
    pending = empty_pending_pool() if 'pending_pool' in state else None
    output = Path(output)
    for task, entry in zip(tasks, completed):
        update = entry['update']
        if (update.get('before_tree_version') != version
                or not isinstance(update.get('after_tree_version'), str)
                or not isinstance(update.get('accepted_leaves'), dict)
                or (not update.get('tree_accepted') and update.get('after_tree_version') != version)):
            raise ValueError('Checkpoint task order or tree transition is invalid')
        version = update['after_tree_version']
        path = output / 'trees' / 'versions' / f'{version}.yaml'
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != version:
            raise ValueError('Checkpoint tree file does not match the committed version')
        accepted = update['accepted_leaves']
        if 'pending_pool' in update:
            pending = validate_pending_pool(update['pending_pool'])
        if task['id'] != entry['report']['task_id']:
            raise ValueError('Checkpoint task order or tree transition is invalid')
    if version != state.get('current_tree_version') or accepted != (state.get('accepted_leaves') or {}):
        raise ValueError('Checkpoint tree pointer mismatch')
    if 'pending_pool' in state and state.get('pending_pool') != pending:
        raise ValueError('Checkpoint pending pool mismatch')
    if 'pending_pool' not in state and pending not in (None, empty_pending_pool()):
        raise ValueError('Checkpoint pending pool mismatch')
    _verify_prediction_chain(tasks, completed, state)


def _verify_prediction_chain(tasks, completed, state):
    """Replay the prediction ledger. Checkpoints from before predictions stay valid."""
    from rsi.expansion.prediction import (
        assert_prediction_successor, empty_prediction_ledger, validate_prediction_ledger,
    )
    if 'prediction_ledger' not in state:
        for entry in completed:
            if 'prediction_ledger' in entry['update']:
                raise ValueError('Checkpoint prediction ledger mismatch')
        return
    running = empty_prediction_ledger()
    for index, (task, entry) in enumerate(zip(tasks, completed)):
        update = entry['update']
        if 'prediction_ledger' not in update:
            raise ValueError('Checkpoint prediction ledger is missing')
        current = validate_prediction_ledger(update['prediction_ledger'])
        assert_prediction_successor(running, current, task_index=index, task_id=task['id'])
        running = current
    if state['prediction_ledger'] != running:
        raise ValueError('Checkpoint prediction ledger mismatch')
