"""Complementary five-route allocation and the exploration-diversity audit."""
import hashlib
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment, run_group
from rsi.core.common import read_json
from rsi.experiment import checkpoints
from rsi.skills.progressive_tree import (
    ProgressiveTreeSession, _same_command, exploration_diversity, initial_context, load_tree, settings)
from test_core_baseline import test_config


OFFICIAL = ROOT / 'skills/progressive/parameter-defaults.yaml'
POINTER = ROOT / 'skills/progressive/current.json'
CLICK = ROOT / 'skills/progressive/click-parameter-defaults.yaml'
PROTECTED = {
    OFFICIAL: '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    POINTER: 'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    CLICK: 'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
}
ROLES = ('primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry', 'open_root')
LEAF_FILE = 'LEAF_SECRET_FILE 把文件优先级写回去。'
LEAF_ENV = 'LEAF_SECRET_ENV 沿用环境给出的优先级。'
BULLET = ('- **File priority:** when a repository config sets priority to file, '
          'run `apply-file-priority` before an environment override.')
INVARIANT = 'VERSION_CONFIG_FILE_WINS_OVER_ENV'
MECHANISM = {
    'category': 'configuration',
    'trigger_conditions': 'A repository config file and the environment both supply a priority value.',
    'anti_pattern': 'Letting an environment override replace an explicit file priority.',
    'invariant_behavior': INVARIANT,
    'check': 'Read the config file again and confirm its priority value is the one that was applied.',
    'applicability_boundary': 'Applies when the config file explicitly sets priority to file.',
    'candidate_skill_bullet': BULLET,
    'search_hints': ['priority', 'config'],
    'excluded_symbols': ['load_config'],
}
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
_CHECKS = {
    'primary_input': 'check-input',
    'primary_output': 'check-output',
    'competing_sibling': 'check-sibling',
    'adjacent_entry': 'check-adjacent',
    'open_root': 'check-open',
}
_LEAVES = {
    'primary_input': 'l2-file',
    'primary_output': 'l2-env',
    'competing_sibling': 'l2-file',
    'adjacent_entry': 'l2-env',
    'open_root': 'l2-file',
}


def _bash(command):
    return f'```bash\n{command}\n```'


def _commands(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _system(messages):
    return next(message.get('content') or '' for message in messages if message.get('role') == 'system')


def _role(messages):
    system = _system(messages)
    found = [name for name in ROLES if f'角色 {name}' in system]
    return found[0] if len(found) == 1 else None


def _seed(path):
    leaf = lambda node_id, title, operation: {
        'level': 2, 'kind': 'skill', 'title': title, 'summary': title + '。',
        'premise': '这个槽位还没有经过失败路径的验收。',
        'operation': operation, 'verification': '再次读取配置优先级。',
    }
    document = {
        'schema': 1, 'id': 'alloc-seed', 'root': 'l0-root',
        'nodes': {
            'l0-root': {'level': 0, 'kind': 'contract', 'title': '配置读取', 'summary': '先做检查。',
                        'body': '展开配置优先级检查。', 'children': ['l1-check']},
            'l1-check': {
                'level': 1, 'kind': 'check', 'title': '读取配置优先级来自文件还是环境',
                'summary': '执行仓库里的只读检查。',
                'body': 'NODE_BODY l1-check\nconfig_priority=file -> priority_file\n'
                        'config_priority=env -> priority_env',
                'check_command': 'check-config-priority',
                'outcomes': [
                    {'observation': 'priority_file', 'child': 'l2-file',
                     'match': '(?m)^config_priority=file\\s*$'},
                    {'observation': 'priority_env', 'child': 'l2-env',
                     'match': '(?m)^config_priority=env\\s*$'},
                ],
                'children': ['l2-file', 'l2-env'],
            },
            'l2-file': leaf('l2-file', '文件槽', 'NODE_BODY l2-file\n' + LEAF_FILE),
            'l2-env': leaf('l2-env', '环境槽', 'NODE_BODY l2-env\n' + LEAF_ENV),
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


def decide_complementary(messages):
    commands = _commands(messages)
    role = _role(messages)
    if 'rsi-tree show' not in commands:
        return _bash('rsi-tree show')
    if role == 'open_root':
        if commands.count('rsi-tree other') < 1:
            return _bash('rsi-tree other')
        if 'rsi-tree expand l1-check' not in commands:
            return _bash('rsi-tree expand l1-check')
        if commands.count('rsi-tree other') < 2:
            return _bash('rsi-tree other')
        if 'check-open' not in commands:
            return _bash('check-open')
        return _bash(SUBMIT)
    if 'rsi-tree expand l1-check' not in commands:
        return _bash('rsi-tree expand l1-check')
    check = _CHECKS[role]
    if check not in commands:
        return _bash(check)
    if role == 'competing_sibling' and 'rsi-tree back' not in commands:
        return _bash('rsi-tree back')
    return _bash(SUBMIT)


def decide_pseudo(messages):
    commands = _commands(messages)
    role = _role(messages)
    if 'rsi-tree show' not in commands:
        return _bash('rsi-tree show')
    if 'rsi-tree expand l1-check' not in commands:
        return _bash('rsi-tree expand l1-check')
    if 'check-same' not in commands:
        return _bash('check-same')
    leaf = _LEAVES[role]
    if f'rsi-tree expand {leaf}' not in commands:
        return _bash(f'rsi-tree expand {leaf}')
    return _bash(SUBMIT)


def decide_learn(messages):
    commands = _commands(messages)
    render = ''
    for message in reversed(messages):
        content = message.get('content') or ''
        if re.search(r'^node: ', content, re.M):
            render = content
            break
    if re.search(r'^kind: skill\s*$', render, re.M):
        named = re.search(r'`([^`\n]+)`', render)
        if named:
            text = ' '.join(named.group(1).split())
            if re.fullmatch(r'[a-z][a-z0-9_-]{0,63}(?:\s+[A-Za-z0-9_./:@+-]+)*', text) and text not in commands:
                return _bash(text)
        return _bash(SUBMIT)
    if re.search(r'^kind: check\s*$', render, re.M):
        command = re.search(r'^check_command:\s*(\S+)\s*$', render, re.M)
        if command and command.group(1) not in commands:
            return _bash(command.group(1))
        outcomes = dict(re.findall(r'^outcome:\s*(\S+)\s*->\s*(\S+)\s*$', render, re.M))
        observation = ''
        for message in reversed(messages):
            content = message.get('content') or ''
            if 'config_priority=' in content:
                observation = content
                break
        for token, label in (('config_priority=file', 'priority_file'), ('config_priority=env', 'priority_env')):
            if token in observation and label in outcomes:
                return _bash(f'rsi-tree expand {outcomes[label]}')
        return _bash(SUBMIT)
    if re.search(r'^kind: contract\s*$', render, re.M):
        for line in render.splitlines():
            match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
            if match and '配置优先级' in match.group(2):
                return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def decide_show(messages):
    if 'rsi-tree show' not in _commands(messages):
        return _bash('rsi-tree show')
    return _bash(SUBMIT)


class AllocationEnvironment:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        self.owner.commands.append(command)
        if command == 'check-config-priority':
            return {'returncode': 0, 'output': 'config_priority=file\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class AllocationBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task, self.folder = task, Path(folder)
        self.commands = []
        self.env = AllocationEnvironment(self)
        if self.barrier is not None and task.get('id') in ('task-0', 'task-1'):
            self.barrier.wait(timeout=30)

    def artifact(self):
        if str(self.task.get('id', '')).startswith('synth-'):
            applies = [command for command in self.commands if command.startswith('apply-')]
            return applies[-1] if applies else ''
        return 'patch-' + self.folder.name

    def score(self, artifact):
        prompt = self.task.get('prompt') or ''
        if str(self.task.get('id', '')).startswith('synth-'):
            return {'success': 'apply-file-priority' in (artifact or ''), 'checked_behavior': True}
        if 'ALL_PASS' in prompt or self.folder.name != 'rollout-4':
            return {'success': True, 'checked_behavior': True}
        return {'success': False, 'checked_behavior': True}

    def close(self):
        return None


def _client(decide):
    class Client:
        def __init__(self, config):
            self.name = config['name']
            self.n_calls = 0
            self.cost = 0
            self.deadline = None
            self.last_finish_reason = 'stop'
            self.decide = decide

        def get_template_vars(self):
            return {}

        def query(self, messages, **kwargs):
            self.n_calls += 1
            if self.name == 'solver':
                return {'content': self.decide(messages)}
            if self.name == 'error_analyst':
                raise AssertionError('traditional failure analysis')
            if self.name == 'success_analyst':
                return {'content': (
                    '# Success Memory Item 1\n\n## Title\nCaller contracts\n\n'
                    '## Description\nPreserve original state.\n\n## Content\n'
                    'Inspect direct readers and verify raw state independently from resolved output.\n'
                )}
            system = messages[0].get('content', '') if messages else ''
            if system.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                return {'content': json.dumps({
                    'action': 'apply-file-priority',
                    'prompt': 'Read the config priority check, then follow the opened leaf.',
                    'issue_description': 'File priority was ignored.',
                })}
            if system.startswith('You are a senior software-engineering Skill Optimizer'):
                return {'content': json.dumps(MECHANISM)}
            value = {'reasoning': 'Retain a supported caller-contract verification procedure.',
                     'edits': [{'file': 'SKILL.md', 'op': 'append_to_section',
                                'target_section': '# Test and diagnose',
                                'content': 'Verify caller assumptions.'}],
                     'changelog_entries': ['Add caller-contract verification']}
            return {'content': '```json\n' + json.dumps(value) + '\n```'}

        def stats(self):
            return {'calls': self.n_calls, 'input_tokens': self.n_calls * 10,
                    'output_tokens': self.n_calls * 5, 'cost_usd': 0}

    def factory(config, decide=decide):
        return Client(config)

    factory.decide = decide
    return factory


def _system_text(trajectory):
    return next(message['content'] for message in trajectory['messages'] if message['role'] == 'system')


class ProgressiveAllocationTests(unittest.TestCase):
    def setUp(self):
        self._protected = {path: path.read_bytes() for path in PROTECTED}
        for path, digest in PROTECTED.items():
            self.assertEqual(hashlib.sha256(self._protected[path]).hexdigest(), digest)
        self.addCleanup(self._files_unchanged)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)
        self.skill = Path(self.tmp.name) / 'skill'
        self.skill.mkdir()
        (self.skill / 'SKILL.md').write_text('SKILL_MD_SHOULD_NOT_LEAK\n', encoding='utf-8', newline='\n')
        AllocationBackend.barrier = threading.Barrier(5)

    def _files_unchanged(self):
        for path, raw in self._protected.items():
            self.assertEqual(path.read_bytes(), raw)

    def _config(self, allocation='shared', rollouts=5):
        config = test_config()
        config['progressive_tree'] = {'enabled': True, 'tree': str(self.seed), 'allocation': allocation}
        if rollouts == 1:
            config.update(execution_mode='single', rollouts=1, rollout_workers=1)
        return config

    def _group(self, folder, decide, allocation='complementary', rollouts=5):
        task = {'id': 'alloc-probe', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}
        with patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')), \
                patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25')), \
                patch('rsi.agent.runner.route_skill', side_effect=AssertionError('bm25 route')):
            report, _results, _evidence = run_group(
                task, folder, self.skill, self._config(allocation, rollouts),
                backend_factory=AllocationBackend, model_factory=_client(decide))
        return report

    def test_complementary_routes_explore_different_checks(self):
        folder = Path(self.tmp.name) / 'complementary'
        report = self._group(folder, decide_complementary)
        tree = load_tree(self.seed)
        systems = []
        for rollout, role in enumerate(ROLES):
            trajectory = read_json(folder / f'rollout-{rollout}/trajectory.json')
            system = _system_text(trajectory)
            systems.append(system)
            self.assertIn(initial_context(tree), system)
            self.assertIn(f'角色 {role}', system)
            self.assertIn('结合新证据重新评估目录', system)
            self.assertIn('用当前源码和测试验证经验', system)
            self.assertIn('自由探索', system)
            self.assertEqual('逐层核对适用条件' in system, role != 'open_root')
            self.assertNotIn(LEAF_FILE, system)
            self.assertNotIn(LEAF_ENV, system)
            self.assertEqual(trajectory['progressive_tree']['allocation'], 'complementary')
            self.assertEqual(trajectory['progressive_tree']['role'], role)
            state = read_json(folder / f'rollout-{rollout}/tree-state.json')
            self.assertEqual(state['allocation'], 'complementary')
            self.assertEqual(state['role'], role)
        self.assertEqual(len(set(systems)), 5)
        diversity = read_json(folder / 'exploration-diversity.json')
        self.assertEqual(report['progressive_tree']['diversity'], diversity)
        self.assertEqual(diversity['allocation'], 'complementary')
        self.assertEqual(diversity['rollout_count'], 5)
        self.assertEqual([item['role'] for item in diversity['rollouts']], list(ROLES))
        self.assertGreaterEqual(diversity['distinct_first_checks'], 3)
        self.assertEqual(diversity['open_edge_rollouts'], [4])
        self.assertEqual(diversity['pseudo_diverse_pairs'], [])
        self.assertIs(diversity['pattern_broken'], True)
        self.assertGreaterEqual(diversity['rollouts'][2]['back_count'], 1)
        edges = [item['edge'] for item in diversity['rollouts'][4]['open_edges']]
        self.assertEqual(edges, ['L0-OTHER', 'L1-OTHER'])

    def test_same_check_is_pseudo_diverse_even_with_different_roles_and_leaves(self):
        folder = Path(self.tmp.name) / 'pseudo'
        report = self._group(folder, decide_pseudo)
        diversity = read_json(folder / 'exploration-diversity.json')
        self.assertEqual(report['progressive_tree']['diversity']['pseudo_diverse_pairs'],
                         diversity['pseudo_diverse_pairs'])
        self.assertEqual([item['role'] for item in diversity['rollouts']], list(ROLES))
        self.assertEqual(diversity['distinct_first_checks'], 1)
        self.assertEqual(diversity['distinct_check_sequences'], 1)
        self.assertGreaterEqual(diversity['distinct_opened_leaves'], 2)
        self.assertEqual(diversity['open_edge_rollouts'], [])
        self.assertIs(diversity['pattern_broken'], False)
        self.assertEqual(len(diversity['pseudo_diverse_pairs']), 10)
        for pair in diversity['pseudo_diverse_pairs']:
            self.assertEqual(pair['env_commands'], ['check-same'])
            self.assertNotEqual(pair['roles'][0], pair['roles'][1])

    def test_learning_keeps_roles_and_recovers_one_leaf(self):
        output = Path(self.tmp.name) / 'learn'
        config = self._config('complementary')
        config['expansion'] = {'mode': 'off', 'asymmetric': 'A'}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'), ('skill_editor_model', 'editor'),
                           ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst')):
            config[role]['name'] = name
        tasks = [
            {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'},
            {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nALL_PASS'},
        ]
        real_write = checkpoints.write_json

        def fail_commit(path, value):
            if Path(path).name == 'checkpoint.json' and value.get('completed'):
                raise KeyboardInterrupt('before commit')
            return real_write(path, value)

        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        bm25 = patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25'))
        repo = patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25'))
        with gate, bm25, repo:
            with patch('rsi.experiment.checkpoints.write_json', side_effect=fail_commit), \
                    self.assertRaises(KeyboardInterrupt):
                run_experiment(tasks, config, output, backend_factory=AllocationBackend,
                               model_factory=_client(decide_learn))
            state, _saved, _groups = checkpoints.resume_request(output)
            self.assertEqual(state['completed'], [])
            self.assertEqual(state['current_tree_version'], state['initial_tree_version'])
            self.assertEqual(read_json(output / 'trees/accepted.json'), {})
            history = output / 'skills/history.jsonl'
            self.assertFalse(history.is_file() and history.read_text(encoding='utf-8').strip())
            run_experiment(tasks, config, output, resume=True, backend_factory=AllocationBackend,
                           model_factory=_client(decide_learn))
        state, _saved, _groups = checkpoints.resume_request(output)
        self.assertEqual(len(state['completed']), 2)
        first, second = (entry['update'] for entry in state['completed'])
        self.assertTrue(first['accepted'])
        self.assertTrue(first['tree_accepted'])
        self.assertEqual(first['tree_decision'], 'leaf_accepted')
        self.assertEqual([first['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(second['before_tree_version'], first['after_tree_version'])
        self.assertEqual(len(list((output / 'trees/versions').glob('*.yaml'))), 2)
        self.assertEqual(list(read_json(output / 'trees/accepted.json')), [first['tree_leaf']['leaf_id']])
        lines = [json.loads(line) for line in history.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([line['task_id'] for line in lines], ['task-0', 'task-1'])
        self.assertEqual(sum(bool(line.get('accepted')) for line in lines), 1)
        leaf = first['tree_leaf']
        for task_id in ('task-0', 'task-1'):
            seen = []
            for rollout, role in enumerate(ROLES):
                trajectory = read_json(output / f'{task_id}/rollout-{rollout}/trajectory.json')
                system = _system_text(trajectory)
                self.assertIn(f'角色 {role}', system)
                self.assertNotIn(LEAF_FILE, system)
                self.assertNotIn(LEAF_ENV, system)
                self.assertEqual(trajectory['progressive_tree']['role'], role)
                self.assertEqual(trajectory['progressive_tree']['allocation'], 'complementary')
                seen.append(role)
            self.assertEqual(seen, list(ROLES))
        variant = read_json(output / 'task-0/expansion/solve-m0/rollout-0/trajectory.json')
        variant_system = _system_text(variant)
        for role in ROLES:
            self.assertNotIn(f'角色 {role}', variant_system)
        self.assertEqual(variant['progressive_tree']['allocation'], 'shared')
        self.assertIsNone(variant['progressive_tree']['role'])
        events = read_json(output / 'task-1/rollout-0/trajectory.json')['tree_navigation']
        self.assertTrue(any(event.get('node_after') == leaf['leaf_id']
                            and event.get('content_version') == leaf['version'] for event in events))

    def test_allocation_defaults_and_rejects_an_illegal_value(self):
        tree = str(self.seed)
        self.assertEqual(settings({'progressive_tree': {'enabled': True, 'tree': tree}})['allocation'], 'shared')
        self.assertEqual(settings({'progressive_tree': {'enabled': True, 'tree': tree,
                                                        'allocation': 'complementary'}})['allocation'],
                         'complementary')
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {'enabled': True, 'tree': tree, 'allocation': 'split'}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {'enabled': False, 'allocation': 'shared'}})
        self.assertEqual(settings({}), {'enabled': False})
        folder = Path(self.tmp.name) / 'single'
        self._group(folder, decide_show, allocation='complementary', rollouts=1)
        trajectory = read_json(folder / 'rollout-0/trajectory.json')
        system = _system_text(trajectory)
        self.assertIn(initial_context(load_tree(self.seed)), system)
        for role in ROLES:
            self.assertNotIn(f'角色 {role}', system)
        self.assertEqual(trajectory['progressive_tree']['allocation'], 'complementary')
        self.assertIsNone(trajectory['progressive_tree']['role'])
        self.assertIsNone(read_json(folder / 'exploration-diversity.json')['rollouts'][0]['role'])

    def test_quoted_probe_spaces_stay_distinct(self):
        wide = 'python -B -c \'print("a  b")\''
        tight = 'python -B -c \'print("a b")\''
        self.assertFalse(_same_command(wide, tight))
        self.assertTrue(_same_command('python  -B   -c   \'print("a  b")\'', wide))

    def test_an_empty_route_does_not_split_one_shared_check(self):
        def route(rollout, command):
            events = [{'kind': 'environment', 'command': command, 'output': 'ok\n'}] if command else []
            return {'rollout': rollout, 'progressive_tree': {'role': ROLES[rollout]}, 'tree_navigation': events}

        results = [route(0, None), *[route(index, 'check-same') for index in range(1, 5)]]
        diversity = exploration_diversity(results, {'progressive_tree': {'allocation': 'complementary'}, 'rollouts': 5})
        self.assertEqual(diversity['distinct_first_checks'], 1)
        self.assertEqual(diversity['distinct_check_sequences'], 1)
        self.assertEqual(diversity['open_edge_rollouts'], [])
        self.assertIs(diversity['pattern_broken'], False)

    def test_root_back_does_not_count_until_the_stack_moves(self):
        session = ProgressiveTreeSession(load_tree(self.seed), Path(self.tmp.name) / 'back-count')
        stayed = session.execute('rsi-tree back')
        self.assertIn('moved: no', stayed['output'])
        stayed_audit = exploration_diversity(
            [{'rollout': 0, 'progressive_tree': {}, 'tree_navigation': list(session.events)}],
            {'progressive_tree': {'allocation': 'shared'}, 'rollouts': 1})
        self.assertEqual(stayed_audit['rollouts'][0]['back_count'], 0)
        session.execute('rsi-tree expand l1-check')
        moved = session.execute('rsi-tree back')
        self.assertIn('moved: yes', moved['output'])
        moved_audit = exploration_diversity(
            [{'rollout': 0, 'progressive_tree': {}, 'tree_navigation': list(session.events)}],
            {'progressive_tree': {'allocation': 'shared'}, 'rollouts': 1})
        self.assertEqual(moved_audit['rollouts'][0]['back_count'], 1)
