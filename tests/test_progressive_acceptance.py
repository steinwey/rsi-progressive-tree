"""Stage 5 acceptance: configs, four offline groups, summary, and old-mode rollback."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.core.config import load_benchmark_config, load_config
from rsi.experiment import checkpoints


_BASELINE = ROOT / 'configs' / 'agent' / 'exp-c-mech-practice.yaml'
_BASELINE_HASH = '051e2f0553b251c8bf4b14fa3443eeee5e916145eee6b468f0209a6722a9969c'
_SEED_HASHES = {
    ROOT / 'skills/progressive/parameter-defaults.yaml':
        '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    ROOT / 'skills/progressive/current.json':
        'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    ROOT / 'skills/progressive/click-parameter-defaults.yaml':
        'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
}
_GROUPS = {
    'g2': ('configs/agent/progressive-g2-shared.yaml',
           'configs/benchmark/click15-progressive-g2-shared.yaml', 'shared', False),
    'g3': ('configs/agent/progressive-g3-complementary.yaml',
           'configs/benchmark/click15-progressive-g3-complementary.yaml', 'complementary', False),
    'g4': ('configs/agent/progressive-g4-predictive.yaml',
           'configs/benchmark/click15-progressive-g4-predictive.yaml', 'complementary', True),
}
_ROLES = ('primary_input', 'primary_output', 'competing_sibling', 'adjacent_entry', 'open_root')
_CHECKS = {
    'primary_input': 'check-input',
    'primary_output': 'check-output',
    'competing_sibling': 'check-sibling',
    'adjacent_entry': 'check-adjacent',
    'open_root': 'check-open',
}
_SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
_MOUNT = 'FAIL_MOUNT'
_ALPHA = 'OBS_SIGNAL_ALPHA'
_BETA = 'OBS_SIGNAL_BETA'
_MECHANISM = {
    'category': 'configuration',
    'trigger_conditions': 'A repository config file and the environment both supply a priority value.',
    'anti_pattern': 'Letting an environment override replace an explicit file priority.',
    'invariant_behavior': 'VERSION_CONFIG_FILE_WINS_OVER_ENV',
    'check': 'Read the config file again and confirm its priority value is the one that was applied.',
    'applicability_boundary': 'Applies when the config file explicitly sets priority to file.',
    'candidate_skill_bullet': (
        '- **File priority:** when a repository config sets priority to file, '
        'run `apply-file-priority` before an environment override.'
    ),
    'search_hints': ['priority', 'config'],
    'excluded_symbols': ['load_config'],
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary_module():
    path = ROOT / 'scripts' / 'summarize_progressive_runs.py'
    spec = importlib.util.spec_from_file_location('summarize_progressive_runs', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bash(command):
    return f'```bash\n{command}\n```'


def _commands(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _blob(messages):
    return '\n'.join(message.get('content') or '' for message in messages)


def _system(messages):
    return next((message.get('content') or '' for message in messages if message.get('role') == 'system'), '')


def _role(messages):
    system = _system(messages)
    found = [name for name in _ROLES if f'角色 {name}' in system]
    return found[0] if len(found) == 1 else None


def _seed(path: Path):
    document = {
        'schema': 1, 'id': 'acceptance-seed', 'root': 'l0-root',
        'nodes': {
            'l0-root': {'level': 0, 'kind': 'contract', 'title': '配置读取', 'summary': '先做检查。',
                        'body': '展开配置优先级检查。', 'children': ['l1-check']},
            'l1-check': {
                'level': 1, 'kind': 'check', 'title': '读取配置优先级来自文件还是环境',
                'summary': '执行仓库里的只读检查。',
                'body': 'NODE_BODY l1-check\nconfig_priority=file -> priority_file',
                'check_command': 'check-config-priority',
                'outcomes': [
                    {'observation': 'priority_file', 'child': 'l2-file',
                     'match': '(?m)^config_priority=file\\s*$'},
                    {'observation': 'priority_env', 'child': 'l2-env',
                     'match': '(?m)^config_priority=env\\s*$'},
                ],
                'children': ['l2-file', 'l2-env'],
            },
            'l2-file': {
                'level': 2, 'kind': 'skill', 'title': '文件槽', 'summary': '文件槽。',
                'premise': '这个槽位还没有经过失败路径的验收。',
                'operation': 'NODE_BODY l2-file\nRun `apply-file-priority` on the caller.',
                'verification': '再次读取配置优先级。',
            },
            'l2-env': {
                'level': 2, 'kind': 'skill', 'title': '环境槽', 'summary': '环境槽。',
                'premise': '这个槽位还没有经过失败路径的验收。',
                'operation': 'NODE_BODY l2-env\n沿用环境给出的优先级。',
                'verification': '再次读取配置优先级。',
            },
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


def _tasks():
    prompts = [
        f'Investigate {_MOUNT} before editing.',
        f'The observed signal is {_ALPHA}.',
        'Continue the chain without a new signal.',
        'Keep the same contract.',
        'Finish the chain.',
    ]
    return [{
        'id': f'task-{index}',
        'benchmark': 'swe',
        'repo': 'acme',
        'prompt': prompt,
    } for index, prompt in enumerate(prompts)]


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
        return _bash(_SUBMIT)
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
        return _bash(_SUBMIT)
    if re.search(r'^kind: contract\s*$', render, re.M):
        for line in render.splitlines():
            match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
            if match and '配置优先级' in match.group(2):
                return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def decide(messages):
    text = _blob(messages)
    commands = _commands(messages)
    if 'STRESS_BYPASS' in text:
        if 'bypass-pass' not in commands:
            return _bash('bypass-pass')
        return _bash(_SUBMIT)
    if 'NAVIGATE' in text:
        return decide_learn(messages)
    if '## Skill toolkit (progressive tree)' not in _system(messages):
        return _bash(_SUBMIT)
    role = _role(messages)
    if role is None:
        if 'rsi-tree show' not in commands:
            return _bash('rsi-tree show')
        if 'rsi-tree expand l1-check' not in commands:
            return _bash('rsi-tree expand l1-check')
        if 'check-config-priority' not in commands:
            return _bash('check-config-priority')
        return _bash(_SUBMIT)
    if role == 'open_root':
        if 'rsi-tree show' not in commands:
            return _bash('rsi-tree show')
        if commands.count('rsi-tree other') < 1:
            return _bash('rsi-tree other')
        if 'rsi-tree expand l1-check' not in commands:
            return _bash('rsi-tree expand l1-check')
        if commands.count('rsi-tree other') < 2:
            return _bash('rsi-tree other')
        if 'check-open' not in commands:
            return _bash('check-open')
        return _bash(_SUBMIT)
    if 'rsi-tree show' not in commands:
        return _bash('rsi-tree show')
    if 'rsi-tree expand l1-check' not in commands:
        return _bash('rsi-tree expand l1-check')
    check = _CHECKS[role]
    if check not in commands:
        return _bash(check)
    if role == 'primary_input' and _MOUNT in text and 'check-config-priority' not in commands:
        return _bash('check-config-priority')
    return _bash(_SUBMIT)


def _forecast_reply(user):
    task_id = json.loads(user)['task']['id']
    if task_id != 'task-0':
        return json.dumps({'abstain': False, 'predictions': []})
    return json.dumps({'abstain': False, 'predictions': [
        {'contract_id': 'l0-root', 'target_leaf_id': 'l2-file',
         'condition_change': 'PREDICT_CONDITION_ALPHA', 'rationale': 'PREDICT_RATIONALE_ALPHA',
         'observable_signals': [_ALPHA]},
        {'contract_id': 'l0-root', 'target_leaf_id': None,
         'condition_change': 'PREDICT_CONDITION_BETA', 'rationale': 'PREDICT_RATIONALE_BETA',
         'observable_signals': [_BETA]},
    ]})


class AcceptanceEnvironment:
    def __init__(self, owner):
        self.owner = owner
        self.manifest = {}

    def get_template_vars(self):
        return {}

    def install_skill(self, folder):
        files = {}
        for path in Path(folder).rglob('*'):
            if path.is_file() and not path.is_symlink():
                files[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.manifest = files

    def execute(self, command, cwd=''):
        self.owner.commands.append(command)
        if 'RSI_MANIFEST=' in command:
            return {'returncode': 0, 'output': 'RSI_MANIFEST=' + json.dumps(self.manifest, sort_keys=True)}
        if command.startswith('python'):
            return {'returncode': 0, 'output': ''}
        if command == 'check-config-priority':
            return {'returncode': 0, 'output': 'config_priority=file\n'}
        if _SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class AcceptanceBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task, self.folder = task, Path(folder)
        self.commands = []
        self.env = AcceptanceEnvironment(self)
        if self.barrier is not None and not str(task.get('id', '')).startswith('synth-'):
            self.barrier.wait(timeout=60)

    def artifact(self):
        if str(self.task.get('id', '')).startswith('synth-'):
            applies = [command for command in self.commands if command.startswith('apply-')]
            if applies:
                return applies[-1]
            if 'bypass-pass' in self.commands:
                return 'bypass-pass'
            return ''
        return 'patch-' + self.folder.name

    def score(self, artifact):
        if str(self.task.get('id', '')).startswith('synth-'):
            expected = self.task.get('expected_action') or ''
            return {
                'success': bool(expected) and expected in (artifact or ''),
                'checked_behavior': True,
            }
        enabled = AcceptanceBackend.fail_first
        if enabled and self.task.get('id') == 'task-0' and self.folder.name == 'rollout-0':
            return {'success': False, 'checked_behavior': True}
        return {'success': True, 'checked_behavior': True}

    def close(self):
        return None


AcceptanceBackend.fail_first = False


def _client():
    class Client:
        def __init__(self, config):
            self.name = config['name']
            self.n_calls = 0
            self.cost = 0
            self.deadline = None
            self.last_finish_reason = 'stop'

        def get_template_vars(self):
            return {}

        def query(self, messages, **kwargs):
            del kwargs
            self.n_calls += 1
            system = messages[0].get('content', '') if messages else ''
            user = messages[1].get('content', '') if len(messages) > 1 else ''
            if system.startswith('PROGRESSIVE_PREDICTION_REQUEST'):
                return {'content': _forecast_reply(user)}
            if system.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                data = json.loads(user)
                if data.get('purpose') == 'stress':
                    return {'content': json.dumps({
                        'action': 'bypass-pass',
                        'prompt': 'STRESS_BYPASS\nSolve without the stored leaf.',
                        'issue_description': 'Stress the sealed condition.',
                    })}
                return {'content': json.dumps({
                    'action': 'apply-file-priority',
                    'prompt': 'NAVIGATE\nOpen the config priority check and follow the selected leaf.',
                    'issue_description': 'File priority was ignored.',
                })}
            if system.startswith('You are a senior software-engineering Skill Optimizer'):
                return {'content': json.dumps(_MECHANISM)}
            if self.name == 'solver':
                return {'content': decide(messages)}
            if self.name == 'error_analyst':
                raise AssertionError('traditional failure analysis')
            if self.name == 'success_analyst':
                return {'content': (
                    '# Success Memory Item 1\n\n## Title\nCaller contracts\n\n'
                    '## Description\nPreserve original state.\n\n## Content\n'
                    'Inspect direct readers and verify raw state independently from resolved output.\n'
                )}
            value = {'reasoning': 'Retain a supported caller-contract verification procedure.',
                     'edits': [{'file': 'SKILL.md', 'op': 'append_to_section',
                                'target_section': '# Test and diagnose',
                                'content': 'Verify caller assumptions.'}],
                     'changelog_entries': ['Add caller-contract verification']}
            return {'content': '```json\n' + json.dumps(value) + '\n```'}

        def stats(self):
            return {'calls': self.n_calls, 'input_tokens': self.n_calls * 10,
                    'output_tokens': self.n_calls * 5, 'cost_usd': 0}

    def factory(config):
        return Client(config)

    return factory


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self._protected = {path: path.read_bytes() for path in (*_SEED_HASHES, _BASELINE)}
        for path, digest in _SEED_HASHES.items():
            self.assertEqual(_sha256(path), digest)
        self.assertEqual(_sha256(_BASELINE), _BASELINE_HASH)
        self.addCleanup(self._files_unchanged)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)

    def _files_unchanged(self):
        for path, raw in self._protected.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_configs_match_the_g1_budget_and_leave_the_baseline_untouched(self):
        for _name, (agent, benchmark, allocation, prediction) in _GROUPS.items():
            config = load_config(ROOT / agent)
            tree = config['progressive_tree']
            self.assertTrue(tree['enabled'])
            self.assertEqual(tree['tree'], 'skills/progressive/click-parameter-defaults.yaml')
            self.assertEqual(tree['allocation'], allocation)
            self.assertIs(tree['prediction']['enabled'], prediction)
            if prediction:
                self.assertEqual(tree['prediction']['max_per_task'], 2)
                self.assertEqual(tree['prediction']['horizon'], 3)
                self.assertIs(tree['prediction']['stress_test_all_pass'], True)
            else:
                self.assertEqual(set(tree['prediction']), {'enabled'})
            self.assertFalse(config['skill_routing']['enabled'])
            self.assertFalse(config['repository_skill']['enabled'])
            self.assertEqual(config['expansion']['mode'], 'off')
            self.assertEqual(config['expansion']['asymmetric'], 'A')
            self.assertEqual(config['expansion']['max_diverge_turns'], 36)
            self.assertIs(config['expansion']['allow_same_file'], True)
            self.assertEqual(config['model']['name'], 'qwen3.8-flash')
            self.assertEqual(config['model']['temperature'], 0.7)
            self.assertEqual(config['rollouts'], 5)
            self.assertEqual(config['step_limit'], 100)
            self.assertEqual(config['pathology']['mode'], 'enforce')
            options = load_benchmark_config(ROOT / benchmark)
            self.assertEqual(Path(options['config']).resolve(), (ROOT / agent).resolve())
            self.assertTrue(Path(options['tasks']).is_file())
            self.assertEqual(options['label'], Path(benchmark).stem)
            self.assertEqual(options['rollouts'], 5)
        self.assertEqual(_sha256(_BASELINE), _BASELINE_HASH)

    def test_summary_keeps_a_legacy_directory_numeric(self):
        folder = Path(self.tmp.name) / 'legacy'
        folder.mkdir()
        (folder / 'config.json').write_text(json.dumps({'rollouts': 5}), encoding='utf-8')
        (folder / 'summary.json').write_text(json.dumps([
            {'task_id': 'legacy-task', 'tokens': 12, 'seconds': 1.5},
        ]), encoding='utf-8')
        task = folder / 'legacy-task'
        task.mkdir()
        (task / 'update.json').write_text(json.dumps({'task_id': 'legacy-task'}), encoding='utf-8')
        item = _summary_module().summarize_run(folder)
        self.assertFalse(item['run']['progressive_enabled'])
        self.assertIsNone(item['run']['allocation'])
        self.assertIsNone(item['run']['initial_tree_version'])
        self.assertIsNone(item['run']['final_tree_version'])
        self.assertIsNone(item['predictions']['hit_rate'])
        self.assertIsNone(item['predictions']['abstain_rate'])
        self.assertEqual(item['predictions']['hit_count'], 0)
        self.assertEqual(item['variant_verifications']['stress_test_count'], 0)
        self.assertEqual(item['leaf_funnel']['leaf_accepted'], 0)
        self.assertEqual(item['leaf_funnel']['rejected'], 0)
        self.assertIsNone(item['diversity']['mean_distinct_first_checks'])
        self.assertEqual(item['run']['total_tokens'], 12)
        self.assertEqual(item['run']['elapsed_seconds'], 1.5)

    def test_four_groups_and_summary_keep_forecasts_apart_from_variant_checks(self):
        runs = {
            'g1': self._run('g1', self._g1_config(), fail_first=False),
            'g2': self._run('g2', self._group_config('g2'), fail_first=False),
            'g3': self._run('g3', self._group_config('g3'), fail_first=False),
            'g4': self._run('g4', self._group_config('g4'), fail_first=True),
        }
        self._assert_g1(runs['g1'])
        self._assert_g2(runs['g2'])
        self._assert_g3(runs['g3'])
        self._assert_g4(runs['g4'])
        payload, markdown = self._summarize(runs)
        by_name = {item['name']: item for item in payload}
        self.assertEqual(set(by_name), {'g1', 'g2', 'g3', 'g4'})
        self.assertFalse(by_name['g1']['run']['progressive_enabled'])
        self.assertIsNone(by_name['g1']['run']['allocation'])
        self.assertIsNone(by_name['g1']['predictions']['hit_rate'])
        self.assertEqual(by_name['g1']['leaf_funnel']['leaf_accepted'], 0)
        self.assertEqual(by_name['g2']['run']['allocation'], 'shared')
        self.assertFalse(by_name['g2']['run']['prediction_enabled'])
        self.assertEqual(by_name['g2']['diversity']['pattern_broken_tasks'], 0)
        self.assertEqual(by_name['g2']['predictions']['hit_count'], 0)
        self.assertEqual(by_name['g3']['diversity']['pattern_broken_tasks'], 5)
        self.assertGreaterEqual(by_name['g3']['diversity']['mean_distinct_first_checks'], 3)
        self.assertEqual(by_name['g3']['diversity']['open_edge_tasks'], 5)
        self.assertEqual(by_name['g3']['predictions']['hit_count'], 0)
        self.assertEqual(by_name['g3']['variant_verifications']['stress_test_count'], 0)
        self.assertEqual(by_name['g4']['run']['allocation'], 'complementary')
        self.assertTrue(by_name['g4']['run']['prediction_enabled'])
        self.assertEqual(by_name['g4']['leaf_funnel']['leaf_accepted'], 1)
        self.assertEqual(by_name['g4']['leaf_funnel']['stress_test_leaf_accepted'], 0)
        self.assertEqual(by_name['g4']['predictions']['hit_count'], 1)
        self.assertEqual(by_name['g4']['predictions']['expired_count'], 1)
        self.assertEqual(by_name['g4']['predictions']['hit_rate'], 0.5)
        self.assertEqual(by_name['g4']['diversity']['pattern_broken_tasks'], 5)
        self.assertEqual(by_name['g4']['diversity']['open_edge_tasks'], 5)
        self.assertEqual(by_name['g4']['variant_verifications']['stress_leaf_accepted_count'], 0)
        self.assertEqual(by_name['g4']['variant_verifications']['stress_test_count'], 3)
        self.assertEqual(
            by_name['g4']['variant_verifications']['stress_test_count'],
            by_name['g4']['variant_verifications']['stress_unverified_count'],
        )
        self.assertIn('Forecast hit rate counts later real tasks only.', markdown)
        self.assertIn('`g1`', markdown)
        self.assertIn('`g4`', markdown)
        self.assertIn('Hit', markdown)
        self.assertIn('Stress tests', markdown)

    def test_old_mode_starts_and_an_old_checkpoint_resumes(self):
        g4_before = (ROOT / 'configs' / 'agent' / 'progressive-g4-predictive.yaml').read_bytes()
        smoke = self._run('rollback-g4', self._group_config('g4'), tasks=_tasks()[:1], fail_first=True)
        self.assertTrue((smoke / 'trees').is_dir())

        omitted = self._g1_config()
        self.assertNotIn('progressive_tree', omitted)
        omitted_dir = self._run('rollback-omitted', omitted, tasks=_tasks()[:1], fail_first=False)
        self.assertFalse((omitted_dir / 'trees').exists())
        omitted_state = read_json(omitted_dir / 'checkpoint.json')
        self.assertEqual([item['report']['task_id'] for item in omitted_state['completed']], ['task-0'])
        self.assertNotIn('current_tree_version', omitted_state)

        disabled = self._group_config('g2')
        disabled['progressive_tree'] = {'enabled': False}
        disabled_dir = self._run('rollback-disabled', disabled, tasks=_tasks()[:1], fail_first=False)
        self.assertFalse((disabled_dir / 'trees').exists())
        disabled_state = read_json(disabled_dir / 'checkpoint.json')
        self.assertNotIn('current_tree_version', disabled_state)
        self.assertNotIn('pending_pool', disabled_state)
        self.assertNotIn('prediction_ledger', disabled_state)

        source = self._interrupt_after_one(self._g1_config())
        original = (source / 'checkpoint.json').read_bytes()
        self.assertNotIn('current_tree_version', read_json(source / 'checkpoint.json'))
        copy_dir = Path(self.tmp.name) / 'old-resume'
        shutil.copytree(source, copy_dir)
        saved = read_json(copy_dir / 'config.json')
        tasks = read_json(copy_dir / 'task-manifest.json')
        AcceptanceBackend.barrier = threading.Barrier(5)
        AcceptanceBackend.fail_first = False
        resumed = run_experiment(
            tasks, saved, str(copy_dir), backend_factory=AcceptanceBackend,
            model_factory=_client(), resume=True,
        )
        self.assertEqual([item['task_id'] for item in resumed], ['task-0', 'task-1'])
        restored = read_json(copy_dir / 'checkpoint.json')
        self.assertEqual([item['report']['task_id'] for item in restored['completed']], ['task-0', 'task-1'])
        self.assertNotIn('current_tree_version', restored)
        self.assertNotIn('pending_pool', restored)
        self.assertNotIn('prediction_ledger', restored)
        self.assertFalse((copy_dir / 'trees').exists())
        self.assertEqual((source / 'checkpoint.json').read_bytes(), original)
        self.assertEqual((ROOT / 'configs' / 'agent' / 'progressive-g4-predictive.yaml').read_bytes(), g4_before)

    def _g1_config(self):
        config = load_config(ROOT / _GROUPS['g2'][0])
        config.pop('progressive_tree', None)
        return self._offline(config, tree=False)

    def _group_config(self, name):
        return self._offline(load_config(ROOT / _GROUPS[name][0]), tree=True)

    def _offline(self, config, *, tree):
        config = copy.deepcopy(config)
        for role, name in (
            ('model', 'solver'), ('judge_model', 'judge'), ('skill_editor_model', 'editor'),
            ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst'),
        ):
            config[role]['name'] = name
        if tree:
            config['progressive_tree']['tree'] = str(self.seed)
        return config

    def _run(self, name, config, tasks=None, fail_first=False):
        output = Path(self.tmp.name) / name
        tasks = copy.deepcopy(tasks if tasks is not None else _tasks())
        AcceptanceBackend.barrier = threading.Barrier(5)
        AcceptanceBackend.fail_first = fail_first
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        routing = patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25'))
        repo = patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25'))
        with gate, routing, repo:
            run_experiment(
                tasks, config, str(output), backend_factory=AcceptanceBackend,
                model_factory=_client(),
            )
        return output

    def _interrupt_after_one(self, config):
        output = Path(self.tmp.name) / 'old-interrupt'
        real_write = checkpoints.write_json

        def interrupt(path, payload):
            if Path(path).name == 'checkpoint.json' and len(payload.get('completed') or []) >= 2:
                raise KeyboardInterrupt
            real_write(path, payload)

        AcceptanceBackend.barrier = threading.Barrier(5)
        AcceptanceBackend.fail_first = False
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        routing = patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25'))
        repo = patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25'))
        with gate, routing, repo, patch('rsi.experiment.checkpoints.write_json', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_experiment(
                    _tasks()[:2], config, str(output), backend_factory=AcceptanceBackend,
                    model_factory=_client(),
                )
        return output

    def _summarize(self, runs):
        json_path = Path(self.tmp.name) / 'summary.json'
        markdown_path = Path(self.tmp.name) / 'summary.md'
        completed = subprocess.run(
            [sys.executable, str(ROOT / 'scripts' / 'summarize_progressive_runs.py'),
             *[str(path) for path in runs.values()],
             '--json', str(json_path), '--markdown', str(markdown_path)],
            check=True, capture_output=True, text=True, encoding='utf-8',
        )
        payload = json.loads(json_path.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(completed.stdout), payload)
        return payload, markdown_path.read_text(encoding='utf-8')

    def _assert_g1(self, output):
        checkpoint = read_json(output / 'checkpoint.json')
        self.assertEqual(len(checkpoint['completed']), 5)
        self.assertFalse((output / 'trees').exists())
        self.assertNotIn('current_tree_version', checkpoint)

    def _assert_g2(self, output):
        self.assertTrue((output / 'trees' / 'current.json').is_file())
        self.assertFalse((output / 'trees' / 'predictions.json').exists())
        checkpoint = read_json(output / 'checkpoint.json')
        self.assertEqual(checkpoint['initial_tree_version'], checkpoint['current_tree_version'])
        for index in range(5):
            audit = read_json(output / f'task-{index}' / 'exploration-diversity.json')
            self.assertEqual(audit['roles'] if 'roles' in audit else [item['role'] for item in audit['rollouts']],
                             [None, None, None, None, None])
            self.assertFalse(audit['pattern_broken'])

    def _assert_g3(self, output):
        self.assertFalse((output / 'trees' / 'predictions.json').exists())
        for index in range(5):
            audit = read_json(output / f'task-{index}' / 'exploration-diversity.json')
            self.assertTrue(audit['pattern_broken'])
            self.assertGreaterEqual(audit['distinct_first_checks'], 3)
            self.assertEqual(audit['open_edge_rollouts'], [4])
        update = read_json(output / 'task-0' / 'update.json')
        self.assertNotEqual(update.get('tree_decision'), 'leaf_accepted')

    def _assert_g4(self, output):
        checkpoint = read_json(output / 'checkpoint.json')
        self.assertNotEqual(checkpoint['initial_tree_version'], checkpoint['current_tree_version'])
        update = read_json(output / 'task-0' / 'update.json')
        if update.get('tree_decision') != 'leaf_accepted':
            detail = output / 'task-0' / 'expansion' / 'expansion.json'
            text = detail.read_text(encoding='utf-8') if detail.is_file() else ''
            self.fail(f"{update.get('tree_decision')}\n{text[:2000]}")
        predictions = read_json(output / 'trees' / 'predictions.json')
        variants = read_json(output / 'trees' / 'variant-verifications.json')
        metrics = read_json(output / 'trees' / 'prediction-metrics.json')
        self.assertEqual(sorted(item['status'] for item in predictions['predictions']), ['expired', 'hit'])
        self.assertEqual(metrics['predictions']['hit_count'], 1)
        self.assertEqual(metrics['predictions']['expired_count'], 1)
        self.assertEqual(metrics['predictions']['hit_rate'], 0.5)
        self.assertTrue(variants['entries'])
        self.assertTrue(all(item['stress_outcome'] == 'bypassed_or_unverified' for item in variants['entries']))
        self.assertEqual(metrics['variant_verifications']['stress_leaf_accepted_count'], 0)
        self.assertEqual(metrics['variant_verifications']['stress_test_count'], 3)
        audit = read_json(output / 'task-0' / 'exploration-diversity.json')
        self.assertTrue(audit['pattern_broken'])
        self.assertGreaterEqual(audit['distinct_first_checks'], 3)
        self.assertEqual(audit['open_edge_rollouts'], [4])


if __name__ == '__main__':
    unittest.main()
