"""Sealed forecasts, later real-task outcomes, and all-pass stress tests."""
import hashlib
import inspect
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.expansion.prediction import seal_predictions
from rsi.experiment import checkpoints
from rsi.skills.progressive_tree import initial_context, load_tree, settings
from test_core_baseline import test_config


OFFICIAL = ROOT / 'skills/progressive/parameter-defaults.yaml'
POINTER = ROOT / 'skills/progressive/current.json'
CLICK = ROOT / 'skills/progressive/click-parameter-defaults.yaml'
PROTECTED = {
    OFFICIAL: '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    POINTER: 'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    CLICK: 'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
}
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
BULLET = ('- **File priority:** when a repository config sets priority to file, '
          'run `apply-file-priority` before an environment override.')
STRESS_BULLET = ('- **Stress gap:** when a sibling entry sets the priority, '
                 'run `apply-stress-gap` before the file priority.')
MECHANISM = {
    'category': 'configuration',
    'trigger_conditions': 'A repository config file and the environment both supply a priority value.',
    'anti_pattern': 'Letting an environment override replace an explicit file priority.',
    'invariant_behavior': 'VERSION_CONFIG_FILE_WINS_OVER_ENV',
    'check': 'Read the config file again and confirm its priority value is the one that was applied.',
    'applicability_boundary': 'Applies when the config file explicitly sets priority to file.',
    'candidate_skill_bullet': BULLET,
    'search_hints': ['priority', 'config'],
    'excluded_symbols': ['load_config'],
}
STRESS_MECHANISM = {
    **MECHANISM,
    'trigger_conditions': 'A sibling entry supplies the priority after the file was already read.',
    'invariant_behavior': 'STRESS_GAP_SIBLING_ENTRY',
    'candidate_skill_bullet': STRESS_BULLET,
}
STRESS_IMAGE = 'example.invalid/stress:probe'
STRESS_BASE = 'a' * 40
STRESS_PATCH = 'diff --git a/probe.txt b/probe.txt\n'
STRESS_PROMPTS = {
    'apply-stress-gap': 'STRESS_NEW_GAP\nChange the sibling entry.',
    'apply-file-priority': 'STRESS_EXECUTE_OLD\nExercise the stored leaf.',
    'bypass-pass': 'STRESS_BYPASS\nSolve without the stored leaf.',
}


def _bash(command):
    return f'```bash\n{command}\n```'


def _commands(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _blob(messages):
    return '\n'.join(message.get('content') or '' for message in messages)


def decide_show(messages):
    if 'rsi-tree show' not in _commands(messages):
        return _bash('rsi-tree show')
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


def decide_blind(messages):
    """Open the stored leaf from the check listing and skip the check command."""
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
        for line in render.splitlines():
            match = re.match(r'child:\s+(\S+)\s+\|', line.strip())
            if match and match.group(1).startswith('l2-'):
                command = f'rsi-tree expand {match.group(1)}'
                if command not in commands:
                    return _bash(command)
        return _bash(SUBMIT)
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
        return _bash(SUBMIT)
    if 'STRESS_BLIND_OPEN' in text:
        return decide_blind(messages)
    if 'NAVIGATE' in text or 'STRESS_EXECUTE_OLD' in text or 'STRESS_NEW_GAP' in text:
        return decide_learn(messages)
    return decide_show(messages)


def _seed(path):
    document = {
        'schema': 1, 'id': 'predict-seed', 'root': 'l0-root',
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


class PredictionEnvironment:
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


class PredictionBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task, self.folder = task, Path(folder)
        self.commands = []
        self.env = PredictionEnvironment(self)
        if self.barrier is not None and not str(task.get('id', '')).startswith('synth-'):
            self.barrier.wait(timeout=30)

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
            prompt = self.task.get('prompt') or ''
            return {
                'success': bool(expected) and expected in (artifact or ''),
                'checked_behavior': 'CHECKED_BEHAVIOR_FALSE' not in prompt,
            }
        prompt = self.task.get('prompt') or ''
        if 'ALL_PASS' in prompt or self.folder.name != 'rollout-4':
            return {'success': True, 'checked_behavior': True}
        return {'success': False, 'checked_behavior': True}

    def close(self):
        return None


def _client(sink, prediction_fn, stress_action=None, stress_prompt=None):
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
            self.n_calls += 1
            system = messages[0].get('content', '') if messages else ''
            user = messages[1].get('content', '') if len(messages) > 1 else ''
            sink.requests.append((system, user))
            if system.startswith('PROGRESSIVE_PREDICTION_REQUEST'):
                return {'content': prediction_fn(user)}
            if system.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                data = json.loads(user)
                if data.get('purpose') == 'stress':
                    action = stress_action
                    return {'content': json.dumps({
                        'action': action,
                        'prompt': stress_prompt or STRESS_PROMPTS[action],
                        'issue_description': 'Stress the sealed condition.',
                        'benchmark': 'swe',
                        'bug_patch': STRESS_PATCH,
                        'target_tests': [action],
                        'instance': {
                            'image': STRESS_IMAGE,
                            'base_commit': STRESS_BASE,
                            'repo': 'acme',
                        },
                    })}
                return {'content': json.dumps({
                    'action': 'apply-file-priority',
                    'prompt': 'NAVIGATE\nOpen the config priority check and follow the selected leaf.',
                    'issue_description': 'File priority was ignored.',
                })}
            if system.startswith('You are a senior software-engineering Skill Optimizer'):
                payload = STRESS_MECHANISM if '"stress": true' in user else MECHANISM
                return {'content': json.dumps(payload)}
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


def _forecast_reply(user):
    task_id = json.loads(user)['task']['id']
    if task_id != 'task-0':
        return json.dumps({'abstain': False, 'predictions': []})
    return json.dumps({'abstain': False, 'predictions': [
        {'contract_id': 'l0-root', 'target_leaf_id': 'l2-file',
         'condition_change': 'PREDICT_CONDITION_ALPHA', 'rationale': 'PREDICT_RATIONALE_ALPHA',
         'observable_signals': ['OBS_SIGNAL_ALPHA']},
        {'contract_id': 'l0-root', 'target_leaf_id': None,
         'condition_change': 'PREDICT_CONDITION_BETA', 'rationale': 'PREDICT_RATIONALE_BETA',
         'observable_signals': ['OBS_SIGNAL_BETA']},
    ]})


def _recover_reply(user):
    task_id = json.loads(user)['task']['id']
    if task_id != 'task-0':
        return json.dumps({'abstain': False, 'predictions': []})
    return json.dumps({'abstain': False, 'predictions': [{
        'contract_id': 'l0-root', 'target_leaf_id': 'l2-file',
        'condition_change': 'PREDICT_CONDITION_RECOVER', 'rationale': 'PREDICT_RATIONALE_RECOVER',
        'observable_signals': ['UNSEEN_RECOVER_SIGNAL'],
    }]})


def _stress_reply(user):
    return json.dumps({'abstain': False, 'predictions': [{
        'contract_id': 'l0-root', 'target_leaf_id': 'l2-file',
        'condition_change': 'PREDICT_CONDITION_STRESS', 'rationale': 'PREDICT_RATIONALE_STRESS',
        'observable_signals': ['UNSEEN_STRESS_SIGNAL'],
    }]})


def _system_text(trajectory):
    return next(message['content'] for message in trajectory['messages'] if message['role'] == 'system')


def _user_text(trajectory):
    return next(message['content'] for message in trajectory['messages'] if message['role'] == 'user')


def _env_commands(trajectory):
    return [event.get('command') for event in trajectory.get('tree_navigation') or []
            if event.get('kind') == 'environment']


def _order_reply(user):
    task_id = json.loads(user)['task']['id']
    if task_id == 'task-0':
        return json.dumps({'abstain': False, 'predictions': [{
            'contract_id': 'l0-root', 'target_leaf_id': 'l2-file',
            'condition_change': 'PREDICT_CONDITION_ALPHA', 'rationale': 'PREDICT_RATIONALE_ALPHA',
            'observable_signals': ['OBS_SIGNAL_ALPHA'],
        }]})
    if task_id == 'task-1':
        return json.dumps({'abstain': False, 'predictions': [{
            'contract_id': 'l0-root', 'target_leaf_id': 'l2-file',
            'condition_change': 'PREDICT_CONDITION_NEXT', 'rationale': 'PREDICT_RATIONALE_NEXT',
            'observable_signals': ['OBS_SIGNAL_ALPHA'],
        }]})
    return json.dumps({'abstain': False, 'predictions': []})


class ProgressivePredictionTests(unittest.TestCase):
    def setUp(self):
        self._protected = {path: path.read_bytes() for path in PROTECTED}
        for path, digest in PROTECTED.items():
            self.assertEqual(hashlib.sha256(self._protected[path]).hexdigest(), digest)
        self.addCleanup(self._files_unchanged)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)
        PredictionBackend.barrier = threading.Barrier(5)
        self.requests = []

    def _files_unchanged(self):
        for path, raw in self._protected.items():
            self.assertEqual(path.read_bytes(), raw)

    def _config(self, prediction=None):
        config = test_config()
        block = {'enabled': True, 'tree': str(self.seed)}
        if prediction is not None:
            block['prediction'] = prediction
        config['progressive_tree'] = block
        config['expansion'] = {'mode': 'off', 'asymmetric': 'A'}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'), ('skill_editor_model', 'editor'),
                           ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst')):
            config[role]['name'] = name
        return config

    def _run(self, tasks, output, prediction_fn, prediction=None, stress_action=None, stress_prompt=None):
        sink = type('Sink', (), {'requests': []})()
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        with gate:
            reports = run_experiment(
                tasks, self._config(prediction), output, backend_factory=PredictionBackend,
                model_factory=_client(sink, prediction_fn, stress_action, stress_prompt))
        self.requests = sink.requests
        return reports

    def _task(self, task_id, prompt, navigate=False):
        text = prompt + ('\nNAVIGATE' if navigate else '')
        return {'id': task_id, 'repo': 'acme', 'benchmark': 'swe', 'prompt': text}

    def test_sealed_forecasts_hit_or_expire_without_reading_the_future(self):
        self.assertNotIn('tasks', inspect.signature(seal_predictions).parameters)
        output = Path(self.tmp.name) / 'forecast'
        tasks = [
            self._task('task-0', 'Fix the visible priority issue\nALL_PASS'),
            self._task('task-1', 'Fix the visible priority issue\nALL_PASS\nOBS_SIGNAL_ALPHA'),
            self._task('task-2', 'Fix the visible priority issue\nALL_PASS\nFUTURE_ONLY_TASK_THREE'),
        ]
        self._run(tasks, output, _forecast_reply, {
            'enabled': True, 'max_per_task': 2, 'horizon': 1, 'stress_test_all_pass': False,
        })
        requests = [(system, user) for system, user in self.requests
                    if system.startswith('PROGRESSIVE_PREDICTION_REQUEST')]
        self.assertEqual(len(requests), 3)
        by_task = {json.loads(user)['task']['id']: user for _system, user in requests}
        self.assertNotIn('task-1', by_task['task-0'])
        self.assertNotIn('task-2', by_task['task-0'])
        self.assertNotIn('OBS_SIGNAL_ALPHA', by_task['task-0'])
        self.assertNotIn('FUTURE_ONLY_TASK_THREE', by_task['task-0'])
        self.assertNotIn('task-2', by_task['task-1'])
        self.assertNotIn('FUTURE_ONLY_TASK_THREE', by_task['task-1'])
        hidden = ('PREDICT_CONDITION_ALPHA', 'PREDICT_RATIONALE_ALPHA',
                  'PREDICT_CONDITION_BETA', 'PREDICT_RATIONALE_BETA')
        system = _system_text(read_json(output / 'task-1/rollout-0/trajectory.json'))
        guide = initial_context(load_tree(self.seed))
        self.assertIn(guide, system)
        for text in hidden:
            self.assertNotIn(text, system)
        for path in (output / 'trees/versions').glob('*.yaml'):
            raw = path.read_text(encoding='utf-8')
            for text in hidden:
                self.assertNotIn(text, raw)
        ledger = read_json(output / 'trees/predictions.json')
        self.assertEqual([item['status'] for item in ledger['predictions']], ['hit', 'expired'])
        hit, expired = ledger['predictions']
        self.assertEqual(hit['hit_task_id'], 'task-1')
        self.assertEqual(hit['hit_task_index'], 1)
        self.assertEqual(hit['matched_signals'], ['OBS_SIGNAL_ALPHA'])
        self.assertNotIn('hit_task_id', expired)
        metrics = read_json(output / 'trees/prediction-metrics.json')
        self.assertEqual(metrics['predictions']['hit_count'], 1)
        self.assertEqual(metrics['predictions']['expired_count'], 1)
        self.assertEqual(metrics['predictions']['hit_rate'], 0.5)
        self.assertEqual(metrics['variant_verifications']['stress_test_count'], 0)

    def test_thin_evidence_abstains_instead_of_inventing_a_forecast(self):
        output = Path(self.tmp.name) / 'abstain'
        self._run([self._task('task-0', 'Fix the visible priority issue\nALL_PASS')], output,
                  lambda _user: json.dumps({'abstain': True, 'reason': 'evidence is thin', 'predictions': []}),
                  {'enabled': True, 'stress_test_all_pass': False})
        ledger = read_json(output / 'trees/predictions.json')
        self.assertEqual(ledger['predictions'], [])
        self.assertEqual(ledger['abstain_count'], 1)
        self.assertEqual(ledger['abstentions'][0]['reason'], 'evidence is thin')
        metrics = read_json(output / 'trees/prediction-metrics.json')['predictions']
        self.assertEqual(metrics['abstain_count'], 1)
        self.assertEqual(metrics['abstain_rate'], 1.0)
        self.assertEqual(metrics['sealed_count'], 0)
        self.assertIsNone(metrics['hit_rate'])

    def _stress(self, name, action, prompt=None):
        output = Path(self.tmp.name) / name
        task = self._task(name, 'Fix the visible priority issue\nALL_PASS', navigate=True)
        self._run([task], output, _stress_reply, {
            'enabled': True, 'max_per_task': 1, 'horizon': 3, 'stress_test_all_pass': True,
        }, stress_action=action, stress_prompt=prompt)
        return output

    def test_all_pass_stress_writes_a_leaf_without_marking_the_forecast_hit(self):
        output = self._stress('stress-gap', 'apply-stress-gap')
        state, _saved, _groups = checkpoints.resume_request(output)
        update = state['completed'][0]['update']
        self.assertEqual(update['tree_decision'], 'stress_test_leaf_accepted')
        self.assertTrue(update['tree_accepted'])
        self.assertNotEqual(update['before_tree_version'], update['after_tree_version'])
        self.assertEqual([update['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        ledger = read_json(output / 'trees/predictions.json')
        self.assertEqual(ledger['predictions'][0]['status'], 'sealed')
        self.assertNotIn('hit_task_id', ledger['predictions'][0])
        receipt = read_json(output / 'trees/variant-verifications.json')['entries'][0]
        self.assertEqual(receipt['stress_outcome'], 'stress_test_leaf_accepted')
        metrics = read_json(output / 'trees/prediction-metrics.json')
        self.assertEqual(metrics['variant_verifications']['stress_leaf_accepted_count'], 1)
        self.assertEqual(metrics['variant_verifications']['stress_boundary_verified_count'], 0)
        self.assertEqual(metrics['predictions']['hit_count'], 0)
        self.assertIsNone(metrics['predictions']['hit_rate'])
        self.assertTrue((output / 'stress-gap/expansion/stress-test/gate').is_dir())

    def test_executed_old_leaf_is_a_boundary_receipt_and_not_a_hit(self):
        output = self._stress('stress-old', 'apply-file-priority')
        state, _saved, _groups = checkpoints.resume_request(output)
        update = state['completed'][0]['update']
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['before_tree_version'], update['after_tree_version'])
        self.assertEqual(len(list((output / 'trees/versions').glob('*.yaml'))), 1)
        ledger = read_json(output / 'trees/predictions.json')
        self.assertEqual(ledger['predictions'][0]['status'], 'sealed')
        receipt = read_json(output / 'trees/variant-verifications.json')['entries'][0]
        self.assertEqual(receipt['stress_outcome'], 'boundary_verified_on_version')
        self.assertEqual(receipt['tree_version'], update['after_tree_version'])
        self.assertEqual(receipt['condition_change'], 'PREDICT_CONDITION_STRESS')
        self.assertTrue(receipt['grade']['success'])
        metrics = read_json(output / 'trees/prediction-metrics.json')['variant_verifications']
        self.assertEqual(metrics['stress_boundary_verified_count'], 1)
        self.assertEqual(metrics['stress_leaf_accepted_count'], 0)
        self.assertEqual(metrics['stress_test_count'], 1)

    def test_bypassing_the_old_leaf_is_not_a_verified_boundary(self):
        output = self._stress('stress-bypass', 'bypass-pass')
        state, _saved, _groups = checkpoints.resume_request(output)
        update = state['completed'][0]['update']
        self.assertEqual(update['before_tree_version'], update['after_tree_version'])
        receipt = read_json(output / 'trees/variant-verifications.json')['entries'][0]
        self.assertEqual(receipt['stress_outcome'], 'bypassed_or_unverified')
        self.assertEqual(read_json(output / 'trees/predictions.json')['predictions'][0]['status'], 'sealed')
        metrics = read_json(output / 'trees/prediction-metrics.json')['variant_verifications']
        self.assertEqual(metrics['stress_unverified_count'], 1)
        self.assertEqual(metrics['stress_boundary_verified_count'], 0)

    def test_resume_does_not_reseal_or_rewrite_the_leaf(self):
        output = Path(self.tmp.name) / 'resume'
        tasks = [
            self._task('task-0', 'Fix the visible priority issue\nNAVIGATE'),
            self._task('task-1', 'Fix the visible priority issue\nALL_PASS\nNAVIGATE'),
        ]
        config = self._config({'enabled': True, 'max_per_task': 1, 'horizon': 3, 'stress_test_all_pass': False})
        real_write = checkpoints.write_json

        def fail_commit(path, value):
            if Path(path).name == 'checkpoint.json' and value.get('completed'):
                raise KeyboardInterrupt('before commit')
            return real_write(path, value)

        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        factory = _client(type('Sink', (), {'requests': []})(), _recover_reply)
        with gate:
            with patch('rsi.experiment.checkpoints.write_json', side_effect=fail_commit), \
                    self.assertRaises(KeyboardInterrupt):
                run_experiment(tasks, config, output, backend_factory=PredictionBackend, model_factory=factory)
            state, _saved, _groups = checkpoints.resume_request(output)
            self.assertEqual(state['completed'], [])
            self.assertEqual(state['current_tree_version'], state['initial_tree_version'])
            self.assertEqual(read_json(output / 'trees/predictions.json')['predictions'], [])
            run_experiment(tasks, config, output, resume=True, backend_factory=PredictionBackend,
                           model_factory=factory)
        state, _saved, _groups = checkpoints.resume_request(output)
        self.assertEqual(len(state['completed']), 2)
        self.assertTrue(state['completed'][0]['update']['tree_accepted'])
        self.assertEqual(len(list((output / 'trees/versions').glob('*.yaml'))), 2)
        ledger = read_json(output / 'trees/predictions.json')
        self.assertEqual(len(ledger['predictions']), 1)
        self.assertEqual(ledger['predictions'][0]['status'], 'sealed')
        self.assertEqual(ledger['predictions'][0]['sealed_at_task_id'], 'task-0')
        self.assertEqual(len({item['prediction_id'] for item in state['prediction_ledger']['predictions']}), 1)

    def test_prediction_settings_reject_illegal_values_and_default_off(self):
        tree = str(self.seed)
        enabled = {'enabled': True, 'tree': tree}
        self.assertEqual(settings({'progressive_tree': enabled})['prediction'], {'enabled': False})
        self.assertEqual(settings({'progressive_tree': {**enabled, 'allocation': 'complementary'}})['allocation'],
                         'complementary')
        self.assertEqual(settings({}), {'enabled': False})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {**enabled, 'prediction': {'enabled': True, 'max_per_task': True}}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {**enabled, 'prediction': {'enabled': True, 'horizon': False}}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {**enabled, 'prediction': {'enabled': True, 'horizon': 0}}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {**enabled, 'prediction': {'enabled': True, 'window': 2}}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {**enabled, 'prediction': {'enabled': False, 'horizon': 3}}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {'enabled': False, 'prediction': {'enabled': True}}})
        output = Path(self.tmp.name) / 'off'
        self._run([self._task('task-0', 'Fix the visible priority issue\nALL_PASS')], output,
                  lambda _user: json.dumps({'abstain': True, 'reason': 'should not be called', 'predictions': []}))
        self.assertFalse((output / 'trees/predictions.json').exists())
        self.assertFalse(any(system.startswith('PROGRESSIVE_PREDICTION_REQUEST') for system, _user in self.requests))
        self.assertNotIn('prediction_ledger', read_json(output / 'checkpoint.json'))

    def test_gate_receives_the_variant_generate_variant_returned(self):
        source = (ROOT / 'rsi/expansion/prediction.py').read_text(encoding='utf-8')
        self.assertNotIn('follow the opened leaf', source)
        self.assertNotIn('Read the config priority check', source)
        seen = []
        from rsi.expansion import tree_learning
        real_solve = tree_learning._solve

        def spy(config, skill, mechanism, mount, variant, folder, model_factory, backend_factory, tree_path):
            seen.append(json.loads(json.dumps(variant)))
            return real_solve(
                config, skill, mechanism, mount, variant, folder, model_factory, backend_factory, tree_path)

        output = Path(self.tmp.name) / 'stress-identity'
        task = self._task('stress-identity', 'Fix the visible priority issue\nALL_PASS', navigate=True)
        with patch('rsi.expansion.tree_learning._solve', spy):
            self._run([task], output, _stress_reply, {
                'enabled': True, 'max_per_task': 1, 'horizon': 3, 'stress_test_all_pass': True,
            }, stress_action='apply-stress-gap')
        saved = read_json(output / 'stress-identity/expansion/stress-test/diverge/variant.json')
        self.assertEqual(seen, [saved])
        self.assertEqual(saved['prompt'], STRESS_PROMPTS['apply-stress-gap'])
        self.assertEqual(saved['instance']['image'], STRESS_IMAGE)
        self.assertEqual(saved['instance']['base_commit'], STRESS_BASE)
        self.assertEqual(saved['bug_patch'], STRESS_PATCH)
        self.assertEqual(saved['target_tests'], ['apply-stress-gap'])
        probe = read_json(output / 'stress-identity/expansion/stress-test/probe/rollout-0/trajectory.json')
        gate = read_json(output / 'stress-identity/expansion/stress-test/gate/rollout-0/trajectory.json')
        self.assertIn(saved['prompt'], _user_text(gate))
        self.assertIn(saved['prompt'], _user_text(probe))
        self.assertNotIn('follow the opened leaf', _user_text(gate))
        self.assertNotIn('follow the opened leaf', _user_text(probe))
        self.assertIn('apply-file-priority', _env_commands(probe))
        self.assertNotIn('apply-stress-gap', _env_commands(probe))
        self.assertIn('apply-stress-gap', _env_commands(gate))
        state, _saved, _groups = checkpoints.resume_request(output)
        update = state['completed'][0]['update']
        self.assertEqual(update['tree_decision'], 'stress_test_leaf_accepted')
        self.assertEqual(read_json(output / 'trees/predictions.json')['predictions'][0]['status'], 'sealed')

    def test_blind_open_of_the_old_leaf_is_not_a_verified_boundary(self):
        output = self._stress(
            'stress-blind', 'apply-file-priority',
            'STRESS_BLIND_OPEN\nOpen the stored leaf without the check.')
        state, _saved, _groups = checkpoints.resume_request(output)
        update = state['completed'][0]['update']
        self.assertEqual(update['before_tree_version'], update['after_tree_version'])
        probe = read_json(output / 'stress-blind/expansion/stress-test/probe/rollout-0/trajectory.json')
        commands = _env_commands(probe)
        self.assertNotIn('check-config-priority', commands)
        self.assertIn('apply-file-priority', commands)
        receipt = read_json(output / 'trees/variant-verifications.json')['entries'][0]
        self.assertEqual(receipt['stress_outcome'], 'bypassed_or_unverified')
        self.assertNotEqual(receipt['stress_outcome'], 'boundary_verified_on_version')
        self.assertEqual(read_json(output / 'trees/predictions.json')['predictions'][0]['status'], 'sealed')
        metrics = read_json(output / 'trees/prediction-metrics.json')['variant_verifications']
        self.assertEqual(metrics['stress_unverified_count'], 1)
        self.assertEqual(metrics['stress_boundary_verified_count'], 0)

    def test_unchecked_pass_is_not_a_verified_boundary(self):
        output = self._stress(
            'stress-unchecked', 'apply-file-priority',
            'STRESS_EXECUTE_OLD\nCHECKED_BEHAVIOR_FALSE\nExercise the stored leaf.')
        state, _saved, _groups = checkpoints.resume_request(output)
        update = state['completed'][0]['update']
        self.assertEqual(update['before_tree_version'], update['after_tree_version'])
        receipt = read_json(output / 'trees/variant-verifications.json')['entries'][0]
        self.assertEqual(receipt['stress_outcome'], 'bypassed_or_unverified')
        self.assertEqual(receipt['grade'], {'success': True, 'checked_behavior': False})
        self.assertEqual(read_json(output / 'trees/predictions.json')['predictions'][0]['status'], 'sealed')
        metrics = read_json(output / 'trees/prediction-metrics.json')['variant_verifications']
        self.assertEqual(metrics['stress_boundary_verified_count'], 0)
        self.assertEqual(metrics['stress_unverified_count'], 1)

    def test_a_settled_hit_stays_settled_when_the_same_task_seals_another_forecast(self):
        output = Path(self.tmp.name) / 'order'
        tasks = [
            self._task('task-0', 'Fix the visible priority issue\nALL_PASS'),
            self._task('task-1', 'Fix the visible priority issue\nALL_PASS\nOBS_SIGNAL_ALPHA'),
        ]
        order = []
        from rsi.expansion import prediction as prediction_mod
        real_judge = prediction_mod.judge_predictions
        real_seal = prediction_mod.seal_predictions

        def judge_spy(*args, **kwargs):
            order.append(('judge', args[1]))
            return real_judge(*args, **kwargs)

        def seal_spy(*args, **kwargs):
            order.append(('seal', args[1]))
            return real_seal(*args, **kwargs)

        with patch('rsi.expansion.prediction.judge_predictions', judge_spy), \
                patch('rsi.expansion.prediction.seal_predictions', seal_spy):
            self._run(tasks, output, _order_reply, {
                'enabled': True, 'max_per_task': 1, 'horizon': 3, 'stress_test_all_pass': False,
            })
        self.assertEqual(order, [('judge', 0), ('seal', 0), ('judge', 1), ('seal', 1)])
        state, _saved, _groups = checkpoints.resume_request(output)
        ledger = read_json(output / 'trees/predictions.json')
        hit, fresh = ledger['predictions']
        self.assertEqual(hit['status'], 'hit')
        self.assertEqual(hit['hit_task_id'], 'task-1')
        self.assertEqual(hit['hit_task_index'], 1)
        self.assertEqual(hit['matched_signals'], ['OBS_SIGNAL_ALPHA'])
        self.assertEqual(fresh['status'], 'sealed')
        self.assertEqual(fresh['sealed_at_task_id'], 'task-1')
        self.assertEqual(fresh['sealed_at_task_index'], 1)
        self.assertNotIn('hit_task_id', fresh)
        self.assertEqual(fresh['observable_signals'], ['OBS_SIGNAL_ALPHA'])
        self.assertEqual(len({item['prediction_id'] for item in state['prediction_ledger']['predictions']}), 2)
