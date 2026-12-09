"""Fixes measured on the SQLFluff smoke: route choice, open root, forecasts, and leaf text."""
import hashlib
import importlib.util
import json
import re
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.expansion.mechanism import Mechanism
from rsi.expansion.pipeline import interpret_synth_grade, verification_basis
from rsi.expansion.prediction import (
    PREDICTION_REQUEST, empty_prediction_ledger, judge_predictions, seal_predictions,
)
from rsi.expansion.tree_learning import _mechanism_from_lesson, _plain_sentence, _solve_open_root
from rsi.skills.progressive_tree import (
    ProgressiveTreeSession, TreeEnvironment, action_evidence, initial_context, load_tree, rollout_guide, settings,
    stage_open_leaf_tree, verification_from_open_leaf,
)
from test_core_baseline import test_config


OFFICIAL_TREE = ROOT / 'skills/progressive/parameter-defaults.yaml'
OFFICIAL_POINTER = ROOT / 'skills/progressive/current.json'
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
BULLET = ('- **File priority:** when a repository config sets priority to file, '
          'run `apply-file-priority` before an environment override.')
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
PROTECTED = (
    'skills/progressive/parameter-defaults.yaml',
    'skills/progressive/current.json',
    'skills/progressive/click-parameter-defaults.yaml',
    'configs/agent/exp-c-mech-practice.yaml',
    'configs/agent/progressive-g2-shared.yaml',
    'configs/agent/progressive-g3-complementary.yaml',
    'configs/agent/progressive-g4-predictive.yaml',
    'configs/agent/progressive-g4-predictive-fallback-b.yaml',
    'configs/benchmark/click15-exp-c-mech-practice.yaml',
    'configs/benchmark/click15-progressive-g2-shared.yaml',
    'configs/benchmark/click15-progressive-g3-complementary.yaml',
    'configs/benchmark/click15-progressive-g4-predictive.yaml',
    'configs/benchmark/click15-progressive-g4-predictive-fallback-b.yaml',
)
SEED_HASHES = {
    'skills/progressive/parameter-defaults.yaml':
        '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    'skills/progressive/current.json':
        'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    'skills/progressive/click-parameter-defaults.yaml':
        'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
}


class Scenario:
    mode = 'probe-on-2'


_LOCAL = threading.local()
INDUCED = []
INDUCED_LOCK = threading.Lock()


def _bash(command):
    return f'```bash\n{command}\n```'


def _commands(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _render(messages):
    for message in reversed(messages):
        content = message.get('content') or ''
        if re.search(r'^node: ', content, re.M):
            return content
    return ''


def _seed(path):
    leaf = lambda node_id, title, operation: {
        'level': 2, 'kind': 'skill', 'title': title, 'summary': title + '。',
        'premise': '这个槽位还没有经过失败路径的验收。',
        'operation': operation, 'verification': '再次读取配置优先级。',
    }
    document = {
        'schema': 1, 'id': 'learn-seed', 'root': 'l0-root',
        'nodes': {
            'l0-root': {'level': 0, 'kind': 'contract', 'title': '配置读取', 'summary': '先做检查。',
                        'body': '展开配置优先级检查，再根据观察选择子节点。',
                        'children': ['l1-config-priority']},
            'l1-config-priority': {
                'level': 1, 'kind': 'check', 'title': '读取配置优先级来自文件还是环境',
                'summary': '执行仓库里的只读检查。',
                'body': 'NODE_BODY l1-config-priority\nconfig_priority=file -> priority_file\nconfig_priority=env -> priority_env',
                'check_command': 'check-config-priority',
                'outcomes': [
                    {'observation': 'priority_file', 'child': 'l2-file-slot', 'match': '(?m)^config_priority=file\\s*$'},
                    {'observation': 'priority_env', 'child': 'l2-env-slot', 'match': '(?m)^config_priority=env\\s*$'},
                ],
                'children': ['l2-file-slot', 'l2-env-slot'],
            },
            'l2-file-slot': leaf('l2-file-slot', '文件槽', 'NODE_BODY l2-file-slot\n槽位还没有验收过的动作。'),
            'l2-env-slot': leaf('l2-env-slot', '环境槽', 'NODE_BODY l2-env-slot\n沿用环境给出的优先级。'),
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')
    load_tree(path)


def _wrong(messages, command):
    if command not in _commands(messages):
        return _bash(command)
    return _bash(SUBMIT)


def _probe(messages, afterwards):
    commands = _commands(messages)
    render = _render(messages)
    if re.search(r'^kind: check\s*$', render, re.M):
        command = re.search(r'^check_command:\s*(\S+)\s*$', render, re.M).group(1)
        if command not in commands:
            return _bash(command)
        if afterwards not in commands:
            return _bash(afterwards)
        return _bash(SUBMIT)
    if re.search(r'^kind: contract\s*$', render, re.M):
        for line in render.splitlines():
            match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
            if match and '配置优先级' in match.group(2):
                return _bash(f'rsi-tree expand {match.group(1)}')
    if 'rsi-tree show' not in commands:
        return _bash('rsi-tree show')
    return _bash('rsi-tree back')


def _follow_check(messages):
    commands = _commands(messages)
    render = _render(messages)
    if re.search(r'^kind: skill\s*$', render, re.M):
        named = re.search(r'`([^`\n]+)`', render)
        if named:
            text = ' '.join(named.group(1).split())
            if re.fullmatch(r'[a-z][a-z0-9_-]{0,63}(?:\s+[A-Za-z0-9_./:@+-]+)*', text) and text not in commands:
                return _bash(text)
        return _bash(SUBMIT)
    if re.search(r'^kind: check\s*$', render, re.M):
        command = re.search(r'^check_command:\s*(\S+)\s*$', render, re.M).group(1)
        if commands.count(command) <= commands.count('rsi-tree back'):
            return _bash(command)
        observation = ''
        for message in reversed(messages):
            content = message.get('content') or ''
            if 'config_priority=' in content:
                observation = content
                break
        outcomes = dict(re.findall(r'^outcome:\s*(\S+)\s*->\s*(\S+)\s*$', render, re.M))
        for token, label in re.findall(r'(?m)^\s*(\S+) -> (\S+)\s*$', render):
            if token in observation and label in outcomes:
                return _bash(f'rsi-tree expand {outcomes[label]}')
        if 'rsi-tree back' in commands:
            return _bash(SUBMIT)
        return _bash('rsi-tree back')
    if not re.search(r'^kind: contract\s*$', render, re.M):
        return _bash('rsi-tree show')
    for line in render.splitlines():
        match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
        if match and '配置优先级' in match.group(2):
            return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def _open_follow(messages):
    commands = _commands(messages)
    render = _render(messages)
    if re.search(r'^kind: skill\s*$', render, re.M):
        named = re.search(r'`([^`\n]+)`', render)
        if named:
            text = ' '.join(named.group(1).split())
            if re.fullmatch(r'[a-z][a-z0-9_-]{0,63}(?:\s+[A-Za-z0-9_./:@+-]+)*', text) and text not in commands:
                return _bash(text)
        return _bash(SUBMIT)
    if not re.search(r'^kind: contract\s*$', render, re.M):
        return _bash('rsi-tree show')
    for line in render.splitlines():
        match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
        if match and match.group(1).startswith('l2-'):
            return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def _bypass(messages):
    if 'apply-file-priority' not in _commands(messages):
        return _bash('apply-file-priority')
    return _bash(SUBMIT)


def decide(messages):
    rollout = getattr(_LOCAL, 'rollout', '')
    task_id = str(getattr(_LOCAL, 'task_id', ''))
    mode = Scenario.mode
    if task_id.startswith('synth-'):
        if mode == 'open-bypass':
            return _bypass(messages)
        if mode in ('open-root', 'open-fail'):
            return _open_follow(messages)
        return _follow_check(messages)
    if mode == 'probe-on-2':
        if rollout == 'rollout-2':
            return _probe(messages, 'record-wrong-patch-2')
        if rollout == 'rollout-0':
            return _wrong(messages, 'record-wrong-patch-0')
        return _wrong(messages, 'apply-file-priority')
    if mode == 'success-probe':
        if rollout == 'rollout-4':
            return _probe(messages, 'apply-file-priority')
        if rollout in ('rollout-0', 'rollout-2'):
            return _wrong(messages, 'record-wrong-patch-' + rollout[-1])
        return _wrong(messages, 'apply-file-priority')
    return _wrong(messages, 'record-wrong-patch')


class SmokeEnvironment:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        self.owner.commands.append(command)
        if command == 'check-config-priority':
            label = 'env' if Scenario.mode == 'success-probe' and self.owner.folder.name == 'rollout-4' else 'file'
            return {'returncode': 0, 'output': f'config_priority={label}\n'}
        if command.startswith('record-wrong-patch') or command == 'apply-file-priority':
            return {'returncode': 0, 'output': 'recorded\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}

    def capture_workspace_baseline(self, base=None):
        return {'status': 'unavailable', 'diff': None, 'reason': 'not_a_git_work_tree'}


class SmokeBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task = task
        self.folder = Path(folder)
        self.commands = []
        self.closed = False
        self.env = SmokeEnvironment(self)
        _LOCAL.rollout = self.folder.name
        _LOCAL.task_id = task.get('id')
        if task.get('id') == 'task-0' and self.barrier is not None:
            self.barrier.wait(timeout=60)

    def artifact(self):
        named = [command for command in self.commands
                 if command.startswith('apply-') or command.startswith('record-wrong-patch')]
        return named[-1] if named else ''

    def score(self, artifact):
        if str(self.task.get('id', '')).startswith('synth-') and Scenario.mode == 'open-fail':
            return {'success': False, 'checked_behavior': True}
        return {'success': 'apply-file-priority' in (artifact or ''), 'checked_behavior': True}

    def close(self):
        self.closed = True


class SmokeModels:
    def __call__(self, config):
        class Client:
            def __init__(self):
                self.name = config['name']
                self.n_calls = 0
                self.cost = 0
                self.deadline = None
                self.last_finish_reason = 'stop'

            def get_template_vars(self):
                return {}

            def query(self, messages, **kwargs):
                self.n_calls += 1
                if self.name == 'solver':
                    return {'content': decide(messages)}
                if self.name == 'error_analyst':
                    raise AssertionError('error analyst is not part of this smoke')
                if self.name == 'success_analyst':
                    return {'content': (
                        '# Success Memory Item 1\n\n## Title\nCaller contracts\n\n'
                        '## Description\nPreserve original state.\n\n## Content\n'
                        'Inspect direct readers and verify raw state independently from resolved output.\n'
                    )}
                prompt = messages[0].get('content') or ''
                if prompt.startswith('You are a senior software-engineering Skill Optimizer'):
                    with INDUCED_LOCK:
                        INDUCED.append(messages[-1].get('content') or '')
                    return {'content': json.dumps(MECHANISM)}
                if prompt.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                    if Scenario.mode == 'open-no-variant':
                        return {'content': 'not-json'}
                    return {'content': json.dumps({
                        'action': 'apply-file-priority',
                        'prompt': 'Fix the visible priority issue',
                        'issue_description': 'File priority was ignored.',
                    })}
                value = {'reasoning': 'Retain a supported caller-contract verification procedure.',
                         'edits': [{'file': 'SKILL.md', 'op': 'append_to_section',
                                    'target_section': '# Test and diagnose',
                                    'content': 'Verify caller assumptions.'}],
                         'changelog_entries': ['Add caller-contract verification']}
                return {'content': '```json\n' + json.dumps(value) + '\n```'}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': self.n_calls * 10,
                        'output_tokens': self.n_calls * 5, 'cost_usd': 0}

        return Client()


def _empty_evolve(*args, **kwargs):
    folder = Path(kwargs.get('folder') or '')
    if folder.name == 'traditional-failure':
        if Scenario.mode != 'open-no-variant':
            raise AssertionError('fallback was not allowed')
        skill = args[2]
        text = (Path(skill) / 'SKILL.md').read_text(encoding='utf-8')
        return {
            'changes': {'SKILL.md': text.rstrip() + '\n' + BULLET + '\n'},
            'reason': 'pass lesson',
            'evidence_rollouts': [0],
            'completion': 'complete',
        }
    return {'changes': {}, 'reason': 'no success edit', 'evidence_rollouts': [], 'completion': 'no_changes'}


class ProgressiveSmokeFixTests(unittest.TestCase):
    def setUp(self):
        self.preserved = (OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)
        self.config = test_config()
        self.config['progressive_tree'] = {
            'enabled': True, 'tree': str(self.seed), 'allocation': 'shared',
            'prediction': {'enabled': False},
        }
        self.config['expansion'] = {'mode': 'off', 'asymmetric': 'A'}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'), ('skill_editor_model', 'editor'),
                           ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst')):
            self.config[role]['name'] = name
        SmokeBackend.barrier = threading.Barrier(5)
        INDUCED.clear()
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        evolve = patch('rsi.agent.runner.evolve_skill', side_effect=_empty_evolve)
        gate.start()
        evolve.start()
        self.addCleanup(gate.stop)
        self.addCleanup(evolve.stop)

    def tearDown(self):
        self.assertEqual((OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes()), self.preserved)

    def run_task(self, mode, *, asymmetric='A', open_root=False):
        Scenario.mode = mode
        self.config['expansion'] = {'mode': 'off', 'asymmetric': asymmetric}
        self.config['progressive_tree']['open_root_expansion'] = open_root
        output = Path(self.tmp.name) / mode
        run_experiment(
            [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
            self.config, output, backend_factory=SmokeBackend, model_factory=SmokeModels(),
        )
        return output, read_json(output / 'task-0/update.json')

    def test_probed_failure_route_supplies_m0_and_the_expansion(self):
        output, update = self.run_task('probe-on-2')
        self.assertEqual(update['tree_decision'], 'leaf_accepted')
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(update['source_mount']['rollout'], 2)
        self.assertEqual(update['source_mount']['observation'], 'priority_file')
        self.assertTrue((output / 'task-0/expansion/solve-m0').is_dir())
        self.assertTrue(INDUCED)
        evidence = json.loads(INDUCED[0])
        self.assertEqual(evidence['failed_rollout'], 2)
        self.assertIn('record-wrong-patch-2', evidence['wrong_patch'])
        self.assertNotIn('record-wrong-patch-0', evidence['wrong_patch'])
        tree = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        self.assertIn(update['tree_leaf']['leaf_id'], tree.nodes)
        self.assertEqual([update['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])

    def test_a_success_probe_never_votes_for_the_failure(self):
        output, update = self.run_task('success-probe')
        self.assertEqual(update['tree_decision'], 'mount_deferred')
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['source_mount']['rollout'], 0)
        self.assertEqual(update['source_mount']['reason'], 'source_rollout_has_no_classifiable_observation')
        self.assertFalse((output / 'task-0/expansion/solve-m0').exists())
        events = read_json(output / 'task-0/rollout-4/trajectory.json')['tree_navigation']
        self.assertTrue(any('config_priority=env' in (event.get('output') or '') for event in events))
        self.assertFalse((output / 'task-0/traditional-failure').exists())

    def test_open_root_writes_a_leaf_only_when_three_evidences_pass(self):
        output, update = self.run_task('open-root', asymmetric='B', open_root=True)
        self.assertEqual(update['tree_decision'], 'open_leaf_accepted')
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(update['fallback'], 'none')
        evidences = update['tree_evidences']
        self.assertEqual([evidences[name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(evidences['navigation']['reason'], 'open_root_expanded')
        tree = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        leaf = tree.nodes[update['tree_leaf']['leaf_id']]
        self.assertEqual(leaf.level, 2)
        self.assertIn(leaf.id, tree.nodes[tree.root].children)
        self.assertEqual(leaf.provenance['source'], 'cross_path_open_leaf')
        self.assertEqual(leaf.provenance['verification_tier'], 'cross_path_open_leaf')
        self.assertEqual(leaf.provenance['source_task_id'], 'task-0')
        self.assertEqual(leaf.calibration, {'provisional': False, 'cross_path_verified': True})
        self.assertEqual(leaf.title, 'File priority')
        self.assertNotEqual(leaf.title, 'Cross path candidate')
        self.assertIn('priority value', leaf.summary)
        self.assertNotEqual(leaf.summary, 'A candidate recorded directly under the contract.')
        self.assertNotIn('VERSION_CONFIG_FILE_WINS_OVER_ENV', tree.nodes[tree.root].body)
        events = read_json(output / 'task-0/expansion/solve-open/rollout-0/trajectory.json')['tree_navigation']
        expand = next(event for event in events if event.get('kind') == 'expand' and event.get('node_after') == leaf.id)
        before = [event.get('output') or '' for event in events if event.get('sequence', 0) < expand['sequence']]
        self.assertTrue(any(event.get('kind') == 'show' and event.get('node_after') == tree.root
                            and event.get('sequence', 0) < expand['sequence'] for event in events))
        self.assertFalse(any('VERSION_CONFIG_FILE_WINS_OVER_ENV' in text for text in before))
        self.assertEqual(expand.get('content_version'), update['tree_leaf']['version'])
        self.assertFalse((output / 'task-0/traditional-failure').exists())
        spec = importlib.util.spec_from_file_location(
            'summarize_progressive_runs', ROOT / 'scripts' / 'summarize_progressive_runs.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        funnel = module.summarize_run(output)['leaf_funnel']
        self.assertEqual(funnel['open_leaf_accepted'], 1)
        self.assertEqual(funnel['fallback_pass_leaf_accepted'], 0)
        self.assertEqual(funnel['leaf_accepted'], 0)

    def test_bypassing_or_failing_the_open_leaf_does_not_fall_back(self):
        bypass_output, bypass = self.run_task('open-bypass', asymmetric='B', open_root=True)
        self.assertEqual(bypass['tree_decision'], 'verification_rejected')
        self.assertEqual(bypass['tree_reason'], 'variant_solved_without_leaf')
        self.assertEqual(bypass['fallback'], 'none')
        self.assertFalse(bypass['tree_accepted'])
        self.assertFalse((bypass_output / 'task-0/traditional-failure').exists())

        failed_output, failed = self.run_task('open-fail', asymmetric='B', open_root=True)
        self.assertEqual(failed['tree_decision'], 'verification_rejected')
        self.assertNotEqual(failed.get('tree_reason'), 'grade_unknown')
        self.assertEqual(failed['fallback'], 'none')
        self.assertEqual(failed['tree_evidences']['tests']['status'], 'unsupported')
        self.assertFalse((failed_output / 'task-0/traditional-failure').exists())

    def test_missing_variant_on_an_open_root_still_uses_asymmetric_b(self):
        output, update = self.run_task('open-no-variant', asymmetric='B', open_root=True)
        self.assertEqual(update['tree_decision'], 'fallback_pass_leaf_accepted')
        self.assertEqual(update['fallback'], 'traditional_failure_analysis')
        self.assertTrue(update['tree_accepted'])
        tree = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        leaf = tree.nodes[update['tree_leaf']['leaf_id']]
        self.assertEqual(leaf.provenance['source'], 'origin_pass_fallback')
        self.assertTrue(leaf.calibration['provisional'])
        self.assertFalse(leaf.calibration['cross_path_verified'])
        self.assertIn('apply-file-priority', leaf.operation)

    def test_generic_import_signals_do_not_become_hits(self):
        tree = load_tree(self.seed)
        options = {'max_per_task': 2, 'horizon': 3}
        self.assertIn('Do not restate the repair steps', PREDICTION_REQUEST)
        self.assertIn('from pkg.core import', PREDICTION_REQUEST)

        def mixed(system, user):
            return json.dumps({'abstain': False, 'predictions': [
                {'contract_id': 'l0-root', 'target_leaf_id': None,
                 'condition_change': 'A later milestone reaches a private dialect boundary.',
                 'rationale': 'The current repair did not exercise that boundary.',
                 'observable_signals': ['from pkg.core import Linter', 'DIALECT_BOUNDARY_SIGNAL']},
                {'contract_id': 'l0-root', 'target_leaf_id': None,
                 'condition_change': 'A later milestone mentions only the package entry.',
                 'rationale': 'A bare import is true throughout the repository.',
                 'observable_signals': ['from pkg.core import Linter', 'ab']},
            ]})

        task = {'id': 'task-0', 'repo': 'pkg', 'prompt': 'Fix the current rule.'}
        ledger = seal_predictions(task, 0, tree, [], {}, {}, empty_prediction_ledger(), options, mixed)
        self.assertEqual(len(ledger['predictions']), 1)
        self.assertEqual(ledger['predictions'][0]['observable_signals'], ['DIALECT_BOUNDARY_SIGNAL'])
        later = {'id': 'task-1', 'repo': 'pkg', 'prompt': 'from pkg.core import Linter\n'}
        judged = judge_predictions(later, 1, [], ledger)
        self.assertEqual(judged['predictions'][0]['status'], 'sealed')
        self.assertNotIn('hit_task_id', judged['predictions'][0])

        def only_import(system, user):
            return json.dumps({'abstain': False, 'predictions': [
                {'contract_id': 'l0-root', 'target_leaf_id': None,
                 'condition_change': 'A later milestone imports the package root.',
                 'rationale': 'That statement is true in every module.',
                 'observable_signals': ['from pkg.core import Linter', 'import pkg']},
            ]})

        quiet = seal_predictions(task, 0, tree, [], {}, {}, empty_prediction_ledger(), options, only_import)
        self.assertEqual(quiet['predictions'], [])
        self.assertEqual(quiet['abstain_count'], 1)
        self.assertEqual(quiet['abstentions'][0]['reason'], 'signals_not_discriminative')

    def test_plain_sentence_keeps_whole_words_and_closed_quotes(self):
        title = ('Confirm the parser handles comments before testing the next clause '
                 'and the extra words continue past one hundred characters easily')
        limit = title.index('testing') + 4
        shortened = _plain_sentence(title, limit)
        self.assertLessEqual(len(shortened), limit)
        self.assertTrue(shortened.endswith('before'))
        self.assertNotIn('testin', shortened)
        self.assertNotRegex(shortened, r'\btesti')

        prefix = 'Apply the recorded repair before the command '
        fragment = '(`python -c "import sqlfluff'
        body = _plain_sentence(prefix + fragment + ' leftover', len(prefix) + len(fragment) - 4)
        self.assertEqual(body.count('`') % 2, 0)
        self.assertNotIn('sqlfluff', body)
        self.assertNotIn('import sql', body)
        self.assertTrue(body.endswith('command'))
        self.assertEqual(_plain_sentence('File priority lesson', 100), 'File priority lesson')
        kept = 'run `apply-file-priority` now'
        self.assertEqual(_plain_sentence(kept, 80), kept)

        long_title = 'Parser boundary ' * 8
        long_body = 'Apply the recorded file priority before the environment override. ' * 12
        mechanism = _mechanism_from_lesson(
            {'id': 'task-0', 'repo': 'pkg'},
            {'title': long_title, 'content': long_body, 'description': long_body, 'type': 'failure_memory'},
        )
        self.assertIsNotNone(mechanism)
        self.assertLessEqual(len(mechanism.candidate_skill_bullet), 700)
        self.assertLessEqual(len(mechanism.invariant_behavior), 520)
        self.assertEqual(mechanism.candidate_skill_bullet.count('`') % 2, 0)
        self.assertTrue(mechanism.candidate_skill_bullet.startswith('- '))

    def test_open_root_setting_defaults_off_and_the_guide_hides_leaf_text(self):
        block = {'enabled': True, 'tree': str(self.seed)}
        self.assertIs(settings({'progressive_tree': block})['open_root_expansion'], False)
        enabled = settings({'progressive_tree': {**block, 'open_root_expansion': True}})
        self.assertIs(enabled['open_root_expansion'], True)
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {**block, 'open_root_expansion': 1}})
        with self.assertRaises(ValueError):
            settings({'progressive_tree': {'enabled': False, 'open_root_expansion': True}})
        tree = load_tree(self.seed)
        guide, _allocation, role = rollout_guide(tree, 0, {'progressive_tree': {'enabled': True, 'allocation': 'shared'}})
        self.assertIsNone(role)
        self.assertIn(initial_context(tree), guide)
        self.assertIn('先查看上方 L0 目录，无需重复执行 rsi-tree show', guide)
        self.assertIn('L0 directory', guide)
        self.assertNotIn('NODE_BODY', guide)
        self.assertNotIn('apply-file-priority', guide)
        general = (ROOT / 'configs/agent/progressive-g4-general-fallback-b.yaml').read_text(encoding='utf-8')
        self.assertIn('open_root_expansion: true', general)
        g4 = (ROOT / 'configs/agent/progressive-g4-predictive.yaml').read_text(encoding='utf-8')
        self.assertNotIn('open_root_expansion', g4)

    def test_open_root_mirrored_variant_uses_orphan_backend_and_synth_grader(self):
        from rsi.expansion import pipeline as exp_pipeline
        mechanism = Mechanism(
            mechanism_id='mech-mirrored01', source_task_id='task-0', repo='sqlfluff/sqlfluff',
            category='configuration',
            trigger_conditions=MECHANISM['trigger_conditions'],
            anti_pattern=MECHANISM['anti_pattern'],
            invariant_behavior=MECHANISM['invariant_behavior'],
            check=MECHANISM['check'],
            applicability_boundary=MECHANISM['applicability_boundary'],
            candidate_skill_bullet=BULLET,
        )
        variant = {
            'id': 'synth-mirrored-1',
            'benchmark': 'synth-debug',
            'prompt': 'Fix the priority.',
            'instance': {
                'instance_id': 'synth-mirrored-1',
                'repo': 'sqlfluff/sqlfluff',
                'image': 'rsi-evo/fake:deadbeef',
                'base_commit': 'a' * 40,
            },
            'bug_patch': '--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n',
            'target_tests': ['test/x.py::test_a'],
        }
        skill_dir = Path(self.tmp.name) / 'mirrored-skill'
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / 'SKILL.md').write_text('# Skill\n', encoding='utf-8')
        seen = {}

        class DummyBackend:
            closed = False

            def close(self):
                self.closed = True

        backend = DummyBackend()

        def fake_execute(task, rollout, folder, skill, config, *, backend_factory=None, model_factory=None):
            seen['backend_factory'] = backend_factory
            seen['tree'] = config['progressive_tree']['tree']
            return {'rollout': rollout, 'status': 'Submitted', 'artifact': 'diff', 'tree_navigation': [], 'usage': {}}, backend

        def fake_grade(v, patch, grade_dir):
            seen['grade_args'] = (v['id'], patch, Path(grade_dir).name)
            return {'resolved': True, 'checked_behavior': True, 'test_output': '1 passed'}

        cfg = {**self.config, 'progressive_tree': {**self.config['progressive_tree'], 'open_root_expansion': True}}
        with patch('rsi.agent.execution.execute_one', side_effect=fake_execute), \
             patch.object(exp_pipeline, '_grade_synth_variant', side_effect=fake_grade):
            result = _solve_open_root(
                cfg, skill_dir, mechanism, variant, Path(self.tmp.name) / 'mirrored-solve',
                model_factory=None, backend_factory=None, tree_path=self.seed,
            )
        self.assertIs(seen['backend_factory'], exp_pipeline._orphan_synth_backend)
        self.assertEqual(seen['grade_args'], ('synth-mirrored-1', 'diff', 'grade'))
        self.assertTrue(backend.closed)
        self.assertTrue(result['resolved'])

    def test_open_leaf_reread_keeps_second_disclosure_legitimate(self):
        mechanism = Mechanism(
            mechanism_id='mech-reread01', source_task_id='task-0', repo='acme',
            category='configuration',
            trigger_conditions=MECHANISM['trigger_conditions'],
            anti_pattern=MECHANISM['anti_pattern'],
            invariant_behavior=MECHANISM['invariant_behavior'],
            check=MECHANISM['check'],
            applicability_boundary=MECHANISM['applicability_boundary'],
            candidate_skill_bullet=BULLET,
        )
        staged = stage_open_leaf_tree(load_tree(self.seed), mechanism, Path(self.tmp.name) / 'reread-tree.yaml')
        tree = load_tree(staged['path'])
        leaf_id, version = staged['leaf_id'], staged['version']
        body = f"node: {leaf_id}\n{MECHANISM['invariant_behavior']}\n{BULLET}\n"
        events = [
            {'sequence': 1, 'kind': 'show', 'returncode': 0, 'node_before': tree.root, 'node_after': tree.root,
             'output': f'node: {tree.root}\nchild: {leaf_id} | Cross path candidate\n'},
            {'sequence': 2, 'kind': 'expand', 'returncode': 0, 'node_before': tree.root, 'node_after': leaf_id,
             'content_version': version, 'output': body},
            {'sequence': 3, 'kind': 'back', 'returncode': 0, 'node_before': leaf_id, 'node_after': tree.root,
             'output': 'moved: yes\n'},
            {'sequence': 4, 'kind': 'expand', 'returncode': 0, 'node_before': tree.root, 'node_after': leaf_id,
             'content_version': version, 'output': body},
        ]
        record = verification_from_open_leaf(
            events, tree, target_leaf_id=leaf_id, target_version=version,
            secret_text=MECHANISM['invariant_behavior'], operation_entry=BULLET,
        )
        self.assertTrue(record['opened_naturally'])
        self.assertEqual(len(record['disclosures']), 2)
        self.assertEqual([item['status'] for item in record['disclosures']], ['supported', 'supported'])
        self.assertEqual([item['reason'] for item in record['disclosures']],
                         ['open_root_expanded', 'open_root_expanded'])

    def test_chained_rsi_tree_command_is_intercepted_without_reaching_container(self):
        tree = load_tree(self.seed)
        session = ProgressiveTreeSession(tree, Path(self.tmp.name) / 'chained-nav')
        forwarded = []

        class RecordingEnv:
            def get_template_vars(self):
                return {}

            def execute(self, command, cwd=''):
                forwarded.append(command)
                return {'returncode': 0, 'output': 'ok\n'}

        env = TreeEnvironment(RecordingEnv(), session)
        # Harmless cd prefix before rsi-tree is tolerated without reaching the container.
        cd_ok = env.execute('cd /testbed && rsi-tree show')
        self.assertEqual(cd_ok['returncode'], 0)
        self.assertIn('node: l0-root', cd_ok['output'])
        self.assertEqual(forwarded, [])

        chained = (
            'ls && git log --oneline -3 && rsi-tree show 2>/dev/null || echo "no rsi-tree"',
            'cd /testbed && rsi-tree show; ls src/',
            'cd /testbed && ls && rsi-tree show 2>/dev/null | head -50',
            'rsi-tree show\n</parameter>',
        )
        for command in chained:
            res = env.execute(command)
            self.assertEqual(res['returncode'], 2, command)
            self.assertIn('rsi-tree must be the whole command', res['output'])
            self.assertIn('standalone', res['output'])
        self.assertEqual(forwarded, [])

        # Standalone rsi-tree show succeeds immediately after the rejection hint.
        ok = env.execute('rsi-tree show')
        self.assertEqual(ok['returncode'], 0)
        self.assertIn('node: l0-root', ok['output'])
        self.assertEqual(forwarded, [])

        # Quoted or argument-position mentions of rsi-tree stay forwarded to the container.
        safe_env_cmds = (
            'echo "rsi-tree show"',
            'git grep rsi-tree',
            "python -c 'print(\"a\\nrsi-tree show\")'",
        )
        for command in safe_env_cmds:
            res = env.execute(command)
            self.assertEqual(res['returncode'], 0)
        self.assertEqual(forwarded, list(safe_env_cmds))

    def test_runtime_exception_variant_establishes_basis_and_grades_cleanly(self):
        target = 'test/dialects/dialects_test.py::test__dialect__base_file_parse[snowflake-copy.sql]'
        bug_output = (
            '_______ test__dialect__base_file_parse[snowflake-copy.sql] _______\n'
            'src/sqlfluff/core/dialects/base.py:320: in ref\n'
            '    raise RuntimeError(\n'
            "E   RuntimeError: Grammar refers to the 'LATERAL' keyword which was not found.\n"
            '=========================== short test summary info ============================\n'
            f'FAILED {target}\n'
        )
        variant = {
            'id': 'synth-runtime-exc',
            'benchmark': 'synth-debug',
            'bug_patch': 'diff --git a/src/k.py b/src/k.py\n',
            'target_tests': [target],
            'nearby_tests': [],
            'instance': {'image': 'img:1', 'base_commit': 'a' * 40},
        }
        basis = verification_basis(variant, {'clean_rc': 0, 'bug_rc': 1, 'revert_rc': 0, 'bug_output': bug_output})
        self.assertTrue(basis['bug_assertion_failed'])
        self.assertEqual(len(basis['failed_assertions']), 1)
        self.assertEqual(basis['failed_assertions'][0]['location'], 'src/sqlfluff/core/dialects/base.py:320')
        self.assertIn('RuntimeError:', basis['failed_assertions'][0]['message'])
        variant['verification'] = basis

        passed_log = (
            f'RESET_RC=0\nBUG_APPLY_RC=0\nPATCH_APPLY_RC=0\n===TARGETS===\n'
            f'PASSED {target}\nTARGET_RC=0\nTARGET_COMPLETE=1\n'
        )
        passed = interpret_synth_grade(variant, 'diff --git a/src/k.py b/src/k.py\n', passed_log, container_rc=0)
        self.assertTrue(passed['success'])
        self.assertTrue(passed['checked_behavior'])
        self.assertEqual(passed['reason'], 'distinguishing_tests_passed')

        # Same RuntimeError persists -> target_assertion_persists; different ValueError -> unexpected_assertion_failed.
        same_log = (
            f'RESET_RC=0\nBUG_APPLY_RC=0\nPATCH_APPLY_RC=0\n===TARGETS===\n'
            f'{bug_output}TARGET_RC=1\nTARGET_COMPLETE=1\n'
        )
        same = interpret_synth_grade(variant, 'diff --git a/src/k.py b/src/k.py\n', same_log, container_rc=0)
        self.assertEqual(same['reason'], 'target_assertion_persists')

        other_log = same_log.replace('RuntimeError:', 'ValueError:').replace('raise RuntimeError(', 'raise ValueError(')
        other = interpret_synth_grade(variant, 'diff --git a/src/k.py b/src/k.py\n', other_log, container_rc=0)
        self.assertEqual(other['reason'], 'unexpected_assertion_failed')

        # SyntaxError / ImportError stay rejected as harness errors (not runtime behavior).
        syntax_out = bug_output.replace('RuntimeError:', 'SyntaxError:')
        syntax_basis = verification_basis(variant, {'clean_rc': 0, 'bug_rc': 1, 'revert_rc': 0, 'bug_output': syntax_out})
        self.assertFalse(syntax_basis['bug_assertion_failed'])

    def test_prose_rule_accepts_post_disclosure_production_edit_and_blocks_cheats(self):
        prose_op = (
            'NODE_BODY l2-mech-kw\n'
            'Register all referenced keywords in dialect keyword sets.\n'
            '- **Dialect Keyword Registration:** when adding grammar rules, register every keyword.'
        )
        prod_diff = (
            'diff --git a/src/sqlfluff/dialects/dialect_snowflake_keywords.py '
            'b/src/sqlfluff/dialects/dialect_snowflake_keywords.py\n'
            '--- a/src/sqlfluff/dialects/dialect_snowflake_keywords.py\n'
            '+++ b/src/sqlfluff/dialects/dialect_snowflake_keywords.py\n'
            '@@ -427,3 +427,4 @@ LAST_TRANSACTION\n'
            ' LAST_TRANSACTION\n'
            '+LATERAL\n'
            ' LET\n'
        )
        comment_diff = prod_diff.replace('+LATERAL\n', '+# LATERAL\n')
        trailing_diff = (
            'diff --git a/src/a.py b/src/a.py\n'
            '--- a/src/a.py\n+++ b/src/a.py\n'
            '@@ -1,1 +1,1 @@\n-x = 1\n+x = 1  # comment\n'
        )
        test_only_diff = prod_diff.replace(
            'src/sqlfluff/dialects/dialect_snowflake_keywords.py', 'tests/test_keywords.py')
        base = dict(leaf_id='l2-mech-kw', leaf_version='v1', opened_naturally=True, opened_version='v1',
                    workspace_baseline='', workspace_baseline_status='captured')

        ok = action_evidence([], prose_op, prod_diff, expand_sequence=4, **base)
        self.assertEqual(ok['status'], 'supported')
        self.assertEqual(ok['reason'], 'prose_code_change_applied')
        self.assertEqual(ok['path'], 'src/sqlfluff/dialects/dialect_snowflake_keywords.py')
        self.assertEqual(ok['added'], 'LATERAL')

        preexisting = action_evidence([], prose_op, prod_diff, expand_sequence=4,
                                      **{**base, 'workspace_baseline': prod_diff})
        self.assertEqual(preexisting['status'], 'unknown')
        self.assertEqual(preexisting['reason'], 'preexisting_change')

        unavailable = action_evidence([], prose_op, prod_diff, expand_sequence=4,
                                      **{**base, 'workspace_baseline_status': 'unavailable'})
        self.assertEqual(unavailable['status'], 'unknown')
        self.assertEqual(unavailable['reason'], 'workspace_baseline_unavailable')

        for bad_diff in (comment_diff, trailing_diff, test_only_diff, ''):
            res = action_evidence([], prose_op, bad_diff, expand_sequence=4, **base)
            self.assertEqual(res['status'], 'unknown')
            self.assertEqual(res['reason'], 'no_key_action')

    def test_occupied_l1_slot_routes_directly_to_open_root_without_double_solve(self):
        tree = load_tree(self.seed)
        existing_id = 'l2-file-slot'
        accepted = {existing_id: 'verified-version-0'}
        from rsi.expansion.tree_learning import learn_failure_on_tree
        cfg = {**self.config, 'progressive_tree': {**self.config['progressive_tree'], 'open_root_expansion': True}}
        task = {'id': 'task-1', 'benchmark': 'swe', 'repo': 'acme', 'prompt': 'Fix the priority'}
        results = [{
            'rollout': 0, 'artifact': 'diff --git a/src/a.py b/src/a.py\n', 'status': 'Submitted',
            'tree_navigation': [
                {'sequence': 1, 'kind': 'show', 'returncode': 0, 'node_before': 'l0-root', 'node_after': 'l0-root', 'output': ''},
                {'sequence': 2, 'kind': 'expand', 'returncode': 0, 'node_before': 'l0-root', 'node_after': 'l1-config-priority', 'output': ''},
                {'sequence': 3, 'kind': 'environment', 'returncode': 0, 'command': 'check-config-priority',
                 'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
                 'output': 'config_priority=file\n'},
            ],
        }]
        scores = {0: {'success': False, 'graded': True}}
        skill_dir = Path(self.tmp.name) / 'occupied-skill'
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / 'SKILL.md').write_text('# Skill\n', encoding='utf-8')
        out_dir = Path(self.tmp.name) / 'occupied-out'
        folder = out_dir / 'task-1'
        called = {'solve': 0, 'open_root': 0}

        def fail_if_l1_solve(*args, **kwargs):
            called['solve'] += 1
            raise AssertionError('should not run solve-m0 when L1 slot is already occupied')

        def fake_open_root(*args, **kwargs):
            called['open_root'] += 1
            return {'accepted': True, 'decision': 'open_leaf_accepted', 'accepted_leaves': accepted, 'version': 'v2'}

        with patch('rsi.expansion.tree_learning._solve', side_effect=fail_if_l1_solve), \
             patch('rsi.expansion.tree_learning._finish_open_root', side_effect=fake_open_root):
            res = learn_failure_on_tree(
                task, results, scores, skill_dir, cfg, folder, out_dir,
                model_factory=SmokeModels(), backend_factory=SmokeBackend,
                tree_path=self.seed, accepted_leaves=accepted,
            )
        self.assertEqual(called, {'solve': 0, 'open_root': 1})
        self.assertEqual(res['decision'], 'open_leaf_accepted')

    def test_adopted_l1_leaf_and_staged_open_leaf_use_readable_titles(self):
        from rsi.skills.progressive_tree import adopt_verified_leaf, grounded_mount
        mechanism = Mechanism(
            mechanism_id='mech-titlecheck', source_task_id='task-0', repo='sqlfluff/sqlfluff',
            category='Grammar Constraint',
            trigger_conditions=MECHANISM['trigger_conditions'],
            anti_pattern=MECHANISM['anti_pattern'],
            invariant_behavior=MECHANISM['invariant_behavior'],
            check=MECHANISM['check'],
            applicability_boundary=MECHANISM['applicability_boundary'],
            candidate_skill_bullet=BULLET,
        )
        tree = load_tree(self.seed)
        staged = stage_open_leaf_tree(tree, mechanism, Path(self.tmp.name) / 'staged-topic.yaml')
        loaded_staged = load_tree(staged['path'])
        self.assertEqual(loaded_staged.nodes[staged['leaf_id']].title, 'Grammar Constraint')
        self.assertNotIn(MECHANISM['invariant_behavior'], loaded_staged.nodes[staged['leaf_id']].title)

        grounded = grounded_mount(tree, [{
            'rollout': 0,
            'tree_navigation': [{
                'sequence': 1, 'kind': 'environment', 'returncode': 0,
                'command': 'check-config-priority',
                'node_before': 'l1-config-priority', 'node_after': 'l1-config-priority',
                'output': 'config_priority=file\n',
            }],
        }], 0)
        adopted = adopt_verified_leaf(tree, grounded, mechanism, {})
        leaf_doc = adopted['document']['nodes'][adopted['leaf_id']]
        self.assertEqual(leaf_doc['title'], 'File priority')
        self.assertNotEqual(leaf_doc['title'], '文件槽')
        self.assertIn('priority value', leaf_doc['summary'])

    def test_seed_trees_and_click_configs_are_unchanged(self):
        for relative, digest in SEED_HASHES.items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)
        completed = subprocess.run(
            ['git', 'diff', '--exit-code', '--', *PROTECTED],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == '__main__':
    unittest.main()
