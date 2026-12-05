"""Explicit diagnosis, route repair, and the pending-verification pool."""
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
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.experiment import checkpoints
from rsi.skills.progressive_tree import initial_context, load_tree
from test_core_baseline import test_config


OFFICIAL = ROOT / 'skills/progressive/parameter-defaults.yaml'
POINTER = ROOT / 'skills/progressive/current.json'
CLICK = ROOT / 'skills/progressive/click-parameter-defaults.yaml'
PROTECTED = {
    OFFICIAL: '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    POINTER: 'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    CLICK: 'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
}
INVARIANT = 'VERSION_CONFIG_FILE_WINS_OVER_ENV'
BULLET = ('- **File priority:** when a repository config sets priority to file, '
          'run `apply-file-priority` before an environment override.')
CODE_BULLET = ('- **File priority:** when a repository config sets priority to file, '
               'keep the assignment `priority = read_file_priority()`.')
CODE_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1,2 +1,2 @@
-priority = os.environ.get("PRIORITY")
+priority = read_file_priority()
"""
COMMENT_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +1,2 @@
 priority = os.environ.get("PRIORITY")
+# priority = read_file_priority()
"""
STRING_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +1,2 @@
 priority = os.environ.get("PRIORITY")
+help_text = "priority = read_file_priority()"
"""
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


def _bash(command):
    return f'```bash\n{command}\n```'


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
                'body': 'NODE_BODY l1-config-priority\nconfig_priority=file -> priority_file\n'
                        'config_priority=env -> priority_env',
                'check_command': 'check-config-priority',
                'outcomes': [
                    {'observation': 'priority_file', 'child': 'l2-file-slot',
                     'match': r'(?m)^config_priority=file\s*$'},
                    {'observation': 'priority_env', 'child': 'l2-env-slot',
                     'match': r'(?m)^config_priority=env\s*$'},
                ],
                'children': ['l2-file-slot', 'l2-env-slot'],
            },
            'l2-file-slot': leaf('l2-file-slot', '文件槽', 'NODE_BODY l2-file-slot\n槽位还没有验收过的动作。'),
            'l2-env-slot': leaf('l2-env-slot', '环境槽', 'NODE_BODY l2-env-slot\n沿用环境给出的优先级。'),
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


def decide(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    commands = re.findall(r'```bash\n(.*?)\n```', blob, re.S)
    if 'EXPLICIT_DIAGNOSIS' in blob:
        if 'CODE_CANDIDATE' in blob:
            if 'apply-code-change' not in commands:
                return _bash('apply-code-change')
            return _bash(SUBMIT)
        if 'COMMENT_CANDIDATE' in blob:
            if 'record-comment' not in commands:
                return _bash('record-comment')
            return _bash(SUBMIT)
        if 'STRING_CANDIDATE' in blob:
            if 'record-string-mention' not in commands:
                return _bash('record-string-mention')
            return _bash(SUBMIT)
        if 'apply-file-priority' not in commands:
            return _bash('apply-file-priority')
        return _bash(SUBMIT)
    if 'SOLVED_WITHOUT_LEAF' in blob:
        if 'apply-file-priority' not in commands:
            return _bash('apply-file-priority')
        return _bash(SUBMIT)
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
            if text not in commands:
                return _bash(text)
        return _bash(SUBMIT)
    if re.search(r'^kind: check\s*$', render, re.M):
        if 'MISS_LEAF' in blob and 'ROUTE_HINT_OPEN' not in render:
            return _bash(SUBMIT)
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
        return _bash(SUBMIT)
    return _bash('rsi-tree show')


class FallbackEnvironment:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        self.owner.commands.append(command)
        prompt = self.owner.task.get('prompt') or ''
        if command == 'check-config-priority':
            if 'DEFER_MOUNT' in prompt:
                return {'returncode': 0, 'output': 'config_priority=unknown\n'}
            if 'MIDDLE_ONLY' in prompt and self.owner.folder.name != 'rollout-1':
                return {'returncode': 0, 'output': 'config_priority=unknown\n'}
            return {'returncode': 0, 'output': 'config_priority=file\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class FallbackBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task, self.folder = task, Path(folder)
        self.commands = []
        self.env = FallbackEnvironment(self)
        if self.barrier is not None and task.get('id') in ('task-0', 'task-1', 'task-2'):
            self.barrier.wait(timeout=30)

    def artifact(self):
        prompt = self.task.get('prompt') or ''
        if str(self.task.get('id', '')).startswith('synth-'):
            if 'EXPLICIT_DIAGNOSIS' in prompt and 'CODE_CANDIDATE' in prompt:
                return CODE_DIFF
            if 'EXPLICIT_DIAGNOSIS' in prompt and 'COMMENT_CANDIDATE' in prompt:
                return COMMENT_DIFF
            if 'EXPLICIT_DIAGNOSIS' in prompt and 'STRING_CANDIDATE' in prompt:
                return STRING_DIFF
            applies = [command for command in self.commands if command.startswith('apply-')]
            return applies[-1] if applies else ''
        return 'patch-' + self.folder.name

    def score(self, artifact):
        prompt = self.task.get('prompt') or ''
        if str(self.task.get('id', '')).startswith('synth-'):
            if 'GRADE_TIMEOUT' in prompt:
                return {'success': False, 'reason': 'grade_timeout', 'checked_behavior': False}
            if 'CODE_CANDIDATE' in prompt or 'COMMENT_CANDIDATE' in prompt or 'STRING_CANDIDATE' in prompt:
                if 'EXPLICIT_DIAGNOSIS' not in prompt:
                    return {'success': False, 'checked_behavior': True}
                if 'CODE_CANDIDATE' in prompt:
                    return {'success': '+priority = read_file_priority()' in (artifact or ''),
                            'checked_behavior': True}
                return {'success': True, 'checked_behavior': True}
            return {'success': 'apply-file-priority' in (artifact or ''), 'checked_behavior': True}
        if 'MIDDLE_ONLY' in prompt and self.folder.name in ('rollout-0', 'rollout-1', 'rollout-2'):
            return {'success': False, 'checked_behavior': True}
        if 'ALL_PASS' in prompt:
            return {'success': True, 'checked_behavior': True}
        if self.folder.name == 'rollout-4':
            return {'success': False, 'checked_behavior': True}
        return {'success': True, 'checked_behavior': True}

    def close(self):
        return None


class FallbackModels:
    def __init__(self, policy):
        self.policy = policy

    def __call__(self, config):
        owner = self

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
                system = messages[0].get('content', '') if messages else ''
                user = messages[1].get('content', '') if len(messages) > 1 else ''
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
                if system.startswith('PROGRESSIVE_ROUTE_REPAIR'):
                    payload = json.loads(user)
                    body = payload['check_body']
                    if owner.policy == 'leak':
                        body += '\n' + INVARIANT
                    elif owner.policy == 'miss':
                        body += '\nROUTE_HINT_IGNORE'
                    else:
                        body += '\nROUTE_HINT_OPEN'
                    return {'content': json.dumps({
                        'node_id': payload['check_id'], 'summary': payload['check_summary'], 'body': body,
                    }, ensure_ascii=False)}
                if system.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                    if owner.policy == 'bypass':
                        prompt = 'SOLVED_WITHOUT_LEAF Fix the priority.'
                    elif owner.policy == 'code-explicit':
                        prompt = 'MISS_LEAF CODE_CANDIDATE Fix the priority without guessing a leaf.'
                    elif owner.policy == 'comment-explicit':
                        prompt = 'MISS_LEAF COMMENT_CANDIDATE Fix the priority without guessing a leaf.'
                    elif owner.policy == 'string-explicit':
                        prompt = 'MISS_LEAF STRING_CANDIDATE Fix the priority without guessing a leaf.'
                    elif owner.policy == 'regrade':
                        prompt = 'GRADE_TIMEOUT Read the config priority check, then follow the opened leaf.'
                    elif owner.policy in ('defer', 'middle'):
                        prompt = 'Read the config priority check, then follow the opened leaf.'
                    else:
                        prompt = 'MISS_LEAF Fix the priority without guessing a leaf.'
                    return {'content': json.dumps({
                        'action': 'apply-file-priority', 'prompt': prompt,
                        'issue_description': 'File priority was ignored.',
                    })}
                if system.startswith('You are a senior software-engineering Skill Optimizer'):
                    if '"task_id": "task-1"' in user or '"task_id": "task-2"' in user:
                        return {'content': 'not-json'}
                    mechanism = dict(MECHANISM)
                    if owner.policy in ('code-explicit', 'comment-explicit', 'string-explicit'):
                        mechanism['candidate_skill_bullet'] = CODE_BULLET
                    return {'content': json.dumps(mechanism)}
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


def _system(trajectory):
    return next(message['content'] for message in trajectory['messages'] if message['role'] == 'system')


def _node_text(tree):
    chunks = []
    for node in tree.nodes.values():
        chunks.extend([node.title, node.summary, node.body, node.premise, node.operation, node.verification])
    return '\n'.join(chunks)


class ProgressiveFallbackTests(unittest.TestCase):
    def setUp(self):
        self._protected = {path: path.read_bytes() for path in PROTECTED}
        for path, digest in PROTECTED.items():
            self.assertEqual(hashlib.sha256(self._protected[path]).hexdigest(), digest)
        self.addCleanup(self._files_unchanged)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)
        self.config = test_config()
        self.config['progressive_tree'] = {'enabled': True, 'tree': str(self.seed)}
        self.config['expansion'] = {'mode': 'off', 'asymmetric': 'A'}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'), ('skill_editor_model', 'editor'),
                           ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst')):
            self.config[role]['name'] = name
        FallbackBackend.barrier = threading.Barrier(5)
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        gate.start()
        self.addCleanup(gate.stop)

    def _files_unchanged(self):
        for path, raw in self._protected.items():
            self.assertEqual(path.read_bytes(), raw)

    def run_tasks(self, tasks, policy, output=None, resume=False):
        output = Path(output or (Path(self.tmp.name) / policy))
        return run_experiment(tasks, self.config, output, resume=resume,
                              backend_factory=FallbackBackend, model_factory=FallbackModels(policy))

    def test_explicit_repair_then_natural_retest_writes_the_leaf(self):
        output = Path(self.tmp.name) / 'repair'
        tasks = [{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'},
                 {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nALL_PASS'}]
        self.run_tasks(tasks, 'repair', output=output)
        first = read_json(output / 'task-0/update.json')
        second = read_json(output / 'task-1/update.json')
        self.assertEqual(first['tree_decision'], 'route_repaired_leaf_accepted')
        self.assertTrue(first['tree_accepted'])
        self.assertNotEqual(first['after_tree_version'], first['before_tree_version'])
        self.assertEqual(second['before_tree_version'], first['after_tree_version'])
        diagnosis = read_json(output / 'task-0/expansion/explicit-diag/explicit-diagnosis.json')
        self.assertTrue(diagnosis['explicit_disclosure'])
        self.assertFalse(diagnosis['opened_naturally'])
        self.assertTrue(diagnosis['behavior_verified'])
        self.assertEqual(diagnosis['action']['status'], 'supported')
        self.assertFalse(diagnosis['action']['opened_naturally'])
        explicit = read_json(output / 'task-0/expansion/explicit-diag/progressive-verification.json')
        self.assertFalse(explicit['opened_naturally'])
        self.assertTrue(explicit['explicit_disclosure'])
        retest = read_json(output / 'task-0/expansion/retest-route/evidence-navigation.json')
        self.assertEqual(retest['status'], 'supported')
        self.assertTrue(retest['opened_naturally'])
        for name in ('evidence-action.json', 'evidence-tests.json'):
            self.assertEqual(read_json(output / 'task-0/expansion/retest-route' / name)['status'], 'supported')
        self.assertNotIn(INVARIANT, _system(read_json(output / 'task-0/expansion/retest-route/rollout-0/trajectory.json')))
        self.assertNotIn('EXPLICIT_DIAGNOSIS', _system(
            read_json(output / 'task-0/expansion/retest-route/rollout-0/trajectory.json')))
        leaf = first['tree_leaf']
        tree = load_tree(output / 'trees/versions' / f"{first['after_tree_version']}.yaml")
        self.assertIn('ROUTE_HINT_OPEN', tree.nodes['l1-config-priority'].body)
        self.assertNotIn(INVARIANT, tree.nodes['l0-root'].body)
        self.assertNotIn(INVARIANT, tree.nodes['l1-config-priority'].body)
        opened = False
        for rollout in range(5):
            events = read_json(output / f'task-1/rollout-{rollout}/trajectory.json')['tree_navigation']
            self.assertTrue(any(event.get('node_after') == leaf['leaf_id']
                                and event.get('content_version') == leaf['version'] for event in events))
            self.assertNotIn('EXPLICIT_DIAGNOSIS', _system(
                read_json(output / f'task-1/rollout-{rollout}/trajectory.json')))
            opened = True
        self.assertTrue(opened)
        self.assertGreater(read_json(output / 'task-0/expansion/expansion.json')['usage']['calls'], 0)

    def test_retest_miss_keeps_the_leaf_out_and_records_pending(self):
        output = Path(self.tmp.name) / 'miss'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       'miss', output=output)
        update = read_json(output / 'task-0/update.json')
        self.assertTrue(update['accepted'])
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'behavior_verified_routing_unrepaired')
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])
        diagnosis = read_json(output / 'task-0/expansion/explicit-diag/explicit-diagnosis.json')
        self.assertTrue(diagnosis['behavior_verified'])
        self.assertFalse(diagnosis['opened_naturally'])
        self.assertTrue(diagnosis['explicit_disclosure'])
        explicit = read_json(output / 'task-0/expansion/explicit-diag/progressive-verification.json')
        self.assertFalse(explicit['opened_naturally'])
        retest = read_json(output / 'task-0/expansion/retest-route/evidence-navigation.json')
        self.assertNotEqual(retest['status'], 'supported')
        self.assertFalse(retest['opened_naturally'])
        pool = read_json(output / 'trees/pending.json')
        self.assertEqual(len(pool['entries']), 1)
        self.assertEqual(pool['entries'][0]['status'], 'pending_routing')
        self.assertEqual(pool['entries'][0]['attempts'], 0)
        self.assertNotIn(update['tree_leaf']['leaf_id'],
                         load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml").nodes)
        guide = initial_context(load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml"))
        self.assertNotIn(INVARIANT, guide)
        self.assertNotIn(BULLET, guide)

    def test_variant_solved_without_the_leaf_skips_explicit_diagnosis(self):
        output = Path(self.tmp.name) / 'bypass'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       'bypass', output=output)
        update = read_json(output / 'task-0/update.json')
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'verification_rejected')
        self.assertEqual(update['tree_reason'], 'variant_solved_without_leaf')
        self.assertEqual(update['tree_evidences']['tests']['status'], 'supported')
        self.assertFalse(update['tree_evidences']['navigation']['leaf_read'])
        self.assertFalse((output / 'task-0/expansion/explicit-diag').exists())
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])

    def test_leaking_route_revision_is_rejected(self):
        output = Path(self.tmp.name) / 'leak'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       'leak', output=output)
        update = read_json(output / 'task-0/update.json')
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'behavior_verified_routing_unrepaired')
        self.assertEqual(update['tree_reason'], 'route_revision_rejected')
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertTrue((output / 'task-0/expansion/explicit-diag/explicit-diagnosis.json').is_file())
        self.assertFalse((output / 'task-0/expansion/retest-route').exists())
        current = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        self.assertNotIn(INVARIANT, _node_text(current))
        self.assertNotIn(update['tree_leaf']['leaf_id'], current.nodes)

    def test_pending_pool_promotes_on_a_later_task_and_survives_a_commit_interrupt(self):
        output = Path(self.tmp.name) / 'pending'
        tasks = [
            {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nDEFER_MOUNT'},
            {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nMOUNT_READY'},
            {'id': 'task-2', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nALL_PASS'},
        ]
        real_write = checkpoints.write_json

        def fail_commit(path, value):
            if Path(path).name == 'checkpoint.json' and value.get('completed'):
                raise KeyboardInterrupt('before commit')
            return real_write(path, value)

        with patch('rsi.experiment.checkpoints.write_json', side_effect=fail_commit), self.assertRaises(KeyboardInterrupt):
            self.run_tasks(tasks, 'defer', output=output)
        state, _saved, _groups = checkpoints.resume_request(output)
        self.assertEqual(state['completed'], [])
        self.assertEqual(state['pending_pool']['entries'], [])
        self.assertEqual(read_json(output / 'trees/pending.json')['entries'], [])
        self.assertEqual(state['current_tree_version'], state['initial_tree_version'])
        self.run_tasks(tasks, 'defer', output=output, resume=True)
        state, _saved, _groups = checkpoints.resume_request(output)
        self.assertEqual(len(state['completed']), 3)
        first, second, third = (entry['update'] for entry in state['completed'])
        self.assertEqual(first['tree_decision'], 'mount_deferred')
        self.assertFalse(first['tree_accepted'])
        self.assertEqual(len(first['pending_pool']['entries']), 1)
        self.assertEqual(first['pending_pool']['entries'][0]['status'], 'pending_mount')
        self.assertEqual(first['pending_pool']['entries'][0]['attempts'], 0)
        started = load_tree(output / 'trees/versions' / f"{second['before_tree_version']}.yaml")
        self.assertNotIn(INVARIANT, _node_text(started))
        for rollout in range(5):
            trajectory = read_json(output / f'task-1/rollout-{rollout}/trajectory.json')
            self.assertNotIn(INVARIANT, _system(trajectory))
            self.assertNotIn(BULLET, _system(trajectory))
        self.assertEqual(second['tree_decision'], 'pending_promoted')
        self.assertTrue(second['tree_accepted'])
        self.assertEqual(second['pending_pool']['entries'][0]['status'], 'promoted')
        self.assertEqual(second['pending_pool']['entries'][0]['promoted_in_task'], 'task-1')
        self.assertEqual(second['pending_pool']['entries'][0]['attempts'], 1)
        self.assertEqual([second['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertTrue((output / 'task-1/expansion/pending-retry').is_dir())
        self.assertFalse((output / 'task-2/expansion/pending-retry').exists())
        leaf = second['tree_leaf']
        self.assertEqual(third['before_tree_version'], second['after_tree_version'])
        self.assertEqual(third['pending_pool']['entries'][0]['status'], 'promoted')
        events = read_json(output / 'task-2/rollout-0/trajectory.json')['tree_navigation']
        self.assertTrue(any(event.get('node_after') == leaf['leaf_id']
                            and event.get('content_version') == leaf['version'] for event in events))
        self.assertEqual(len(list((output / 'trees/versions').glob('*.yaml'))), 2)
        self.assertEqual(read_json(output / 'trees/pending.json')['entries'][0]['status'], 'promoted')
        self.assertEqual(len(read_json(output / 'trees/pending.json')['entries']), 1)

    def test_unknown_grade_after_a_natural_open_enters_the_pending_pool(self):
        output = Path(self.tmp.name) / 'regrade'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       'regrade', output=output)
        update = read_json(output / 'task-0/update.json')
        tests = update['tree_evidences']['tests']
        navigation = update['tree_evidences']['navigation']
        self.assertTrue(update['accepted'])
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'verification_rejected')
        self.assertEqual(update['tree_reason'], 'grade_unknown')
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertTrue(navigation['opened_naturally'])
        self.assertTrue(navigation['leaf_read'])
        self.assertEqual(update['tree_evidences']['action']['status'], 'supported')
        self.assertEqual(update['tree_evidences']['action']['reason'], 'command_succeeded')
        self.assertEqual(tests['status'], 'unknown')
        self.assertEqual(tests['reason'], 'grade_timeout')
        self.assertFalse((output / 'task-0/expansion/retest-m1').exists())
        self.assertFalse((output / 'task-0/expansion/explicit-diag').exists())
        pool = read_json(output / 'trees/pending.json')
        self.assertEqual(len(pool['entries']), 1)
        self.assertEqual(pool['entries'][0]['status'], 'pending_regrade')
        self.assertEqual(pool['entries'][0]['missing_evidence'], 'behavior_grade')
        self.assertNotIn(update['tree_leaf']['leaf_id'],
                         load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml").nodes)

    def test_explicit_code_change_can_be_repaired_but_a_mention_cannot(self):
        output = Path(self.tmp.name) / 'code'
        self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                       'code-explicit', output=output)
        diagnosis = read_json(output / 'task-0/expansion/explicit-diag/explicit-diagnosis.json')
        self.assertEqual(diagnosis['action']['status'], 'supported')
        self.assertEqual(diagnosis['action']['reason'], 'code_change_applied')
        self.assertEqual(diagnosis['action']['added'], 'priority = read_file_priority()')
        self.assertFalse(diagnosis['action']['opened_naturally'])
        self.assertTrue(diagnosis['explicit_disclosure'])
        self.assertFalse(diagnosis['opened_naturally'])
        self.assertTrue(diagnosis['behavior_verified'])
        self.assertTrue((output / 'task-0/expansion/retest-route').is_dir())
        self.assertFalse(read_json(output / 'task-0/expansion/explicit-diag/progressive-verification.json')['opened_naturally'])
        self.assertNotIn('EXPLICIT_DIAGNOSIS', _system(
            read_json(output / 'task-0/expansion/retest-route/rollout-0/trajectory.json')))

        for policy, detail in (('comment-explicit', 'comment'), ('string-explicit', 'string')):
            case = Path(self.tmp.name) / policy
            self.run_tasks([{'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue'}],
                           policy, output=case)
            refused = read_json(case / 'task-0/update.json')
            mention = read_json(case / 'task-0/expansion/explicit-diag/explicit-diagnosis.json')
            self.assertEqual(mention['action']['status'], 'unknown')
            self.assertEqual(mention['action']['reason'], 'mention_is_not_adoption')
            self.assertEqual(mention['action']['detail'], detail)
            self.assertFalse(mention['action']['opened_naturally'])
            self.assertFalse(mention['behavior_verified'])
            self.assertFalse(refused['tree_accepted'])
            self.assertEqual(refused['after_tree_version'], refused['before_tree_version'])
            self.assertFalse((case / 'task-0/expansion/retest-route').exists())

    def test_retry_mount_uses_the_middle_failure_route(self):
        output = Path(self.tmp.name) / 'middle'
        tasks = [
            {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nDEFER_MOUNT'},
            {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue\nMIDDLE_ONLY'},
        ]
        self.run_tasks(tasks, 'middle', output=output)
        first = read_json(output / 'task-0/update.json')
        second = read_json(output / 'task-1/update.json')
        self.assertEqual(first['tree_decision'], 'mount_deferred')
        self.assertEqual(first['pending_pool']['entries'][0]['status'], 'pending_mount')
        for rollout, token in ((0, 'config_priority=unknown'), (1, 'config_priority=file'),
                               (2, 'config_priority=unknown')):
            events = read_json(output / f'task-1/rollout-{rollout}/trajectory.json')['tree_navigation']
            outputs = '\n'.join(str(event.get('output') or '') for event in events)
            self.assertIn(token, outputs)
        self.assertEqual(second['tree_decision'], 'pending_promoted')
        self.assertTrue(second['tree_accepted'])
        self.assertEqual(second['source_mount']['rollout'], 1)
        self.assertEqual([second['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(second['pending_pool']['entries'][0]['status'], 'promoted')
        self.assertEqual(second['pending_pool']['entries'][0]['promoted_in_task'], 'task-1')
        saved = read_json(output / 'task-1/expansion/pending-retry/diverge/variant.json')
        self.assertEqual(saved['prompt'], 'Read the config priority check, then follow the opened leaf.')
        self.assertNotIn('PENDING_OPEN', saved['prompt'])
