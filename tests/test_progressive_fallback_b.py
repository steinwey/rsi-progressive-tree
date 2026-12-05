"""Asymmetric B writes an original PASS lesson into the run tree and refuses a falsified one."""
import copy
import hashlib
import importlib.util
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import evolve_skill as real_evolve_skill
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json, write_json
from rsi.core.config import load_benchmark_config, load_config
from rsi.experiment import checkpoints
from rsi.skills.directory import directory_schema, read_skill_directory
from rsi.skills.progressive_tree import load_tree


PHRASE = 'ORIGIN_PASS_LESSON apply the file value before an environment override.'
BULLET = ('- **File priority:** when a repository config sets priority to file, '
          'run `apply-file-priority` before an environment override.')
CODE_BULLET = ('- **File priority:** when a repository config sets priority to file, '
               'keep the assignment `priority = read_file_priority()`.')
COMMENT_DIFF = """--- a/src/priority.py
+++ b/src/priority.py
@@ -1 +1,2 @@
 priority = os.environ.get("PRIORITY")
+# priority = read_file_priority()
"""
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
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
AGENT_B = 'configs/agent/progressive-g4-predictive-fallback-b.yaml'
BENCH_B = 'configs/benchmark/click15-progressive-g4-predictive-fallback-b.yaml'
UNCHANGED = {
    ROOT / 'skills/progressive/parameter-defaults.yaml':
        '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    ROOT / 'skills/progressive/current.json':
        'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    ROOT / 'skills/progressive/click-parameter-defaults.yaml':
        'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
    ROOT / 'configs/agent/exp-c-mech-practice.yaml':
        '051e2f0553b251c8bf4b14fa3443eeee5e916145eee6b468f0209a6722a9969c',
    ROOT / 'configs/agent/progressive-g2-shared.yaml':
        'd2909578c985f63eba4db5e4b6e79e854e9eafeafd40e0b23891716bfa742c1c',
    ROOT / 'configs/agent/progressive-g3-complementary.yaml':
        'e166299c642b04cb61cb908176e13c70747dd4df70c9e8790c78f49fd7f3afee',
    ROOT / 'configs/agent/progressive-g4-predictive.yaml':
        '74aaf757c372d57b7a5af9013844dfe7463c3b172feeb2f8b27fbe61f664af3a',
    ROOT / 'configs/benchmark/click15-progressive-g2-shared.yaml':
        'fd0acc1c1f158afa1a2d6a5b9a134e52ba56b4b4bd9feb130a7b3ffb1033353e',
    ROOT / 'configs/benchmark/click15-progressive-g3-complementary.yaml':
        '4b298997b1f005360d9226a74251a328c7adb6e2407e9130ae9c9f1a1dcfbbbe',
    ROOT / 'configs/benchmark/click15-progressive-g4-predictive.yaml':
        'da0e47cea8b1838c56a72edf9d739e254875061f384af9bb1cf64df73f932f6a',
    ROOT / 'configs/benchmark/click15-exp-c-mech-practice.yaml':
        '981606b12035e54652860b2844b5ce42ce853da8e26ec017909a7753a524546f',
}


class Scenario:
    policy = 'invalid'
    pass_mode = 'records'


CALLS = []
CALL_LOCK = threading.Lock()


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bash(command):
    return f'```bash\n{command}\n```'


def _commands(messages):
    blob = '\n'.join(message.get('content') or '' for message in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _blob(messages):
    return '\n'.join(message.get('content') or '' for message in messages)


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
        'schema': 1, 'id': 'fallback-b-seed', 'root': 'l0-root',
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
                     'match': '(?m)^config_priority=file\\s*$'},
                    {'observation': 'priority_env', 'child': 'l2-env-slot',
                     'match': '(?m)^config_priority=env\\s*$'},
                ],
                'children': ['l2-file-slot', 'l2-env-slot'],
            },
            'l2-file-slot': leaf('l2-file-slot', '文件槽', 'NODE_BODY l2-file-slot\n槽位还没有验收过的动作。'),
            'l2-env-slot': leaf('l2-env-slot', '环境槽', 'NODE_BODY l2-env-slot\n沿用环境给出的优先级。'),
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')


def decide_learn(messages):
    commands = _commands(messages)
    render = _render(messages)
    if re.search(r'^kind: skill\s*$', render, re.M):
        named = re.search(r'`([^`\n]+)`', render)
        if named:
            text = ' '.join(named.group(1).split())
            if text not in commands:
                return _bash(text)
        return _bash(SUBMIT)
    if re.search(r'^kind: check\s*$', render, re.M):
        if 'MISS_LEAF' in _blob(messages) and 'ROUTE_HINT_OPEN' not in render:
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


def decide(messages):
    blob = _blob(messages)
    if 'EXPLICIT_DIAGNOSIS' in blob:
        if 'record-comment' not in _commands(messages):
            return _bash('record-comment')
        return _bash(SUBMIT)
    if 'SOLVED_WITHOUT_LEAF' in blob:
        if 'apply-file-priority' not in _commands(messages):
            return _bash('apply-file-priority')
        return _bash(SUBMIT)
    if 'READ_NEXT_LEAF' in blob:
        render = _render(messages)
        if re.search(r'^kind: skill\s*$', render, re.M):
            return _bash(SUBMIT)
        if re.search(r'^kind: contract\s*$', render, re.M):
            for line in render.splitlines():
                match = re.match(r'child:\s+(\S+)\s+\|\s+', line.strip())
                if match and match.group(1).startswith('l2-'):
                    command = f'rsi-tree expand {match.group(1)}'
                    if command not in _commands(messages):
                        return _bash(command)
            return _bash(SUBMIT)
        return _bash('rsi-tree show')
    return decide_learn(messages)


def _summary_module():
    path = ROOT / 'scripts' / 'summarize_progressive_runs.py'
    spec = importlib.util.spec_from_file_location('summarize_progressive_fallback_b', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _failure_record():
    return {
        'record_source': 'error',
        'instance_id': 'task-0:rollout-4',
        'items': [{
            'type': 'failure_memory',
            'title': 'File priority lesson',
            'description': 'The file value was ignored while an environment override was applied.',
            'content': PHRASE,
        }],
        'verification': {'analysis_run_id': 'pass-1'},
    }


def _failure_proposal(args, kwargs):
    skill, config = args[2], args[3]
    folder = Path(kwargs['folder'])
    analyze = list(kwargs.get('analyze_rollouts') or [])
    root = folder / 'trace2skill'
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'usage.json', {'total': {
        'calls': 1, 'input_tokens': 17, 'output_tokens': 4, 'reasoning_tokens': 0, 'cost_usd': 0,
    }, 'clients': []})
    files = read_skill_directory(skill, directory_schema=directory_schema(config))
    lesson = f'- **File priority lesson:** {PHRASE}\n'
    changes = {'SKILL.md': files['SKILL.md'].rstrip() + '\n\n' + lesson}
    if Scenario.pass_mode == 'empty':
        return {'changes': {}, 'reason': 'no pass evidence', 'evidence_rollouts': analyze,
                'changelog': [], 'model_changelog': [], 'completion': 'no_changes'}
    if Scenario.pass_mode == 'summary-zero':
        write_json(root / 'editor-records.json', [_failure_record()])
        write_json(root / 'failure-filter-summary.json', {
            'total_reports': 1,
            'statuses': {'PASS': 0, 'FAIL': 1, 'UNVERIFIED': 0, 'ERROR': 0},
            'accepted_reports': 0,
            'rejected_reports': 1,
            'reports_passed_to_skill_editor': 0,
            'reports': [],
        })
        return {'changes': changes, 'reason': 'filtered', 'evidence_rollouts': analyze,
                'changelog': ['filtered'], 'model_changelog': [], 'completion': 'no_changes'}
    if Scenario.pass_mode == 'records':
        write_json(root / 'editor-records.json', [_failure_record()])
    return {'changes': changes, 'reason': 'origin pass lesson', 'evidence_rollouts': analyze,
            'changelog': ['Add the origin lesson'], 'model_changelog': [], 'completion': 'complete'}


def _wrapped_evolve(*args, **kwargs):
    folder = Path(kwargs.get('folder'))
    analyze = kwargs.get('analyze_rollouts')
    recorded = list(analyze) if isinstance(analyze, list) else analyze
    with CALL_LOCK:
        CALLS.append((folder.name, recorded))
    if folder.name == 'traditional-failure':
        return _failure_proposal(args, kwargs)
    return real_evolve_skill(*args, **kwargs)


class FallbackBEnvironment:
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
        prompt = self.owner.task.get('prompt') or ''
        if 'RSI_MANIFEST=' in command:
            return {'returncode': 0, 'output': 'RSI_MANIFEST=' + json.dumps(self.manifest, sort_keys=True)}
        if command == 'check-config-priority':
            if 'DEFER_MOUNT' in prompt:
                return {'returncode': 0, 'output': 'config_priority=unknown\n'}
            return {'returncode': 0, 'output': 'config_priority=file\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class FallbackBBackend:
    barrier = None

    def __init__(self, task, folder, config):
        self.task, self.folder = task, Path(folder)
        self.commands = []
        self.env = FallbackBEnvironment(self)
        if self.barrier is not None and task.get('id') in ('task-0', 'task-1'):
            self.barrier.wait(timeout=60)

    def artifact(self):
        prompt = self.task.get('prompt') or ''
        if str(self.task.get('id', '')).startswith('synth-'):
            if 'COMMENT_CANDIDATE' in prompt:
                return COMMENT_DIFF
            applies = [command for command in self.commands if command.startswith('apply-')]
            return applies[-1] if applies else ''
        return 'patch-' + self.folder.name

    def score(self, artifact):
        prompt = self.task.get('prompt') or ''
        task_id = str(self.task.get('id', ''))
        if task_id.startswith('synth-'):
            if 'GRADE_TIMEOUT' in prompt:
                return {'success': False, 'reason': 'grade_timeout', 'checked_behavior': False}
            if 'TARGET_FAIL' in prompt:
                return {'success': False, 'reason': 'target_assertion_persists', 'checked_behavior': True}
            if 'COMMENT_CANDIDATE' in prompt:
                if 'EXPLICIT_DIAGNOSIS' not in prompt:
                    return {'success': False, 'checked_behavior': True}
                return {'success': True, 'checked_behavior': True}
            return {'success': 'apply-file-priority' in (artifact or ''), 'checked_behavior': True}
        if task_id == 'task-1':
            return {'success': True, 'checked_behavior': True}
        if self.folder.name == 'rollout-4':
            return {'success': False, 'checked_behavior': True}
        return {'success': True, 'checked_behavior': True}

    def close(self):
        return None


class FallbackBModels:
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
                system = messages[0].get('content', '') if messages else ''
                user = messages[1].get('content', '') if len(messages) > 1 else ''
                if system.startswith('PROGRESSIVE_PREDICTION_REQUEST'):
                    return {'content': json.dumps({'abstain': True, 'predictions': []})}
                if system.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                    if Scenario.policy == 'invalid':
                        return {'content': 'not-json'}
                    if Scenario.policy == 'bypass':
                        prompt = 'SOLVED_WITHOUT_LEAF Fix the priority.'
                    elif Scenario.policy == 'comment-explicit':
                        prompt = 'MISS_LEAF COMMENT_CANDIDATE Fix the priority without guessing a leaf.'
                    elif Scenario.policy == 'regrade':
                        prompt = 'GRADE_TIMEOUT Read the config priority check, then follow the opened leaf.'
                    elif Scenario.policy == 'target-fail':
                        prompt = 'TARGET_FAIL Read the config priority check, then follow the opened leaf.'
                    else:
                        prompt = 'Read the config priority check, then follow the opened leaf.'
                    return {'content': json.dumps({
                        'action': 'apply-file-priority', 'prompt': prompt,
                        'issue_description': 'File priority was ignored.',
                    })}
                if system.startswith('PROGRESSIVE_ROUTE_REPAIR'):
                    payload = json.loads(user)
                    return {'content': json.dumps({
                        'node_id': payload['check_id'], 'summary': payload['check_summary'],
                        'body': payload['check_body'],
                    }, ensure_ascii=False)}
                if system.startswith('You perform residual refinement'):
                    return {'content': 'not-json'}
                if system.startswith('You are a senior software-engineering Skill Optimizer'):
                    mechanism = dict(MECHANISM)
                    if Scenario.policy == 'comment-explicit':
                        mechanism['candidate_skill_bullet'] = CODE_BULLET
                    return {'content': json.dumps(mechanism)}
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
                if self.name == 'judge':
                    return {'content': '{"score": 1}'}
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


def _task(task_id, policy):
    if task_id == 'task-1':
        prompt = 'Read the next recorded lesson.\nREAD_NEXT_LEAF'
    elif policy == 'defer':
        prompt = 'Fix the visible priority issue\nDEFER_MOUNT'
    else:
        prompt = 'Fix the visible priority issue'
    return {'id': task_id, 'benchmark': 'swe', 'repo': 'acme', 'prompt': prompt}


class ProgressiveFallbackBTests(unittest.TestCase):
    def setUp(self):
        self._protected = {path: path.read_bytes() for path in UNCHANGED}
        for path, digest in UNCHANGED.items():
            self.assertEqual(_sha256(path), digest, path)
        self.addCleanup(self._files_unchanged)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        _seed(self.seed)
        gate = patch('rsi.agent.runner.functional_gate', return_value={'passed': True})
        evolved = patch('rsi.agent.runner.evolve_skill', side_effect=_wrapped_evolve)
        gate.start()
        evolved.start()
        self.addCleanup(gate.stop)
        self.addCleanup(evolved.stop)

    def _files_unchanged(self):
        for path, raw in self._protected.items():
            self.assertEqual(path.read_bytes(), raw, path)

    def _runtime(self, arm):
        config = copy.deepcopy(load_config(ROOT / AGENT_B))
        for role, name in (
            ('model', 'solver'), ('judge_model', 'judge'), ('skill_editor_model', 'editor'),
            ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst'),
        ):
            config[role]['name'] = name
        config['progressive_tree']['tree'] = str(self.seed)
        config['progressive_tree']['allocation'] = 'shared'
        config['progressive_tree']['prediction'] = {'enabled': False}
        config['expansion']['asymmetric'] = arm
        return config

    def _run(self, name, policy, pass_mode, arm='B', second=False):
        Scenario.policy = policy
        Scenario.pass_mode = pass_mode
        with CALL_LOCK:
            CALLS.clear()
        output = Path(self.tmp.name) / name
        tasks = [_task('task-0', policy)]
        if second:
            tasks.append(_task('task-1', policy))
        FallbackBBackend.barrier = threading.Barrier(5 if second else 5)
        run_experiment(tasks, self._runtime(arm), str(output), backend_factory=FallbackBBackend,
                       model_factory=FallbackBModels())
        with CALL_LOCK:
            calls = list(CALLS)
        return output, calls

    def _assert_fallback_tokens(self, output):
        final = next(item for item in read_json(output / 'summary.json') if item['task_id'] == 'task-0')
        success = read_json(output / 'task-0' / 'trace2skill' / 'usage.json')['total']
        fallback = read_json(output / 'task-0' / 'traditional-failure' / 'trace2skill' / 'usage.json')['total']
        solver = {'input_tokens': 0, 'output_tokens': 0}
        for path in (output / 'task-0').glob('rollout-*/trajectory.json'):
            item = read_json(path)
            for bucket in (item.get('usage') or {}, item.get('action_repair_usage') or {}):
                for key in solver:
                    solver[key] += int(bucket.get(key) or 0)
        selector = final.get('selector_usage') or {}
        for key in ('input_tokens', 'output_tokens'):
            expected = (solver[key] + int(selector.get(key) or 0) + int(success.get(key) or 0)
                        + int(fallback.get(key) or 0))
            self.assertEqual(final[key], expected)
            self.assertGreater(int(fallback.get(key) or 0), 0)
        self.assertEqual(final['tokens'], final['input_tokens'] + final['output_tokens'])

    def _leaf(self, output):
        update = read_json(output / 'task-0' / 'update.json')
        tree = load_tree(output / 'trees' / 'versions' / f"{update['after_tree_version']}.yaml")
        leaves = [node for node in tree.nodes.values()
                  if (node.provenance or {}).get('verification_tier') == 'origin_pass_fallback']
        self.assertEqual(len(leaves), 1)
        return update, tree, leaves[0]

    def test_unverified_outcomes_write_a_leaf_the_next_task_expands(self):
        cases = (
            ('invalid', 'records', 'no_valid_variant'),
            ('defer', 'records', 'mount_deferred'),
            ('regrade', 'records', 'grade_unknown'),
            ('invalid', 'skill', 'no_valid_variant'),
        )
        for policy, pass_mode, trigger in cases:
            with self.subTest(policy=policy, pass_mode=pass_mode):
                output, calls = self._run(f'{policy}-{pass_mode}', policy, pass_mode, second=True)
                failure_calls = [item for item in calls if item[0] == 'traditional-failure']
                self.assertEqual(failure_calls, [('traditional-failure', [4])])
                update, tree, leaf = self._leaf(output)
                self.assertEqual(update['tree_decision'], 'fallback_pass_leaf_accepted')
                self.assertEqual(update['fallback'], 'traditional_failure_analysis')
                self.assertTrue(update['tree_accepted'])
                self.assertTrue(update['accepted'])
                self.assertNotEqual(update['before_tree_version'], update['after_tree_version'])
                self.assertEqual(leaf.provenance['source'], 'origin_pass_fallback')
                self.assertEqual(leaf.provenance['verification_tier'], 'origin_pass_fallback')
                self.assertEqual(leaf.provenance['source_task_id'], 'task-0')
                self.assertEqual(leaf.provenance['fallback_trigger'], trigger)
                self.assertEqual(leaf.provenance['evidence_rollouts'], [4])
                self.assertIs(leaf.calibration['provisional'], True)
                self.assertIs(leaf.calibration['cross_path_verified'], False)
                self.assertEqual(leaf.level, 2)
                self.assertIn(leaf.id, tree.nodes[tree.root].children)
                self.assertEqual(tree.nodes[tree.root].level, 0)
                self.assertIn(PHRASE, leaf.operation)
                skill = (output / 'skills' / 'versions' / update['after_skill_version'] / 'SKILL.md')
                self.assertNotIn(PHRASE, skill.read_text(encoding='utf-8'))
                pending = read_json(output / 'trees' / 'pending.json')
                self.assertFalse(any(item.get('source_task_id') == 'task-0' and item.get('status') != 'promoted'
                                     for item in pending['entries']))
                if pass_mode == 'skill':
                    self.assertFalse((output / 'task-0' / 'traditional-failure' / 'trace2skill'
                                      / 'editor-records.json').is_file())
                trajectory = read_json(output / 'task-1' / 'rollout-0' / 'trajectory.json')
                system = next(message['content'] for message in trajectory['messages']
                              if message['role'] == 'system')
                self.assertNotIn(PHRASE, system)
                events = trajectory['tree_navigation']
                showed = [event for event in events if event['kind'] == 'show']
                opened = [event for event in events if event['kind'] == 'expand' and event['node_after'] == leaf.id]
                self.assertTrue(showed)
                self.assertNotIn(PHRASE, showed[0]['output'])
                self.assertEqual(opened[0]['command'], f'rsi-tree expand {leaf.id}')
                self.assertIn(PHRASE, opened[0]['output'])
                self.assertLess(events.index(showed[0]), events.index(opened[0]))
                later = '\n'.join(message.get('content') or '' for message in trajectory['messages'])
                self.assertIn(PHRASE, later)
                if policy == 'invalid' and pass_mode == 'records':
                    self._assert_fallback_tokens(output)
                    summary = _summary_module().summarize_run(output)
                    self.assertEqual(summary['leaf_funnel']['fallback_pass_leaf_accepted'], 1)
                    self.assertEqual(summary['leaf_funnel']['leaf_accepted'], 0)
                    markdown = _summary_module().format_markdown([summary])
                    self.assertIn('Fallback pass', markdown)
                    self.assertIn('| 0 | 0 | 0 | 0 | 0 | 1 |', markdown)

    def test_falsified_or_bypassed_variants_do_not_fall_back(self):
        cases = (
            ('comment-explicit', 'explicit_behavior_unverified'),
            ('bypass', 'verification_rejected'),
            ('target-fail', 'verification_rejected'),
        )
        for policy, decision in cases:
            with self.subTest(policy=policy):
                output, calls = self._run(policy, policy, 'records')
                self.assertEqual([item for item in calls if item[0] == 'traditional-failure'], [])
                self.assertFalse((output / 'task-0' / 'traditional-failure').exists())
                update = read_json(output / 'task-0' / 'update.json')
                self.assertEqual(update['tree_decision'], decision)
                self.assertEqual(update['fallback'], 'none')
                self.assertFalse(update['tree_accepted'])
                self.assertEqual(update['before_tree_version'], update['after_tree_version'])
                self.assertEqual(len(list((output / 'trees' / 'versions').glob('*.yaml'))), 1)
                self.assertTrue(update['accepted'])
                if policy == 'bypass':
                    self.assertEqual(update['tree_reason'], 'variant_solved_without_leaf')
                if policy == 'target-fail':
                    self.assertNotIn('tree_reason', update)

    def test_fallback_without_pass_evidence_does_not_write_a_leaf(self):
        for pass_mode in ('empty', 'summary-zero'):
            with self.subTest(pass_mode=pass_mode):
                output, calls = self._run(pass_mode, 'invalid', pass_mode)
                self.assertEqual([item for item in calls if item[0] == 'traditional-failure'],
                                 [('traditional-failure', [4])])
                update = read_json(output / 'task-0' / 'update.json')
                self.assertEqual(update['tree_decision'], 'no_valid_variant')
                self.assertEqual(update['fallback'], 'none')
                self.assertEqual(update.get('fallback_detail'), 'fallback_no_pass_evidence')
                self.assertFalse(update['tree_accepted'])
                self.assertEqual(update['before_tree_version'], update['after_tree_version'])
                self.assertTrue(update['accepted'])
                self.assertNotEqual(update['before_skill_version'], update['after_skill_version'])
                self.assertEqual(len(list((output / 'trees' / 'versions').glob('*.yaml'))), 1)
                pending = read_json(output / 'trees' / 'pending.json')
                self.assertEqual([item['source_task_id'] for item in pending['entries']], ['task-0'])
                self.assertEqual(pending['entries'][0]['status'], 'pending_variant')
                note = read_json(output / 'task-0' / 'traditional-failure' / 'fallback.json')
                self.assertEqual(note['detail'], 'fallback_no_pass_evidence')
                self._assert_fallback_tokens(output)

    def test_asymmetric_a_never_calls_traditional_failure(self):
        output, calls = self._run('arm-a', 'invalid', 'records', arm='A')
        self.assertEqual([item for item in calls if item[0] == 'traditional-failure'], [])
        self.assertFalse((output / 'task-0' / 'traditional-failure').exists())
        update = read_json(output / 'task-0' / 'update.json')
        self.assertEqual(update['tree_decision'], 'no_valid_variant')
        self.assertEqual(update['fallback'], 'none')
        self.assertEqual(update['before_tree_version'], update['after_tree_version'])
        self.assertTrue(update['accepted'])

    def test_interrupted_commit_resumes_without_a_second_leaf(self):
        Scenario.policy = 'invalid'
        Scenario.pass_mode = 'records'
        output = Path(self.tmp.name) / 'resume'
        real_write = checkpoints.write_json

        def interrupt(path, payload):
            if Path(path).name == 'checkpoint.json' and len(payload.get('completed') or []) >= 1:
                raise KeyboardInterrupt
            real_write(path, payload)

        FallbackBBackend.barrier = threading.Barrier(5)
        with patch('rsi.experiment.checkpoints.write_json', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_experiment([_task('task-0', 'invalid')], self._runtime('B'), str(output),
                               backend_factory=FallbackBBackend, model_factory=FallbackBModels())
        self.assertEqual(read_json(output / 'checkpoint.json')['completed'], [])
        saved = read_json(output / 'config.json')
        manifest = read_json(output / 'task-manifest.json')
        FallbackBBackend.barrier = threading.Barrier(5)
        resumed = run_experiment(manifest, saved, str(output), resume=True,
                                 backend_factory=FallbackBBackend, model_factory=FallbackBModels())
        self.assertEqual([item['task_id'] for item in resumed], ['task-0'])
        checkpoints.resume_request(output)
        state = read_json(output / 'checkpoint.json')
        self.assertEqual(len(state['completed']), 1)
        tree = load_tree(output / 'trees' / 'versions' / f"{state['current_tree_version']}.yaml")
        leaves = [node for node in tree.nodes.values()
                  if (node.provenance or {}).get('verification_tier') == 'origin_pass_fallback']
        self.assertEqual(len(leaves), 1)
        self.assertIn(PHRASE, leaves[0].operation)
        self.assertEqual(len(list((output / 'trees' / 'versions').glob('*.yaml'))), 2)
        self.assertEqual(len((output / 'skills' / 'history.jsonl').read_text(encoding='utf-8').splitlines()), 1)

    def test_fallback_b_config_loads(self):
        config = load_config(ROOT / AGENT_B)
        self.assertEqual(config['expansion']['mode'], 'off')
        self.assertEqual(config['expansion']['asymmetric'], 'B')
        self.assertIs(config['progressive_tree']['enabled'], True)
        self.assertEqual(config['progressive_tree']['allocation'], 'complementary')
        self.assertIs(config['progressive_tree']['prediction']['enabled'], True)
        original = (ROOT / 'configs/agent/progressive-g4-predictive.yaml').read_text(encoding='utf-8')
        copied = (ROOT / AGENT_B).read_text(encoding='utf-8')
        self.assertEqual(copied, original.replace('asymmetric: "A"', 'asymmetric: "B"', 1))
        bench = load_benchmark_config(ROOT / BENCH_B)
        self.assertEqual(Path(bench['config']).resolve(), (ROOT / AGENT_B).resolve())
        self.assertEqual(bench['label'], 'click15-progressive-g4-predictive-fallback-b')
        self.assertEqual(bench['rollouts'], 5)
        original_bench = (ROOT / 'configs/benchmark/click15-progressive-g4-predictive.yaml').read_text(encoding='utf-8')
        copied_bench = (ROOT / BENCH_B).read_text(encoding='utf-8')
        expected = original_bench.replace(
            'config: ../agent/progressive-g4-predictive.yaml',
            'config: ../agent/progressive-g4-predictive-fallback-b.yaml', 1)
        expected = expected.replace(
            'label: click15-progressive-g4-predictive\n',
            'label: click15-progressive-g4-predictive-fallback-b\n', 1)
        self.assertEqual(copied_bench, expected)
