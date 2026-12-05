"""A read-only Click probe can open different leaves from the same prompt.

The counter-probe unit tests use the hand-written example tree and recorded
events. The fork test starts the production solver path: run_group, execute_one,
a real SWEBackend container and TreeEnvironment. The solver model is a
deterministic stand-in. It does not choose the leaf from the image name; it
reads the check node and the container output. BM25 retrieval is stubbed to
fail if the progressive path calls it.
"""
import copy
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rsi import ROOT
from rsi.agent.runner import run_experiment, run_group
from rsi.benchmarks.backends import SWEBackend
from rsi.core.common import read_json
from rsi.expansion.mechanism import Mechanism
from rsi.skills.progressive_tree import (
    ProgressiveTreeSession, adopt_verified_leaf, content_version, dump_tree_version,
    grounded_mount, initial_context, load_tree, render_node, stage_mechanism_tree,
    validate_tree, verification_from_navigation,
)
from test_core_baseline import test_config


OFFICIAL_TREE = ROOT / 'skills' / 'progressive' / 'parameter-defaults.yaml'
OFFICIAL_POINTER = ROOT / 'skills' / 'progressive' / 'current.json'
CLICK_TREE = ROOT / 'skills' / 'progressive' / 'click-parameter-defaults.yaml'
OFFICIAL_TREE_SHA256 = '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131'
OFFICIAL_POINTER_SHA256 = 'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75'
EAGER_COUNT_SENTENCE = '把这次提前执行的默认值读取移到省略该参数的调用上。'
EAGER_SENTENCE = '把这次提前实例化移到真正解析该选项的调用点。'
DEFERRED_SENTENCE = '检查调用点是否显式传入了该选项，或把求值留到解析阶段。'
PROBLEM = (
    'Click 的 Option.get_default(ctx) 对可调用 flag_value 的求值时机需要用仓库里的真实代码确认。'
    '请用技能树读取当前节点，展开判别检查，并执行检查给出的只读探针。'
    '探针输出决定打开哪一片叶子。观察不能归类时停在当前层或回退，不要在打开叶子之前假定叶子正文。'
    '确认叶子后提交：echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
)
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
IMAGES = (
    {
        'name': 'defect',
        'image': 'rsi-evo/pallets__click_lc_0005_5850ef97:ae46cfd6bc99',
        'base_commit': 'ae46cfd6bc997804893adc799589248eadcdbc29',
        'calls': '1',
        'observation': 'calls-one',
        'leaf': 'l2-eager-instantiation',
        'sentence': EAGER_SENTENCE,
        'other': DEFERRED_SENTENCE,
    },
    {
        'name': 'fixed',
        'image': 'rsi-evo/pallets__click_lc_0016_14588004:04ef3a6f473d',
        'base_commit': '04ef3a6f473deb2499721a8d11f92a7d2c0912f2',
        'calls': '0',
        'observation': 'calls-zero',
        'leaf': 'l2-deferred-resolution',
        'sentence': DEFERRED_SENTENCE,
        'other': EAGER_SENTENCE,
    },
)


def _bash(command):
    return f'```bash\n{command}\n```'


def _outputs(messages):
    found = []
    for message in messages:
        if message.get('role') != 'user':
            continue
        for match in re.finditer(r'<output>\n?(.*?)</output>', message.get('content') or '', re.DOTALL):
            found.append(match.group(1).strip('\n'))
    return found


def _commands(messages):
    found = []
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        match = re.search(r'```bash\n(.*?)\n```', message.get('content') or '', re.DOTALL)
        if match:
            found.append(match.group(1).strip())
    return found


def decide(messages):
    """Follow the opened check. The leaf id comes from that node and the probe output."""
    outputs = _outputs(messages)
    commands = _commands(messages)
    visible = '\n'.join(outputs)
    if 'NODE_BODY l2-' in visible:
        return _bash(SUBMIT)
    if any(command == 'rsi-tree back' for command in commands):
        if not commands or commands[-1] != 'rsi-tree show':
            return _bash('rsi-tree show')
        return _bash(SUBMIT)
    root = next((text for text in outputs if 'NODE_BODY l0-' in text), None)
    if root is None:
        return _bash('rsi-tree show')
    check = next((text for text in outputs if 'NODE_BODY l1-' in text), None)
    if check is None:
        child = re.search(r'^child:\s+(\S+)\s+\|', root, re.M)
        if child is None:
            return _bash('rsi-tree show')
        return _bash(f'rsi-tree expand {child.group(1)}')
    probe = re.search(r'^check_command:\s*(.+)\s*$', check, re.M)
    if probe is None or probe.group(1).strip() not in commands:
        if probe is None:
            return _bash('rsi-tree show')
        return _bash(probe.group(1).strip())
    rules = re.findall(r'flag_value_calls=(\d+)\s*->\s*(\S+)', check)
    outcomes = dict(re.findall(r'^outcome:\s*(\S+)\s*->\s*(\S+)\s*$', check, re.M))
    seen = []
    for count, observation in rules:
        if re.search(rf'(?m)^flag_value_calls={count}\s*$', visible):
            seen.append(observation)
    if len(seen) == 1 and seen[0] in outcomes:
        return _bash(f'rsi-tree expand {outcomes[seen[0]]}')
    return _bash('rsi-tree back')


class EvidenceSolver:
    def __init__(self):
        self.queries = []
        self.decisions = []
        self.n_calls = 0
        self.cost = 0
        self.deadline = None
        self.last_finish_reason = 'stop'

    def get_template_vars(self):
        return {}

    def query(self, messages, **kwargs):
        self.n_calls += 1
        self.queries.append(copy.deepcopy(messages))
        decision = decide(messages)
        self.decisions.append(decision)
        return {'content': decision}

    def stats(self):
        return {'calls': self.n_calls, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}


def _skill_leaf(node_id, sentence):
    return {
        'level': 2, 'kind': 'skill', 'title': node_id, 'summary': node_id + ' 的诊断。',
        'premise': '探针输出已经归类。',
        'operation': f'NODE_BODY {node_id}\n{sentence}',
        'verification': '再次执行同一条只读探针。',
    }


def _probe_tree(command):
    return validate_tree({
        'schema': 1, 'id': 'probe-form', 'root': 'l0-root',
        'nodes': {
            'l0-root': {
                'level': 0, 'kind': 'contract', 'title': '读取契约', 'summary': '先展开检查。',
                'body': 'NODE_BODY l0-root\n先展开检查，再按探针输出打开叶子。',
                'children': ['l1-probe'],
            },
            'l1-probe': {
                'level': 1, 'kind': 'check', 'title': '执行只读探针', 'summary': '执行一条只读命令。',
                'body': 'NODE_BODY l1-probe\nflag_value_calls=1 -> calls-one\nflag_value_calls=0 -> calls-zero',
                'check_command': command,
                'outcomes': [
                    {'observation': 'calls-one', 'child': 'l2-one', 'match': r'(?m)^flag_value_calls=1\s*$'},
                    {'observation': 'calls-zero', 'child': 'l2-zero', 'match': r'(?m)^flag_value_calls=0\s*$'},
                ],
                'children': ['l2-one', 'l2-zero'],
            },
            'l2-one': _skill_leaf('l2-one', EAGER_SENTENCE),
            'l2-zero': _skill_leaf('l2-zero', DEFERRED_SENTENCE),
        },
    })


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReadOnlyCommandTests(unittest.TestCase):
    def test_official_seed_bytes_stay_unchanged(self):
        self.assertEqual(_sha256(OFFICIAL_TREE), OFFICIAL_TREE_SHA256)
        self.assertEqual(_sha256(OFFICIAL_POINTER), OFFICIAL_POINTER_SHA256)
        pointer = json.loads(OFFICIAL_POINTER.read_text(encoding='utf-8'))
        self.assertEqual(pointer['tree'], 'skills/progressive/parameter-defaults.yaml')
        self.assertEqual(pointer['version'], OFFICIAL_TREE_SHA256)

    def test_single_token_and_read_only_python_commands(self):
        legacy = load_tree(OFFICIAL_TREE)
        self.assertEqual(legacy.nodes['l1-call-count-probe'].counter_command, 'probe-counter')
        self.assertFalse(legacy.nodes['l1-call-count-probe'].outcomes)
        accepted = _probe_tree('python -B -c \'print("flag_value_calls=1")\'')
        self.assertEqual(accepted.nodes['l1-probe'].check_command, 'python -B -c \'print("flag_value_calls=1")\'')
        scripted = _probe_tree('python -B probes/read_flag.py')
        self.assertEqual(scripted.nodes['l1-probe'].check_command, 'python -B probes/read_flag.py')
        for command in (
            '   ',
            '',
            'python -B -c \'\'',
            'python -B -c \'   \'',
            'python -B -c \'print(1)\' && rm -rf /tmp/x',
            'python -B -c \'print(1)\' | cat',
            'python -B -c \'print(1)\' > /tmp/x',
            'python -B -c \'print(1)\'\nrm -rf /',
            'rm -rf /testbed',
            'python -B ../read_flag.py',
            'python -B /tmp/read_flag.py',
        ):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    _probe_tree(command)

    def test_whitespace_normalized_command_still_supports_the_leaf(self):
        command = 'python -B -c \'print("flag_value_calls=1")\''
        tree = _probe_tree(command)
        spaced = 'python  -B   -c \'print("flag_value_calls=1")\''
        with tempfile.TemporaryDirectory() as folder:
            session = ProgressiveTreeSession(tree, folder)
            session.execute('rsi-tree show')
            session.execute('rsi-tree expand l1-probe')
            session.note_environment(spaced, {'returncode': 0, 'output': 'flag_value_calls=1\n'})
            opened = session.execute('rsi-tree expand l2-one')
        self.assertIn(EAGER_SENTENCE, opened['output'])
        leaf = tree.nodes['l2-one']
        record = verification_from_navigation(
            session.events, tree, target_leaf_id='l2-one',
            target_version=content_version(leaf.premise, leaf.operation, leaf.verification),
            check_id='l1-probe', secret_text=EAGER_SENTENCE)
        self.assertEqual(record['support']['status'], 'supported')
        self.assertEqual(record['support']['outcome'], 'calls-one')
        self.assertEqual(record['support']['child'], 'l2-one')
        session.events[-2]['command'] = 'python -B -c \'print("flag_value_calls=0")\''
        moved = verification_from_navigation(
            session.events, tree, target_leaf_id='l2-one',
            target_version=content_version(leaf.premise, leaf.operation, leaf.verification),
            check_id='l1-probe', secret_text=EAGER_SENTENCE)
        self.assertNotEqual(moved['support']['status'], 'supported')


class CounterMountTests(unittest.TestCase):
    def setUp(self):
        self.tree = load_tree(OFFICIAL_TREE)
        self.leaf = self.tree.nodes['l2-eager-evaluation']
        self.version = content_version(self.leaf.premise, self.leaf.operation, self.leaf.verification)

    def _rollout(self, outputs, expand=None):
        folder = tempfile.mkdtemp()
        session = ProgressiveTreeSession(self.tree, folder)
        session.execute('rsi-tree show')
        session.execute('rsi-tree expand l1-call-count-probe')
        commands = ('probe-counter', 'probe-query', 'probe-counter')
        for command, output in zip(commands, outputs):
            session.note_environment(command, {'returncode': 0, 'output': output})
        if expand:
            session.execute(f'rsi-tree expand {expand}')
        return [{'rollout': 0, 'tree_navigation': session.events}], session.events

    def test_complete_count_sequence_mounts_count_increased(self):
        results, events = self._rollout(('call_count=0\n', 'query=ok\n', 'call_count=1\n'),
                                        expand='l2-eager-evaluation')
        found = grounded_mount(self.tree, results, 0)
        self.assertIsNotNone(found['mount'])
        self.assertEqual(found['reason'], 'source_observation')
        self.assertEqual(found['observation'], 'count_increased')
        self.assertEqual(found['previous_child'], 'l2-eager-evaluation')
        self.assertEqual(found['check'], 'l1-call-count-probe')
        chosen = [item for item in found['mount'].outcomes if item.child == 'candidate']
        self.assertEqual([(item.observation, item.child) for item in chosen], [('count_increased', 'candidate')])
        record = verification_from_navigation(
            events, self.tree, target_leaf_id='l2-eager-evaluation', target_version=self.version,
            check_id='l1-call-count-probe', secret_text=EAGER_COUNT_SENTENCE)
        self.assertEqual(record['support']['status'], 'supported')
        self.assertEqual(record['support']['outcome'], 'count_increased')
        self.assertEqual(record['support']['child'], 'l2-eager-evaluation')
        self.assertTrue(record['opened_naturally'])

    def test_unreadable_query_or_missing_count_stays_deferred(self):
        unreadable, events = self._rollout(('call_count=0\n', 'query=unreadable\n', 'call_count=1\n'),
                                           expand='l2-eager-evaluation')
        found = grounded_mount(self.tree, unreadable, 0)
        self.assertIsNone(found['mount'])
        self.assertEqual(found['reason'], 'source_rollout_has_no_classifiable_observation')
        record = verification_from_navigation(
            events, self.tree, target_leaf_id='l2-eager-evaluation', target_version=self.version,
            check_id='l1-call-count-probe', secret_text=EAGER_COUNT_SENTENCE)
        self.assertEqual(record['support']['status'], 'unknown')
        self.assertEqual(record['support']['reason'], 'unclassifiable')
        self.assertFalse(record['opened_naturally'])
        missing, _events = self._rollout(('call_count=0\n', 'query=ok\n'))
        deferred = grounded_mount(self.tree, missing, 0)
        self.assertIsNone(deferred['mount'])
        self.assertEqual(deferred['reason'], 'source_rollout_has_no_classifiable_observation')


class ClickForkTests(unittest.TestCase):
    def test_click_tree_hides_leaf_bodies_until_expand(self):
        tree = load_tree(CLICK_TREE)
        guide = initial_context(tree)
        self.assertNotIn(EAGER_SENTENCE, guide)
        self.assertNotIn(DEFERRED_SENTENCE, guide)
        self.assertNotIn('NODE_BODY l2-', guide)
        shown = render_node(tree, 'l1-flag-value-probe')
        command = re.search(r'^check_command:\s*(.+)\s*$', shown, re.M).group(1).strip()
        self.assertEqual(command, tree.nodes['l1-flag-value-probe'].check_command)
        self.assertNotIn(EAGER_SENTENCE, shown)
        self.assertNotIn(DEFERRED_SENTENCE, shown)
        self.assertIn(EAGER_SENTENCE, render_node(tree, 'l2-eager-instantiation'))
        self.assertIn(DEFERRED_SENTENCE, render_node(tree, 'l2-deferred-resolution'))

    def test_same_prompt_follows_the_real_container_probe(self):
        tree = load_tree(CLICK_TREE)
        config = test_config()
        config.update(evolve=False, execution_mode='single', rollouts=1, rollout_workers=1)
        config['progressive_tree'] = {'enabled': True, 'tree': 'skills/progressive/click-parameter-defaults.yaml'}
        skill = Path(tempfile.mkdtemp()) / 'skill'
        skill.mkdir()
        (skill / 'SKILL.md').write_text('SKILL_MD_SHOULD_NOT_LEAK\n', encoding='utf-8', newline='\n')
        runs = []
        for spec in IMAGES:
            solvers = []
            containers = []

            def factory(_config, solvers=solvers):
                model = EvidenceSolver()
                solvers.append(model)
                return model

            def backend_factory(task, folder, backend_config, containers=containers):
                backend = SWEBackend(task, folder, backend_config)
                containers.append(backend.env.container_id)
                return backend

            task = {
                'id': 'click-flag-' + spec['name'], 'benchmark': 'swe', 'prompt': PROBLEM,
                'instance': {
                    'instance_id': 'pallets__click-' + spec['name'],
                    'repo': 'pallets/click',
                    'base_commit': spec['base_commit'],
                    'image': spec['image'],
                },
            }
            folder = Path(tempfile.mkdtemp()) / spec['name']
            with patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')), \
                    patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25')), \
                    patch('rsi.agent.runner.route_skill', side_effect=AssertionError('bm25 route')), \
                    patch('rsi.agent.execution.skill_prompt', side_effect=AssertionError('full skill')):
                report, results, _evidence = run_group(
                    task, folder, skill, config, backend_factory=backend_factory, model_factory=factory)
            self.assertEqual(len(containers), 1)
            inspected = subprocess.run(['docker', 'inspect', containers[0]], capture_output=True, text=True)
            trajectory = read_json(folder / 'rollout-0' / 'trajectory.json')
            self.assertEqual(trajectory['status'], 'Submitted', trajectory.get('error'))
            self.assertIsNone(trajectory['error'])
            runs.append({
                'spec': spec, 'solver': solvers[0], 'trajectory': trajectory, 'results': results,
                'report': report, 'container': containers[0], 'removed': inspected.returncode != 0,
                'folder': folder,
            })
        first, second = runs
        self._assert_same_prefix(first, second)
        receipts = []
        for run in runs:
            receipts.append(self._assert_branch(run, tree))
        print('CLICK_FORK ' + json.dumps(receipts, ensure_ascii=False))
        self.assertEqual(_sha256(OFFICIAL_TREE), OFFICIAL_TREE_SHA256)
        self.assertEqual(_sha256(OFFICIAL_POINTER), OFFICIAL_POINTER_SHA256)

    def _assert_same_prefix(self, first, second):
        left = first['trajectory']['messages']
        right = second['trajectory']['messages']
        left_system = next(message['content'] for message in left if message['role'] == 'system')
        right_system = next(message['content'] for message in right if message['role'] == 'system')
        self.assertEqual(left_system, right_system)
        self.assertNotIn(EAGER_SENTENCE, left_system)
        self.assertNotIn(DEFERRED_SENTENCE, left_system)
        self.assertNotIn('NODE_BODY l2-', left_system)
        self.assertNotIn('SKILL_MD_SHOULD_NOT_LEAK', left_system)
        self.assertEqual(first['solver'].queries[0], second['solver'].queries[0])
        probe_at = self._probe_query(first['solver'])
        self.assertEqual(probe_at, self._probe_query(second['solver']))
        self.assertGreater(probe_at, 0)
        for index in range(probe_at):
            self.assertEqual(first['solver'].queries[index], second['solver'].queries[index])
            self.assertEqual(first['solver'].decisions[index], second['solver'].decisions[index])
            joined = '\n'.join(message.get('content') or '' for message in first['solver'].queries[index])
            self.assertNotIn(EAGER_SENTENCE, joined)
            self.assertNotIn(DEFERRED_SENTENCE, joined)
            self.assertNotIn('NODE_BODY l2-', joined)
        self.assertIn('python -B -c ', first['solver'].decisions[probe_at - 1])
        self.assertNotEqual(first['solver'].queries[probe_at], second['solver'].queries[probe_at])

    def _probe_query(self, solver):
        for index, messages in enumerate(solver.queries):
            text = '\n'.join(message.get('content') or '' for message in messages)
            if re.search(r'(?m)^flag_value_calls=[01]\s*$', text):
                return index
        self.fail('probe output did not enter the solver context')

    def _assert_branch(self, run, tree):
        spec = run['spec']
        trajectory = run['trajectory']
        commands = [event['command'] for event in trajectory['tree_navigation']]
        probe = tree.nodes['l1-flag-value-probe'].check_command
        self.assertEqual(commands[0], 'rsi-tree show')
        self.assertEqual(commands[1], 'rsi-tree expand l1-flag-value-probe')
        self.assertEqual(commands[2], probe)
        self.assertEqual(commands[3], f"rsi-tree expand {spec['leaf']}")
        self.assertEqual(commands[4], SUBMIT)
        probe_event = trajectory['tree_navigation'][2]
        self.assertEqual(probe_event['kind'], 'environment')
        self.assertEqual(probe_event['returncode'], 0)
        self.assertRegex(probe_event['output'], rf'(?m)^flag_value_calls={spec["calls"]}\s*$')
        for event in trajectory['tree_navigation'][:3]:
            self.assertNotIn(spec['sentence'], event.get('output') or '')
            self.assertNotIn(spec['other'], event.get('output') or '')
            self.assertNotIn('NODE_BODY l2-', event.get('output') or '')
        opened = trajectory['tree_navigation'][3]
        self.assertEqual(opened['kind'], 'expand')
        self.assertIn(spec['sentence'], opened['output'])
        self.assertNotIn(spec['other'], opened['output'])
        self.assertIn(spec['sentence'], '\n'.join(
            message.get('content') or '' for message in run['solver'].queries[self._probe_query(run['solver']) + 1]))
        leaf = tree.nodes[spec['leaf']]
        version = content_version(leaf.premise, leaf.operation, leaf.verification)
        self.assertEqual(opened['content_version'], version)
        record = verification_from_navigation(
            trajectory['tree_navigation'], tree, target_leaf_id=spec['leaf'], target_version=version,
            check_id='l1-flag-value-probe', secret_text=spec['sentence'])
        self.assertEqual(record['support']['status'], 'supported')
        self.assertEqual(record['support']['outcome'], spec['observation'])
        self.assertEqual(record['support']['child'], spec['leaf'])
        self.assertTrue(record['opened_naturally'])
        mounted = grounded_mount(tree, run['results'], 0)
        self.assertIsNotNone(mounted['mount'])
        self.assertEqual(mounted['reason'], 'source_observation')
        self.assertEqual(mounted['observation'], spec['observation'])
        self.assertEqual(mounted['previous_child'], spec['leaf'])
        self.assertEqual(mounted['check'], 'l1-flag-value-probe')
        self.assertEqual(trajectory['artifact'], '')
        self.assertEqual((run['folder'] / 'rollout-0' / 'patch.diff').read_text(encoding='utf-8'), '')
        self.assertTrue(run['removed'])
        self.assertFalse((run['folder'] / 'skill-route.json').exists())
        self.assertEqual(run['report']['progressive_tree']['rollouts'][0]['current'], spec['leaf'])
        return {
            'stand_in': ['deterministic_solver'],
            'real': ['run_group', 'execute_one', 'SWEBackend', 'TreeEnvironment', spec['image']],
            'image': spec['image'],
            'base_commit': spec['base_commit'],
            'probe_output': probe_event['output'].strip(),
            'leaf_id': spec['leaf'],
            'leaf_version': version,
            'verification_status': record['support']['status'],
            'verification_outcome': record['support']['outcome'],
            'grounded_mount': mounted['observation'],
            'grounded_reason': mounted['reason'],
            'git_diff_empty': True,
            'container': run['container'],
            'container_removed': True,
        }


CLICK_PROBE = load_tree(CLICK_TREE).nodes['l1-flag-value-probe'].check_command
CLICK_ACTION = 'bind-flag-at-parse'
COUNT_ACTION = 'defer-default-read'
CLICK_BULLET = ('- **Flag binding:** when a callable flag is read early, '
                'run `bind-flag-at-parse` at the parse site.')
COUNT_BULLET = ('- **Default timing:** when a read-only query increases the call count, '
                'run `defer-default-read` at the omitted call.')
CLICK_INVARIANT = 'FLAG_VALUE_STAYS_BOUND_AT_PARSE'
COUNT_INVARIANT = 'DEFAULT_READ_STAYS_AT_THE_OMITTED_CALL'
OTHER_BULLET = ('- **Other binding:** when a different candidate is already accepted, '
                'run `keep-accepted-binding` and do not replace it.')
OTHER_INVARIANT = 'ACCEPTED_BINDING_STAYS_ON_THIS_BRANCH'
LEAKED_TRIGGER = '只读探针的结果不能事先假定。先展开判别检查'


def _leaf_mechanism(mechanism_id, bullet, invariant, trigger=None):
    return Mechanism(
        mechanism_id=mechanism_id,
        source_task_id='unit',
        repo='local',
        category='configuration',
        trigger_conditions=trigger or 'A callable default is read before the call site that should own it.',
        anti_pattern='Reading the callable default before the call site asks for it.',
        invariant_behavior=invariant,
        check='Repeat the same read-only observation and require the early call to stay absent.',
        applicability_boundary='Applies when the observation shows the default was read early.',
        candidate_skill_bullet=bullet,
    )


def _mechanism_payload(bullet, invariant):
    mechanism = _leaf_mechanism('payload', bullet, invariant)
    payload = {
        'category': mechanism.category,
        'trigger_conditions': mechanism.trigger_conditions,
        'anti_pattern': mechanism.anti_pattern,
        'invariant_behavior': mechanism.invariant_behavior,
        'check': mechanism.check,
        'applicability_boundary': mechanism.applicability_boundary,
        'candidate_skill_bullet': mechanism.candidate_skill_bullet,
        'search_hints': ['default', 'flag'],
        'excluded_symbols': ['get_default'],
    }
    return payload


def _navigate(tree, check_id, observations):
    folder = tempfile.mkdtemp()
    session = ProgressiveTreeSession(tree, folder)
    session.execute('rsi-tree show')
    session.execute(f'rsi-tree expand {check_id}')
    for command, output in observations:
        session.note_environment(command, {'returncode': 0, 'output': output})
    return session


def _open_candidate(tree, check_id, leaf_id, observations):
    session = _navigate(tree, check_id, observations)
    opened = session.execute(f'rsi-tree expand {leaf_id}')
    return session, opened


class LoopEnvironment:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        self.owner.commands.append(command)
        if command == CLICK_PROBE:
            completed = subprocess.run(
                shlex.split(command, posix=True), cwd=self.owner.probe_root, capture_output=True,
                text=True, encoding='utf-8', errors='replace')
            output = (completed.stdout or '') + (completed.stderr or '')
            return {'returncode': completed.returncode, 'output': output}
        if command == 'probe-counter':
            seen = self.owner.commands.count('probe-counter')
            return {'returncode': 0, 'output': f'call_count={0 if seen == 1 else 1}\n'}
        if command == 'probe-query':
            return {'returncode': 0, 'output': 'query=ok\n'}
        if command in (CLICK_ACTION, COUNT_ACTION):
            return {'returncode': 0, 'output': 'applied\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class LoopBackend:
    expected_action = CLICK_ACTION

    def __init__(self, task, folder, config):
        self.task, self.folder, self.commands, self.closed = task, Path(folder), [], False
        self.probe_root = Path(tempfile.mkdtemp())
        package = self.probe_root / 'src' / 'click'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text(
            'class Command:\n'
            '    def __init__(self, name):\n'
            '        self.name = name\n'
            'class Context:\n'
            '    def __init__(self, command):\n'
            '        self.command = command\n'
            'class Option:\n'
            '    def __init__(self, opts, flag_value=None, default=None):\n'
            '        self.flag_value = flag_value\n'
            '        self.default = default\n'
            '    def get_default(self, ctx):\n'
            '        if callable(self.flag_value):\n'
            '            return self.flag_value()\n'
            '        return self.default\n',
            encoding='utf-8', newline='\n')
        self.env = LoopEnvironment(self)

    def artifact(self):
        if str(self.task.get('id') or '').startswith('synth-'):
            actions = [item for item in self.commands if item in (CLICK_ACTION, COUNT_ACTION)]
            return actions[-1] if actions else ''
        return 'observed-without-fix'

    def score(self, artifact):
        if str(self.task.get('id') or '').startswith('synth-'):
            return {'success': artifact == self.expected_action, 'checked_behavior': True}
        return {'success': False, 'checked_behavior': True}

    def close(self):
        self.closed = True
        shutil.rmtree(self.probe_root, ignore_errors=True)


class LoopModels:
    def __init__(self, mechanism, action):
        self.mechanism = mechanism
        self.action = action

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
                if self.name == 'solver':
                    return {'content': loop_decide(messages)}
                if self.name == 'error_analyst':
                    raise AssertionError('traditional failure analysis')
                prompt = (messages[0].get('content') if messages else '') or ''
                if prompt.startswith('You are a senior software-engineering Skill Optimizer'):
                    return {'content': json.dumps(owner.mechanism)}
                if prompt.startswith('PROGRESSIVE_VARIANT_REQUEST'):
                    return {'content': json.dumps({
                        'action': owner.action,
                        'prompt': 'Read the check, follow the observation, and apply the opened leaf.',
                        'issue_description': 'The default was read before the call site.',
                    })}
                if self.name == 'success_analyst':
                    return {'content': (
                        '# Success Memory Item 1\n\n## Title\nCaller contracts\n\n'
                        '## Description\nPreserve original state.\n\n## Content\n'
                        'Inspect direct readers and verify raw state independently from resolved output.\n'
                    )}
                value = {'reasoning': 'Retain the verified leaf.', 'edits': [], 'changelog_entries': []}
                return {'content': '```json\n' + json.dumps(value) + '\n```'}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}

        return Client()


def loop_decide(messages):
    """Follow the rendered check. A python probe is copied whole; a counter runs its three steps."""
    outputs = _outputs(messages)
    commands = _commands(messages)
    visible = '\n'.join(outputs)
    render = ''
    for text in reversed(outputs):
        if re.search(r'^node: ', text, re.M):
            render = text
            break
    if re.search(r'^kind: skill\s*$', render, re.M):
        named = re.search(r'`([^`\n]+)`', render)
        if named:
            action = ' '.join(named.group(1).split())
            if action not in commands:
                return _bash(action)
        return _bash(SUBMIT)
    if re.search(r'^kind: check\s*$', render, re.M):
        counter = re.search(r'^counter_command:\s*(\S+)\s*$', render, re.M)
        query = re.search(r'^query_command:\s*(\S+)\s*$', render, re.M)
        if counter and query:
            counted = commands.count(counter.group(1))
            asked = commands.count(query.group(1))
            if counted == 0:
                return _bash(counter.group(1))
            if asked == 0:
                return _bash(query.group(1))
            if counted == 1:
                return _bash(counter.group(1))
            numbers = [int(item) for item in re.findall(r'(?m)^call_count=(\d+)\s*$', visible)]
            increased = re.search(r'^count_increased:\s*(\S+)\s*$', render, re.M)
            unchanged = re.search(r'^count_unchanged:\s*(\S+)\s*$', render, re.M)
            target = None
            if len(numbers) >= 2 and increased and unchanged:
                if numbers[-1] > numbers[-2]:
                    target = increased.group(1)
                elif numbers[-1] == numbers[-2]:
                    target = unchanged.group(1)
            if target and f'rsi-tree expand {target}' not in commands:
                return _bash(f'rsi-tree expand {target}')
            return _bash('rsi-tree back')
        probe = re.search(r'^check_command:\s*(.+)\s*$', render, re.M)
        if probe and probe.group(1).strip() not in commands:
            return _bash(probe.group(1).strip())
        if probe:
            rules = re.findall(r'flag_value_calls=(\d+)\s*->\s*(\S+)', render)
            outcomes = dict(re.findall(r'^outcome:\s*(\S+)\s*->\s*(\S+)\s*$', render, re.M))
            seen = [observation for count, observation in rules
                    if re.search(rf'(?m)^flag_value_calls={count}\s*$', visible)]
            if len(seen) == 1 and seen[0] in outcomes and f'rsi-tree expand {outcomes[seen[0]]}' not in commands:
                return _bash(f'rsi-tree expand {outcomes[seen[0]]}')
        return _bash('rsi-tree back')
    if not re.search(r'^kind: contract\s*$', render, re.M):
        return _bash('rsi-tree show')
    child = re.search(r'^child:\s+(\S+)\s+\|', render, re.M)
    if child and f'rsi-tree expand {child.group(1)}' not in commands:
        return _bash(f'rsi-tree expand {child.group(1)}')
    return _bash('rsi-tree show')


class ObservationAdoptionTests(unittest.TestCase):
    def setUp(self):
        self.preserved = (OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes(), CLICK_TREE.read_bytes())

    def tearDown(self):
        self.assertEqual((OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes(), CLICK_TREE.read_bytes()),
                         self.preserved)

    def test_click_probe_mount_stages_verifies_and_adopts(self):
        tree = load_tree(CLICK_TREE)
        check = tree.nodes['l1-flag-value-probe']
        session = _navigate(tree, check.id, ((check.check_command, 'flag_value_calls=1\n'),))
        found = grounded_mount(tree, [{'rollout': 0, 'tree_navigation': session.events}], 0)
        self.assertEqual(found['reason'], 'source_observation')
        self.assertEqual(found['observation'], 'calls-one')
        self.assertEqual(found['mount'].command, check.check_command)
        mechanism = _leaf_mechanism('flag-binding', CLICK_BULLET, CLICK_INVARIANT)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'candidate-tree.yaml'
            spaced = replace(found['mount'], command=check.check_command.replace(
                'python -B -c', 'python  -B   -c', 1))
            staged = stage_mechanism_tree(tree, mechanism, destination, spaced)
            loaded = load_tree(staged['path'])
            for node_id, node in tree.nodes.items():
                if node_id in (check.id, found['previous_child']):
                    continue
                self.assertEqual(loaded.nodes[node_id], node)
            staged_check = loaded.nodes[check.id]
            self.assertEqual(staged_check.check_command, check.check_command)
            self.assertEqual(staged_check.outcomes[0], ('calls-one', staged['leaf_id'], check.outcomes[0][2]))
            self.assertEqual(staged_check.outcomes[1][1], 'l2-deferred-resolution')
            self.assertNotIn(CLICK_INVARIANT, render_node(loaded, tree.root))
            self.assertNotIn(CLICK_BULLET, render_node(loaded, check.id))
            self.assertIn(CLICK_INVARIANT, render_node(loaded, staged['leaf_id']))
            opened_session, opened = _open_candidate(
                loaded, check.id, staged['leaf_id'], ((spaced.command, 'flag_value_calls=1\n'),))
            self.assertIn(CLICK_INVARIANT, opened['output'])
            record = verification_from_navigation(
                opened_session.events, loaded, target_leaf_id=staged['leaf_id'],
                target_version=staged['version'], check_id=check.id, secret_text=CLICK_INVARIANT,
                operation_entry=CLICK_BULLET)
            self.assertEqual(record['support']['status'], 'supported')
            self.assertEqual(record['support']['outcome'], 'calls-one')
            self.assertEqual(record['support']['child'], staged['leaf_id'])
            self.assertTrue(record['opened_naturally'])
            adopted = adopt_verified_leaf(tree, found, mechanism, {})
            self.assertEqual(adopted['leaf_id'], staged['leaf_id'])
            stored = dump_tree_version(folder, adopted['document'])
            written = load_tree(stored['path'])
            self.assertEqual(written.nodes[check.id].outcomes[0][1], staged['leaf_id'])
            self.assertEqual(written.nodes['l2-deferred-resolution'], tree.nodes['l2-deferred-resolution'])
            self.assertIsNone(adopt_verified_leaf(written, found, mechanism, adopted['accepted_leaves']))
            other = _leaf_mechanism('other-flag-binding', OTHER_BULLET, OTHER_INVARIANT)
            with self.assertRaises(ValueError) as occupied:
                adopt_verified_leaf(written, found, other, adopted['accepted_leaves'])
            self.assertIn('verified leaf occupies this outcome', str(occupied.exception))

    def test_click_rejects_shell_commands_leaks_and_occupied_branches(self):
        tree = load_tree(CLICK_TREE)
        session = _navigate(tree, 'l1-flag-value-probe', ((CLICK_PROBE, 'flag_value_calls=1\n'),))
        found = grounded_mount(tree, [{'rollout': 0, 'tree_navigation': session.events}], 0)
        mechanism = _leaf_mechanism('flag-binding', CLICK_BULLET, CLICK_INVARIANT)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'candidate-tree.yaml'
            for command in ('', '   ', "python -B -c 'print(1)' && rm -rf /tmp/x",
                            "python -B -c 'print(1)' | cat", 'probe-counter; rm -rf /'):
                with self.subTest(command=command):
                    with self.assertRaises(ValueError) as raised:
                        stage_mechanism_tree(tree, mechanism, destination,
                                             replace(found['mount'], command=command))
                    self.assertTrue(destination.parent.exists())
                    self.assertFalse(destination.exists())
                    self.assertTrue('read-only python' in str(raised.exception)
                                    or 'non-empty' in str(raised.exception))
            with self.assertRaises(ValueError) as mismatch:
                stage_mechanism_tree(tree, mechanism, destination,
                                     replace(found['mount'], command='probe-other'))
            self.assertIn('mount command does not match the existing check', str(mismatch.exception))
            leaked = _leaf_mechanism('flag-binding', CLICK_BULLET, CLICK_INVARIANT, trigger=LEAKED_TRIGGER)
            with self.assertRaises(ValueError) as leak:
                stage_mechanism_tree(tree, leaked, destination, found['mount'])
            self.assertIn('parent node exposes candidate text', str(leak.exception))
            with self.assertRaises(ValueError) as protected:
                stage_mechanism_tree(tree, mechanism, CLICK_TREE, found['mount'])
            self.assertIn('official skill tree', str(protected.exception))
            with self.assertRaises(ValueError) as occupied:
                adopt_verified_leaf(tree, found, mechanism, {found['previous_child']: 'kept-version'})
            self.assertIn('verified leaf occupies this outcome', str(occupied.exception))

    def test_counter_mount_stages_verifies_adopts_and_skips_a_repeat(self):
        tree = load_tree(OFFICIAL_TREE)
        check = tree.nodes['l1-call-count-probe']
        observations = (
            ('probe-counter', 'call_count=0\n'),
            ('probe-query', 'query=ok\n'),
            ('probe-counter', 'call_count=1\n'),
        )
        session = _navigate(tree, check.id, observations)
        found = grounded_mount(tree, [{'rollout': 0, 'tree_navigation': session.events}], 0)
        self.assertEqual(found['observation'], 'count_increased')
        self.assertEqual(found['mount'].command, 'probe-counter')
        self.assertEqual(tuple(item.observation for item in found['mount'].outcomes),
                         ('count_increased', 'count_unchanged'))
        mechanism = _leaf_mechanism('count-binding', COUNT_BULLET, COUNT_INVARIANT)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'candidate-tree.yaml'
            staged = stage_mechanism_tree(tree, mechanism, destination,
                                          replace(found['mount'], command='  probe-counter  '))
            loaded = load_tree(staged['path'])
            staged_check = loaded.nodes[check.id]
            self.assertEqual(staged_check.counter_command, 'probe-counter')
            self.assertEqual(staged_check.query_command, 'probe-query')
            self.assertEqual(staged_check.count_increased, staged['leaf_id'])
            self.assertEqual(staged_check.count_unchanged, 'l2-call-site-binding')
            self.assertFalse(staged_check.outcomes)
            self.assertEqual(loaded.nodes['l2-call-site-binding'], tree.nodes['l2-call-site-binding'])
            self.assertEqual(loaded.nodes[tree.root], tree.nodes[tree.root])
            self.assertNotIn(COUNT_INVARIANT, render_node(loaded, check.id))
            opened_session, opened = _open_candidate(loaded, check.id, staged['leaf_id'], observations)
            self.assertIn(COUNT_INVARIANT, opened['output'])
            record = verification_from_navigation(
                opened_session.events, loaded, target_leaf_id=staged['leaf_id'],
                target_version=staged['version'], check_id=check.id, secret_text=COUNT_INVARIANT,
                operation_entry=COUNT_BULLET)
            self.assertEqual(record['support']['status'], 'supported')
            self.assertEqual(record['support']['outcome'], 'count_increased')
            self.assertEqual(record['support']['child'], staged['leaf_id'])
            adopted = adopt_verified_leaf(tree, found, mechanism, {})
            stored = dump_tree_version(folder, adopted['document'])
            written = load_tree(stored['path'])
            self.assertEqual(written.nodes[check.id].count_increased, staged['leaf_id'])
            self.assertEqual(written.nodes[check.id].query_command, 'probe-query')
            self.assertFalse(written.nodes[check.id].outcomes)
            self.assertIsNone(adopt_verified_leaf(written, found, mechanism, adopted['accepted_leaves']))
            other = _leaf_mechanism('other-count-binding', OTHER_BULLET, OTHER_INVARIANT)
            with self.assertRaises(ValueError) as occupied:
                adopt_verified_leaf(written, found, other, adopted['accepted_leaves'])
            self.assertIn('verified leaf occupies this outcome', str(occupied.exception))
            with self.assertRaises(ValueError) as accepted_slot:
                adopt_verified_leaf(tree, found, mechanism, {'l2-eager-evaluation': 'kept-version'})
            self.assertIn('verified leaf occupies this outcome', str(accepted_slot.exception))


class ObservationLearningTests(unittest.TestCase):
    def setUp(self):
        self.preserved = (OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes(), CLICK_TREE.read_bytes())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def tearDown(self):
        self.assertEqual((OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes(), CLICK_TREE.read_bytes()),
                         self.preserved)
        self.assertEqual(_sha256(OFFICIAL_TREE), OFFICIAL_TREE_SHA256)
        self.assertEqual(_sha256(OFFICIAL_POINTER), OFFICIAL_POINTER_SHA256)

    def _config(self, tree):
        config = test_config()
        config['execution_mode'] = 'single'
        config['rollouts'] = 1
        config['rollout_workers'] = 1
        config['evolve'] = True
        config['expansion'] = {'mode': 'off', 'asymmetric': 'A'}
        config['progressive_tree'] = {'enabled': True, 'tree': str(tree)}
        for role, name in (('model', 'solver'), ('judge_model', 'editor'), ('skill_editor_model', 'editor'),
                           ('skill_error_model', 'error_analyst'), ('skill_success_model', 'success_analyst')):
            config[role]['name'] = name
        return config

    def _run(self, tasks, tree, mechanism, action, output):
        LoopBackend.expected_action = action
        with patch('rsi.agent.runner.functional_gate', return_value={'passed': True}), \
                patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')), \
                patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25')), \
                patch('rsi.agent.runner.route_skill', side_effect=AssertionError('bm25 route')), \
                patch('rsi.agent.execution.skill_prompt', side_effect=AssertionError('full skill')):
            return run_experiment(tasks, self._config(tree), output, backend_factory=LoopBackend,
                                  model_factory=LoopModels(mechanism, action))

    def test_click_failure_runs_the_probe_and_writes_the_leaf(self):
        output = Path(self.tmp.name) / 'click-loop'
        self._run([{'id': 'click-probe', 'benchmark': 'swe', 'prompt': 'Confirm the flag default.'}],
                  CLICK_TREE, _mechanism_payload(CLICK_BULLET, CLICK_INVARIANT), CLICK_ACTION, output)
        update = read_json(output / 'click-probe/update.json')
        self.assertEqual(update['tree_decision'], 'leaf_accepted', update.get('tree_evidences'))
        self.assertTrue(update['tree_accepted'])
        self.assertEqual([update['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(update['tree_evidences']['action']['matched'], CLICK_ACTION)
        training = read_json(output / 'click-probe/rollout-0/trajectory.json')
        probe = next(event for event in training['tree_navigation']
                     if event.get('command') == CLICK_PROBE and event.get('kind') == 'environment')
        self.assertEqual(probe['returncode'], 0)
        self.assertEqual(probe['output'].strip(), 'flag_value_calls=1')
        self.assertEqual(update['source_mount']['observation'], 'calls-one')
        self.assertEqual(update['source_mount']['reason'], 'source_observation')
        staged_path = output / 'click-probe/expansion/solve-m0/candidate-tree.yaml'
        staged = load_tree(staged_path)
        leaf_id = update['tree_leaf']['leaf_id']
        self.assertEqual(staged.nodes['l1-flag-value-probe'].outcomes[0][1], leaf_id)
        self.assertIn(CLICK_INVARIANT, staged.nodes[leaf_id].operation)
        variant = read_json(output / 'click-probe/expansion/solve-m0/rollout-0/trajectory.json')
        variant_probe = next(event for event in variant['tree_navigation']
                             if event.get('command') == CLICK_PROBE and event.get('kind') == 'environment')
        self.assertEqual(variant_probe['output'].strip(), 'flag_value_calls=1')
        verification = read_json(output / 'click-probe/expansion/solve-m0/progressive-verification.json')
        self.assertEqual(verification['support']['status'], 'supported')
        self.assertTrue(verification['opened_naturally'])
        written = load_tree(output / 'trees/versions' / f"{update['after_tree_version']}.yaml")
        self.assertEqual(written.nodes['l1-flag-value-probe'].outcomes[0][1], leaf_id)
        self.assertEqual(written.nodes['l2-deferred-resolution'].operation,
                         load_tree(CLICK_TREE).nodes['l2-deferred-resolution'].operation)
        self.assertNotEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertEqual(read_json(output / 'trees/current.json')['version'], update['after_tree_version'])
        print('CLICK_LEARNING ' + json.dumps({
            'decision': update['tree_decision'],
            'probe_output': probe['output'].strip(),
            'leaf_id': leaf_id,
            'leaf_version': update['tree_leaf']['version'],
            'observation': update['source_mount']['observation'],
            'verification': verification['support']['status'],
            'action': update['tree_evidences']['action']['matched'],
            'tests': update['tree_evidences']['tests']['status'],
            'after_tree_version': update['after_tree_version'],
        }, ensure_ascii=False))

    def test_counter_failure_writes_a_leaf_the_next_task_loads(self):
        output = Path(self.tmp.name) / 'count-loop'
        tasks = [{'id': 'count-probe', 'benchmark': 'swe', 'prompt': 'Compare the call count.'},
                 {'id': 'count-next', 'benchmark': 'swe', 'prompt': 'Compare the call count.'}]
        self._run(tasks, OFFICIAL_TREE, _mechanism_payload(COUNT_BULLET, COUNT_INVARIANT), COUNT_ACTION, output)
        first = read_json(output / 'count-probe/update.json')
        second = read_json(output / 'count-next/update.json')
        self.assertEqual(first['tree_decision'], 'leaf_accepted', first.get('tree_evidences'))
        self.assertEqual([first['tree_evidences'][name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(first['source_mount']['observation'], 'count_increased')
        leaf_id = first['tree_leaf']['leaf_id']
        written = load_tree(output / 'trees/versions' / f"{first['after_tree_version']}.yaml")
        check = written.nodes['l1-call-count-probe']
        self.assertEqual(check.count_increased, leaf_id)
        self.assertEqual(check.count_unchanged, 'l2-call-site-binding')
        self.assertEqual(check.counter_command, 'probe-counter')
        self.assertEqual(check.query_command, 'probe-query')
        self.assertFalse(check.outcomes)
        staged = load_tree(output / 'count-probe/expansion/solve-m0/candidate-tree.yaml')
        self.assertEqual(staged.nodes['l1-call-count-probe'].count_increased, leaf_id)
        verification = read_json(output / 'count-probe/expansion/solve-m0/progressive-verification.json')
        self.assertEqual(verification['support']['status'], 'supported')
        self.assertEqual(verification['support']['outcome'], 'count_increased')
        training = read_json(output / 'count-probe/rollout-0/trajectory.json')['tree_navigation']
        counters = [event.get('output', '').strip() for event in training
                    if event.get('command') == 'probe-counter' and event.get('kind') == 'environment']
        self.assertEqual(counters, ['call_count=0', 'call_count=1'])
        self.assertEqual(second['before_tree_version'], first['after_tree_version'])
        self.assertEqual(second['after_tree_version'], second['before_tree_version'])
        self.assertEqual(second['tree_decision'], 'mount_conflicts_with_verified_leaf')
        nxt = read_json(output / 'count-next/rollout-0/trajectory.json')['tree_navigation']
        self.assertTrue(any(event.get('kind') == 'expand' and event.get('node_after') == leaf_id
                            and event.get('content_version') == first['tree_leaf']['version'] for event in nxt))
        self.assertTrue(any(event.get('command') == COUNT_ACTION and event.get('returncode') == 0 for event in nxt))
        self.assertEqual(read_json(output / 'trees/current.json')['version'], first['after_tree_version'])
        self.assertEqual(_sha256(OFFICIAL_TREE), OFFICIAL_TREE_SHA256)
        print('COUNT_LEARNING ' + json.dumps({
            'decision': first['tree_decision'],
            'observation': first['source_mount']['observation'],
            'leaf_id': leaf_id,
            'leaf_version': first['tree_leaf']['version'],
            'verification': verification['support']['status'],
            'next_before_tree_version': second['before_tree_version'],
            'next_decision': second['tree_decision'],
            'next_loaded_leaf': leaf_id,
        }, ensure_ascii=False))
