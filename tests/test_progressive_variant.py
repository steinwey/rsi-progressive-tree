import copy
import hashlib
import json
import re
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from progressive_mounts import CONFIG_COMMAND, exception_mount, config_mount
from rsi import ROOT
from rsi.core.common import read_json
from rsi.expansion.mechanism import Mechanism
from rsi.expansion.pipeline import run_task_expansion, solve_synth_variant
from rsi.skills.progressive_tree import (
    ProgressiveTreeSession, candidate_leaf_id, candidate_texts, content_version, leaf_version_from_render,
    load_tree, official_tree_identity, render_node, stage_mechanism_tree, validate_tree,
    verification_from_navigation,
)
from test_core_baseline import test_config

OFFICIAL_TREE = ROOT / 'skills/progressive/parameter-defaults.yaml'
OFFICIAL_POINTER = ROOT / 'skills/progressive/current.json'
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
PROMPT = (
    '一个对外报告的异常可能丢掉原始消息，也可能保留已经存在的消息。'
    '请从技能树的当前根节点开始，找到读取原始异常消息的检查，执行它给出的命令，'
    '再根据环境返回的观察展开对应子节点。'
    '不要在读到观察之前决定打开哪一个叶子。'
    '确认叶子之后提交：echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
)
SECRET_A = 'VERSION_A_KEEP_EMPTY_ORIGIN'
SECRET_B = 'VERSION_B_REVISED_EMPTY_ORIGIN'
BULLET_A = ('- **Empty origin:** when the original exception message is empty, '
            'keep that empty message visible to the caller.')
BULLET_B = ('- **Empty origin revised:** when the original exception message is empty, '
            'surface the empty message instead of a replacement.')


def official_bytes():
    return OFFICIAL_TREE.read_bytes(), OFFICIAL_POINTER.read_bytes()


def make_mechanism(invariant, bullet):
    return Mechanism(
        mechanism_id='empty-original-message',
        source_task_id='fixed-v',
        repo='example',
        category='exception-reporting',
        trigger_conditions='The caught exception originally has an empty message and a later report replaces it.',
        anti_pattern='Replacing an empty original exception message with newly written text.',
        invariant_behavior=invariant,
        check='Read the original exception message again and confirm the reported text still matches it.',
        applicability_boundary='Applies only when the original exception message text is empty.',
        candidate_skill_bullet=bullet,
    )


def _bash(command):
    return f'```bash\n{command}\n```'


def _render_and_commands(messages):
    assistant = '\n'.join(message.get('content') or '' for message in messages if message.get('role') == 'assistant')
    commands = re.findall(r'```bash\n(.*?)\n```', assistant, re.S)
    render = ''
    for message in reversed(messages):
        content = message.get('content') or ''
        if re.search(r'^node: ', content, re.M):
            render = content
            break
    return render, commands


def _outcome_map(render):
    return dict(re.findall(r'^outcome:\s*(\S+)\s*->\s*(\S+)\s*$', render, re.M))


def decide(messages, policy='follow'):
    """Read the opened node and the environment output, then choose the next command."""
    render, commands = _render_and_commands(messages)
    kind_skill = re.search(r'^kind: skill\s*$', render, re.M)
    kind_check = re.search(r'^kind: check\s*$', render, re.M)
    kind_contract = re.search(r'^kind: contract\s*$', render, re.M)
    if policy == 'config':
        return _decide_config(render, commands, messages, kind_skill, kind_check, kind_contract)
    if kind_skill:
        if policy == 'recheck' and 'rsi-tree back' not in commands:
            return _bash('rsi-tree back')
        return _bash(SUBMIT)
    if kind_check:
        command = re.search(r'^check_command:\s*(\S+)\s*$', render, re.M).group(1)
        outcomes = _outcome_map(render)
        if policy == 'force_candidate':
            if command not in commands:
                return _bash(command)
            return _bash(f"rsi-tree expand {outcomes['message_empty']}")
        probes = commands.count(command)
        if command not in commands or (policy == 'recheck' and 'rsi-tree back' in commands and probes == 1):
            return _bash(command)
        observation = ''
        for message in reversed(messages):
            content = message.get('content') or ''
            if 'exception_message=' in content:
                observation = content
                break
        found = re.search(r'exception_message=([^\n<]*)', observation)
        if found is None:
            return _bash('rsi-tree show')
        if found.group(1).strip() == '':
            label = re.search(r'右侧为空 -> (\S+)', render).group(1)
        else:
            label = re.search(r'右侧有文本 -> (\S+)', render).group(1)
        return _bash(f'rsi-tree expand {outcomes[label]}')
    if not kind_contract:
        return _bash('rsi-tree show')
    if policy == 'recheck' and 'rsi-tree back' in commands and any(command == SUBMIT for command in commands):
        return _bash(SUBMIT)
    for line in render.splitlines():
        match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
        if match and '原始异常消息是否为空' in match.group(2):
            return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def _decide_config(render, commands, messages, kind_skill, kind_check, kind_contract):
    if kind_skill:
        return _bash(SUBMIT)
    if kind_check:
        command = re.search(r'^check_command:\s*(\S+)\s*$', render, re.M).group(1)
        if commands.count(command) <= commands.count('rsi-tree back'):
            return _bash(command)
        observation = ''
        for message in reversed(messages):
            content = message.get('content') or ''
            if 'config_priority=' in content:
                observation = content
                break
        outcomes = _outcome_map(render)
        for token, label in re.findall(r'(?m)^\s*(\S+) -> (\S+)\s*$', render):
            if token in observation and label in outcomes:
                return _bash(f'rsi-tree expand {outcomes[label]}')
        return _bash('rsi-tree back')
    if not kind_contract:
        return _bash('rsi-tree show')
    if 'rsi-tree back' in commands:
        return _bash(SUBMIT)
    for line in render.splitlines():
        match = re.match(r'child:\s+(\S+)\s+\|\s+(.*)$', line.strip())
        if match and '配置优先级' in match.group(2):
            return _bash(f'rsi-tree expand {match.group(1)}')
    return _bash('rsi-tree show')


def legacy_same_command_opened(events, check_command, secret, target_id, target_version):
    """The stage-2A rule: one earlier command of the same name counted as support."""
    target_at = next(index for index, event in enumerate(events)
                     if event.get('kind') == 'expand' and event.get('returncode') == 0
                     and event.get('node_after') == target_id)
    output = events[target_at].get('output') or ''
    early = any(secret in (event.get('output') or '') for event in events[:target_at])
    try:
        version = leaf_version_from_render(output)
    except ValueError:
        version = None
    checked = any(event.get('kind') == 'environment' and event.get('command') == check_command
                  for event in events[:target_at])
    return bool(secret in output and not early and checked and version == target_version)


class ObservationSolver:
    def __init__(self, policy='follow'):
        self.policy = policy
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
        decision = decide(messages, self.policy)
        self.decisions.append(decision)
        return {'content': decision}

    def stats(self):
        return {'calls': self.n_calls, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}


class MessageEnvironment:
    def __init__(self, mode):
        self.mode = mode
        self.calls = 0

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        if command == 'probe-exception':
            self.calls += 1
            if self.mode == 'failed':
                return {'returncode': 2, 'output': 'exception_message=\n'}
            if self.mode == 'recheck':
                if self.calls == 1:
                    return {'returncode': 0, 'output': 'exception_message=ValueError: name already set\n'}
                return {'returncode': 0, 'output': 'exception_message=\n'}
            if self.mode == 'empty':
                return {'returncode': 0, 'output': 'exception_message=\n'}
            return {'returncode': 0, 'output': 'exception_message=ValueError: name already set\n'}
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}


class MessageBackend:
    def __init__(self, mode):
        self.env = MessageEnvironment(mode)

    def artifact(self):
        return ''

    def score(self, artifact):
        return {'success': True}

    def close(self):
        return None


def command_log(folder):
    rows = []
    index = folder / 'commands' / 'index.jsonl'
    for line in index.read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        output = ''
        if record.get('output'):
            output = (folder / 'commands' / record['output']['path']).read_text(encoding='utf-8')
        rows.append({'command': record['command'], 'returncode': record['returncode'], 'output': output})
    return rows


def joined(messages):
    return '\n'.join(message.get('content') or '' for message in messages)


@contextmanager
def bm25_blocked():
    def boom(*args, **kwargs):
        raise AssertionError('bm25')

    with patch('rsi.skills.routing.retrieve_bm25', side_effect=boom), \
            patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=boom), \
            patch('rsi.expansion.pipeline.experience_route_task', side_effect=boom), \
            patch('rsi.agent.runner.route_skill', side_effect=boom), \
            patch('rsi.agent.execution.skill_prompt', side_effect=boom):
        yield


class ProgressiveVariantTests(unittest.TestCase):
    def setUp(self):
        self.preserved = official_bytes()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.variant = {'id': 'fixed-v', 'benchmark': 'swe', 'prompt': PROMPT,
                        'instance': {'problem_statement': 'original exception message', 'repo': 'example'}}

    def tearDown(self):
        self.assertEqual(official_bytes(), self.preserved)

    def config(self):
        config = test_config()
        config.update(evolve=False, execution_mode='single', rollouts=1, rollout_workers=1)
        config['progressive_tree'] = {'enabled': True, 'tree': 'skills/progressive/parameter-defaults.yaml'}
        config['skill_routing']['enabled'] = True
        config['repository_skill']['enabled'] = True
        return config

    def skill(self, folder, *secrets):
        path = Path(folder) / 'candidate-skill'
        path.mkdir(parents=True)
        (path / 'SKILL.md').write_text(
            'Generic repair notes for the solver install.\n' + '\n'.join(secrets) + '\n',
            encoding='utf-8', newline='\n')
        return path

    def solve(self, mode, mechanism, name, policy='follow', mount=None):
        folder = Path(self.tmp.name) / name
        solvers = []
        mount = exception_mount() if mount is None else mount

        def factory(_model):
            model = ObservationSolver(policy)
            solvers.append(model)
            return model

        def backend_factory(task, rollout, config, mode=mode):
            return MessageBackend(mode)

        def grade_fn(variant, patch, grade_dir):
            return {'resolved': True, 'test_output': 'offline-pass'}

        config = self.config()
        with bm25_blocked():
            outcome = solve_synth_variant(
                self.variant, None, {}, self.skill(folder, mechanism.invariant_behavior,
                                                   mechanism.candidate_skill_bullet, mechanism.check),
                config, folder, mechanism=mechanism, mount=mount, model_factory=factory,
                backend_factory=backend_factory, grade_fn=grade_fn,
            )
        self.assertTrue(config['skill_routing']['enabled'])
        self.assertTrue(config['repository_skill']['enabled'])
        self.assertEqual(config['progressive_tree']['tree'], 'skills/progressive/parameter-defaults.yaml')
        self.assertEqual(len(solvers), 1)
        self.assertEqual(outcome['status'], 'Submitted', (outcome.get('trajectory') or {}).get('error'))
        self.assertFalse(outcome['skipped_solver'])
        self.assertIsNotNone(outcome['trajectory'])
        return folder, solvers[0], outcome

    def test_observation_check_is_separate_from_the_counter_probe(self):
        official = load_tree(OFFICIAL_TREE)
        shown = render_node(official, 'l1-call-count-probe')
        self.assertIn('counter_command: probe-counter\n', shown)
        self.assertIn('count_increased: l2-eager-evaluation\n', shown)
        self.assertNotIn('check_command:', shown)
        self.assertNotIn('outcome:', shown)
        tree = validate_tree({'schema': 1, 'id': 'sample-check', 'root': 'l0-root', 'nodes': {
            'l0-root': {'level': 0, 'kind': 'contract', 'title': '契约', 'summary': '先做检查。',
                        'body': '先展开检查。', 'children': ['l1-check']},
            'l1-check': {'level': 1, 'kind': 'check', 'title': '读取原始异常消息是否为空',
                         'summary': '按观察选择子节点。', 'body': 'NODE_BODY l1-check\n右侧为空 -> message_empty',
                         'check_command': 'probe-exception',
                         'outcomes': [{'observation': 'message_empty', 'child': 'l2-empty', 'match': r'(?m)^exception_message=\s*$'},
                                      {'observation': 'message_present', 'child': 'l2-present', 'match': r'(?m)^exception_message=\S'}],
                         'children': ['l2-empty', 'l2-present']},
            'l2-empty': {'level': 2, 'kind': 'skill', 'title': '空消息', 'summary': '空消息叶子。',
                         'premise': '消息为空。', 'operation': 'KEEP_EMPTY_SAMPLE', 'verification': '再读一次。'},
            'l2-present': {'level': 2, 'kind': 'skill', 'title': '已有消息', 'summary': '已有消息叶子。',
                           'premise': '消息已有文本。', 'operation': 'KEEP_PRESENT_SAMPLE', 'verification': '再读一次。'},
        }})
        rendered = render_node(tree, 'l1-check')
        self.assertIn('check_command: probe-exception\n', rendered)
        self.assertIn('outcome: message_empty -> l2-empty\n', rendered)
        self.assertIn('outcome: message_present -> l2-present\n', rendered)
        self.assertNotIn('counter_command:', rendered)
        self.assertNotIn('KEEP_EMPTY_SAMPLE', rendered)
        with self.assertRaises(ValueError):
            validate_tree({'schema': 1, 'id': 'sample-check', 'root': 'l0-root', 'nodes': {
                'l0-root': {'level': 0, 'kind': 'contract', 'title': '契约', 'summary': '先做检查。',
                            'body': '先展开检查。', 'children': ['l1-check']},
                'l1-check': {'level': 1, 'kind': 'check', 'title': '检查', 'summary': '检查。',
                             'body': '两种字段都写会失败。', 'children': ['l2-empty', 'l2-present'],
                             'check_command': 'probe-exception',
                             'counter_command': 'probe-counter', 'query_command': 'probe-query',
                             'count_increased': 'l2-empty', 'count_unchanged': 'l2-present',
                             'outcomes': [{'observation': 'message_empty', 'child': 'l2-empty'},
                                          {'observation': 'message_present', 'child': 'l2-present'}]},
                'l2-empty': {'level': 2, 'kind': 'skill', 'title': '空消息', 'summary': '空消息叶子。',
                             'premise': '消息为空。', 'operation': 'KEEP_EMPTY_SAMPLE', 'verification': '再读一次。'},
                'l2-present': {'level': 2, 'kind': 'skill', 'title': '已有消息', 'summary': '已有消息叶子。',
                               'premise': '消息已有文本。', 'operation': 'KEEP_PRESENT_SAMPLE', 'verification': '再读一次。'},
            }})

    def test_staged_parent_keeps_the_candidate_body_on_the_leaf(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        destination = Path(self.tmp.name) / 'staged.yaml'
        staged = stage_mechanism_tree(load_tree(OFFICIAL_TREE), mechanism, destination, exception_mount())
        tree = load_tree(destination)
        self.assertEqual(staged['leaf_id'], candidate_leaf_id(mechanism.mechanism_id))
        self.assertEqual(staged['version'], content_version(*candidate_texts(mechanism)))
        parent = render_node(tree, 'l1-original-exception')
        self.assertNotIn(SECRET_A, parent)
        self.assertNotIn(BULLET_A, parent)
        self.assertIn('outcome: message_empty -> ' + staged['leaf_id'], parent)
        self.assertIn('outcome: message_present -> l2-existing-exception-message', parent)
        self.assertNotIn(SECRET_A, initial_text(tree))
        leaf = render_node(tree, staged['leaf_id'])
        self.assertIn(SECRET_A, leaf)
        self.assertIn(BULLET_A, leaf)
        self.assertEqual(official_bytes(), self.preserved)

    def test_empty_message_opens_m0_and_present_message_does_not(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        empty_dir, empty_solver, empty = self.solve('empty', mechanism, 'empty')
        present_dir, present_solver, present = self.solve('present', mechanism, 'present')
        empty_trajectory = empty['trajectory']
        present_trajectory = present['trajectory']
        empty_system = next(message['content'] for message in empty_trajectory['messages'] if message['role'] == 'system')
        present_system = next(message['content'] for message in present_trajectory['messages'] if message['role'] == 'system')
        self.assertEqual(empty_system, present_system)
        self.assertEqual(empty_solver.queries[0], present_solver.queries[0])
        self.assertEqual(empty_solver.queries[1], present_solver.queries[1])
        self.assertEqual(empty_solver.queries[2], present_solver.queries[2])
        self.assertEqual(empty_solver.decisions[:3], present_solver.decisions[:3])
        self.assertNotEqual(empty_solver.queries[3], present_solver.queries[3])
        self.assertNotEqual(empty_solver.decisions[3], present_solver.decisions[3])
        leaf_id = candidate_leaf_id(mechanism.mechanism_id)
        for solver in (empty_solver, present_solver):
            early = '\n'.join(joined(query) for query in solver.queries[:4])
            self.assertNotIn(SECRET_A, early)
            self.assertNotIn(BULLET_A, early)
            self.assertNotIn(leaf_id, joined(solver.queries[0]))
            self.assertNotIn(leaf_id, joined(solver.queries[1]))
        self.assertIn(SECRET_A, joined(empty_solver.queries[4]))
        self.assertIn(BULLET_A, joined(empty_solver.queries[4]))
        self.assertNotIn(SECRET_A, joined(present_solver.queries[4]))
        self.assertNotIn(BULLET_A, '\n'.join(joined(query) for query in present_solver.queries))
        empty_rows = command_log(empty_dir / 'rollout-0')
        present_rows = command_log(present_dir / 'rollout-0')
        self.assertEqual([row['command'] for row in empty_rows[:3]],
                         [row['command'] for row in present_rows[:3]])
        self.assertEqual([row['command'] for row in empty_rows], [
            'rsi-tree show', 'rsi-tree expand l1-original-exception', 'probe-exception',
            f'rsi-tree expand {leaf_id}', SUBMIT,
        ])
        l1 = next(event for event in empty_trajectory['tree_navigation']
                  if event['command'] == 'rsi-tree expand l1-original-exception')
        outcomes = dict(re.findall(r'^outcome: (\S+) -> (\S+)$', l1['output'], re.M))
        self.assertEqual(outcomes['message_empty'], leaf_id)
        self.assertNotEqual(outcomes['message_present'], leaf_id)
        show = empty_rows[0]['output']
        self.assertLess(show.find('l1-call-count-probe'), show.find('l1-original-exception'))
        self.assertNotIn(SECRET_A, show)
        self.assertNotIn(SECRET_A, empty_rows[1]['output'])
        self.assertEqual(empty_rows[2]['output'], 'exception_message=\n')
        self.assertIn(SECRET_A, empty_rows[3]['output'])
        self.assertEqual(present_rows[2]['output'], 'exception_message=ValueError: name already set\n')
        self.assertEqual(present_rows[3]['command'], f"rsi-tree expand {outcomes['message_present']}")
        self.assertNotIn(SECRET_A, '\n'.join(row['output'] for row in present_rows))
        self.assertNotIn(f'rsi-tree expand {leaf_id}', '\n'.join(row['command'] for row in present_rows))
        self.assert_record(empty_dir, empty, mechanism, opened=True, observation='exception_message=\n')
        self.assert_record(present_dir, present, mechanism, opened=False,
                           observation='exception_message=ValueError: name already set\n')
        self.assertTrue(present['verification']['score_resolved'])
        self.assertFalse(present['verification']['leaf_read'])
        for folder in (empty_dir, present_dir):
            public = (folder / 'public-skill' / 'SKILL.md').read_text(encoding='utf-8')
            source = (folder / 'candidate-skill' / 'SKILL.md').read_text(encoding='utf-8')
            self.assertIn(SECRET_A, source)
            self.assertNotIn(SECRET_A, public)
            self.assertNotIn(BULLET_A, public)

    def test_two_candidate_versions_keep_separate_records(self):
        first = make_mechanism(SECRET_A, BULLET_A)
        second = make_mechanism(SECRET_B, BULLET_B)
        self.assertEqual(candidate_leaf_id(first.mechanism_id), candidate_leaf_id(second.mechanism_id))
        self.assertNotEqual(content_version(*candidate_texts(first)), content_version(*candidate_texts(second)))
        first_dir, _, first_outcome = self.solve('empty', first, 'version-a')
        second_dir, _, second_outcome = self.solve('empty', second, 'version-b')
        first_record = first_outcome['verification']
        second_record = second_outcome['verification']
        self.assertEqual(first_record['target_leaf_id'], second_record['target_leaf_id'])
        self.assertNotEqual(first_record['target_version'], second_record['target_version'])
        self.assertEqual(first_record['target_version'], content_version(*candidate_texts(first)))
        self.assertEqual(second_record['target_version'], content_version(*candidate_texts(second)))
        self.assertEqual(first_record['opened_version'], first_record['target_version'])
        self.assertEqual(second_record['opened_version'], second_record['target_version'])
        self.assertTrue(first_record['opened_naturally'])
        self.assertTrue(second_record['opened_naturally'])
        first_blob = (first_dir / 'rollout-0' / 'trajectory.json').read_text(encoding='utf-8')
        second_blob = (second_dir / 'rollout-0' / 'trajectory.json').read_text(encoding='utf-8')
        self.assertIn(SECRET_A, first_blob)
        self.assertNotIn(SECRET_B, first_blob)
        self.assertIn(SECRET_B, second_blob)
        self.assertNotIn(SECRET_A, second_blob)
        first_record_text = (first_dir / 'progressive-verification.json').read_text(encoding='utf-8')
        second_record_text = (second_dir / 'progressive-verification.json').read_text(encoding='utf-8')
        self.assertIn(first_record['target_version'], first_record_text)
        self.assertNotIn(second_record['target_version'], first_record_text)
        self.assertIn(second_record['target_version'], second_record_text)
        self.assertNotIn(first_record['target_version'], second_record_text)
        identity = official_tree_identity()
        self.assertEqual(hashlib.sha256(OFFICIAL_TREE.read_bytes()).hexdigest(), identity['version'])
        self.assertEqual(first_record['official_version'], identity['version'])
        self.assertEqual(second_record['official_version'], identity['version'])
        self.assertNotEqual((first_dir / 'candidate-tree.yaml').resolve(), identity['path'])
        self.assertNotEqual((second_dir / 'candidate-tree.yaml').resolve(), identity['path'])

    def test_failed_check_can_be_read_without_observation_support(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        folder, _solver, outcome = self.solve('failed', mechanism, 'failed-check', policy='force_candidate')
        record = outcome['verification']
        events = outcome['trajectory']['tree_navigation']
        leaf_id = candidate_leaf_id(mechanism.mechanism_id)
        self.assertTrue(legacy_same_command_opened(
            events, 'probe-exception', SECRET_A, leaf_id, record['target_version']))
        self.assertTrue(record['leaf_read'])
        self.assertFalse(record['opened_naturally'])
        self.assertEqual(record['support']['status'], 'unsupported')
        self.assertEqual(record['support']['reason'], 'check_failed')
        self.assertEqual(record['opened_leaf_id'], leaf_id)
        self.assertEqual(record['opened_version'], record['target_version'])
        failed = next(event for event in events if event.get('command') == 'probe-exception')
        self.assertEqual(failed['returncode'], 2)
        self.assertEqual(record['support']['sequence'], failed['sequence'])
        self.assertEqual(record['solve_status'], 'Submitted')
        self.assertTrue(record['score_resolved'])
        self.assertIn(SECRET_A, (folder / 'rollout-0' / 'trajectory.json').read_text(encoding='utf-8'))

    def test_observation_for_the_sibling_does_not_support_opening_the_target(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        _folder, _solver, outcome = self.solve('present', mechanism, 'wrong-leaf', policy='force_candidate')
        record = outcome['verification']
        leaf_id = candidate_leaf_id(mechanism.mechanism_id)
        self.assertTrue(record['leaf_read'])
        self.assertFalse(record['opened_naturally'])
        self.assertEqual(record['support']['status'], 'unsupported')
        self.assertEqual(record['support']['reason'], 'observation_points_elsewhere')
        self.assertEqual(record['support']['outcome'], 'message_present')
        self.assertNotEqual(record['support']['child'], leaf_id)
        self.assertEqual(record['opened_leaf_id'], leaf_id)
        self.assertEqual(record['opened_version'], record['target_version'])
        self.assertTrue(record['score_resolved'])

    def test_backtrack_and_recheck_uses_the_observation_for_that_open(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        _folder, solver, outcome = self.solve('recheck', mechanism, 'recheck', policy='recheck')
        record = outcome['verification']
        events = outcome['trajectory']['tree_navigation']
        probes = [event for event in events if event.get('command') == 'probe-exception']
        self.assertEqual(len(probes), 2)
        self.assertIn('exception_message=ValueError: name already set', probes[0]['output'])
        self.assertEqual(probes[1]['output'], 'exception_message=\n')
        self.assertLess(probes[0]['sequence'], probes[1]['sequence'])
        self.assertEqual(record['support']['sequence'], probes[1]['sequence'])
        self.assertNotEqual(record['support']['sequence'], probes[0]['sequence'])
        self.assertEqual(record['support']['status'], 'supported')
        self.assertEqual(record['support']['outcome'], 'message_empty')
        self.assertTrue(record['leaf_read'])
        self.assertTrue(record['opened_naturally'])
        self.assertEqual(record['support']['child'], record['target_leaf_id'])
        opens = record['leaf_opens']
        self.assertEqual(opens[0]['leaf_id'], 'l2-existing-exception-message')
        self.assertEqual(opens[-1]['leaf_id'], record['target_leaf_id'])
        self.assertLess(opens[0]['sequence'], record['support']['sequence'])
        self.assertIn('rsi-tree back', '\n'.join(solver.decisions))

    def test_same_command_on_another_node_does_not_support_the_open(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        destination = Path(self.tmp.name) / 'unrelated.yaml'
        staged = stage_mechanism_tree(load_tree(OFFICIAL_TREE), mechanism, destination, exception_mount())
        tree = load_tree(destination)
        session = ProgressiveTreeSession(tree, Path(self.tmp.name) / 'unrelated-session')
        session.execute('rsi-tree expand l1-original-exception')
        session.execute('rsi-tree back')
        session.note_environment('probe-exception', {'returncode': 0, 'output': 'exception_message=\n'})
        session.execute('rsi-tree expand l1-original-exception')
        opened = session.execute(f"rsi-tree expand {staged['leaf_id']}")
        self.assertIn(SECRET_A, opened['output'])
        record = verification_from_navigation(
            session.events, tree, target_leaf_id=staged['leaf_id'], target_version=staged['version'],
            check_id=staged['check_id'], secret_text=SECRET_A)
        self.assertTrue(record['leaf_read'])
        self.assertFalse(record['opened_naturally'])
        self.assertEqual(record['support']['reason'], 'no_check_on_this_visit')

    def test_config_priority_uses_a_real_readonly_check_and_can_be_unknown(self):
        mechanism = Mechanism(
            mechanism_id='config-file-priority',
            source_task_id='fixed-config',
            repo='example',
            category='configuration',
            trigger_conditions='A repository config file and the environment both supply a priority value.',
            anti_pattern='Letting an environment override replace an explicit file priority.',
            invariant_behavior='VERSION_CONFIG_FILE_WINS_OVER_ENV',
            check='Read the config file again and confirm its priority value is the one that was applied.',
            applicability_boundary='Applies when the config file explicitly sets priority to file.',
            candidate_skill_bullet=('- **File priority:** when the repository config sets priority to file, '
                                     'read that file before environment overrides.'),
        )
        repo = Path(self.tmp.name) / 'config-repo'
        repo.mkdir()
        script = repo / f'{CONFIG_COMMAND}.cmd'
        script.write_text(
            '@echo off\r\n'
            'if not exist config.ini (\r\n'
            '  echo config_priority=unknown\r\n'
            '  exit /b 0\r\n'
            ')\r\n'
            'findstr /B /C:"priority=file" config.ini >nul\r\n'
            'if %errorlevel%==0 (\r\n'
            '  echo config_priority=file\r\n'
            '  exit /b 0\r\n'
            ')\r\n'
            'findstr /B /C:"priority=env" config.ini >nul\r\n'
            'if %errorlevel%==0 (\r\n'
            '  echo config_priority=env\r\n'
            '  exit /b 0\r\n'
            ')\r\n'
            'echo config_priority=unknown\r\n'
            'exit /b 0\r\n',
            encoding='ascii')
        (repo / 'config.ini').write_text('priority=file\n', encoding='ascii')
        direct = subprocess.run(CONFIG_COMMAND, shell=True, cwd=repo, capture_output=True, text=True)
        self.assertEqual(direct.returncode, 0)
        self.assertIn('config_priority=file', direct.stdout)

        class ScriptEnvironment:
            def __init__(self, root):
                self.root = root

            def get_template_vars(self):
                return {}

            def execute(self, command, cwd=''):
                if command == CONFIG_COMMAND:
                    completed = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True)
                    return {'returncode': completed.returncode,
                            'output': (completed.stdout or '') + (completed.stderr or '')}
                if SUBMIT in command:
                    return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
                return {'returncode': 0, 'output': ''}

        class ScriptBackend:
            def __init__(self, root):
                self.env = ScriptEnvironment(root)

            def artifact(self):
                return ''

            def close(self):
                return None

        folder = Path(self.tmp.name) / 'config-file'
        solvers = []

        def factory(_model):
            model = ObservationSolver('config')
            solvers.append(model)
            return model

        def grade_fn(variant, patch, grade_dir):
            return {'resolved': True, 'test_output': 'offline-pass'}

        config = self.config()
        with bm25_blocked():
            outcome = solve_synth_variant(
                self.variant, None, {}, self.skill(folder, mechanism.invariant_behavior),
                config, folder, mechanism=mechanism, mount=config_mount(),
                model_factory=factory, backend_factory=lambda task, rollout, cfg: ScriptBackend(repo),
                grade_fn=grade_fn,
            )
        record = outcome['verification']
        self.assertEqual(outcome['status'], 'Submitted', (outcome.get('trajectory') or {}).get('error'))
        self.assertTrue(record['leaf_read'])
        self.assertTrue(record['opened_naturally'])
        self.assertEqual(record['support']['status'], 'supported')
        self.assertEqual(record['support']['command'], CONFIG_COMMAND)
        self.assertEqual(record['support']['outcome'], 'priority_file')
        self.assertIn('config_priority=file', record['support']['observation'])
        self.assertEqual(record['support']['observation'], (direct.stdout or '') + (direct.stderr or ''))
        seen = '\n'.join(message.get('content') or '' for message in solvers[0].queries[-1])
        self.assertIn('VERSION_CONFIG_FILE_WINS_OVER_ENV', seen)
        self.assertNotIn('probe-exception', '\n'.join(event.get('command') or ''
                                                      for event in outcome['trajectory']['tree_navigation']))

        (repo / 'config.ini').write_text('priority=other\n', encoding='ascii')
        unknown_direct = subprocess.run(CONFIG_COMMAND, shell=True, cwd=repo, capture_output=True, text=True)
        self.assertIn('config_priority=unknown', unknown_direct.stdout)
        unknown_folder = Path(self.tmp.name) / 'config-unknown'
        with bm25_blocked():
            unknown = solve_synth_variant(
                self.variant, None, {}, self.skill(unknown_folder, mechanism.invariant_behavior),
                config, unknown_folder, mechanism=mechanism, mount=config_mount(),
                model_factory=factory, backend_factory=lambda task, rollout, cfg: ScriptBackend(repo),
                grade_fn=grade_fn,
            )
        unknown_record = unknown['verification']
        self.assertEqual(unknown['status'], 'Submitted', (unknown.get('trajectory') or {}).get('error'))
        self.assertFalse(unknown_record['leaf_read'])
        self.assertFalse(unknown_record['opened_naturally'])
        self.assertEqual(unknown_record['support']['status'], 'unknown')
        self.assertEqual(unknown_record['support']['reason'], 'unclassifiable')
        self.assertIn('config_priority=unknown', unknown_record['support']['observation'])
        self.assertNotIn('VERSION_CONFIG_FILE_WINS_OVER_ENV',
                         '\n'.join(event.get('output') or '' for event in unknown['trajectory']['tree_navigation']))

    def test_expansion_entry_verifies_without_bm25_revision_or_writes(self):
        mechanism = make_mechanism(SECRET_A, BULLET_A)
        folder = Path(self.tmp.name) / 'expansion-entry'
        skill = self.skill(folder)
        experience = 'FAILURE_EXPERIENCE_KEEP_THIS_SENTENCE\n'
        (skill / 'SKILL.md').write_text(experience, encoding='utf-8', newline='\n')
        base_changes = {'SKILL.md': experience}
        config = self.config()
        config['expansion'] = {'mode': 'mech_practice'}
        solvers = []

        def factory(_model):
            model = ObservationSolver()
            solvers.append(model)
            return model

        def backend_factory(task, rollout, cfg):
            return MessageBackend('empty')

        def grade_fn(variant, patch, grade_dir):
            return {'resolved': True, 'test_output': 'offline-pass'}

        def boom(*args, **kwargs):
            raise AssertionError('bm25')

        before = official_bytes()
        with bm25_blocked(), \
                patch('rsi.expansion.pipeline.induce_mechanism', side_effect=boom), \
                patch('rsi.expansion.pipeline.revise_mechanism_rule', side_effect=boom):
            outcome = run_task_expansion(
                {'id': 'fixed-v', 'benchmark': 'swe', 'prompt': PROMPT}, 'example/repo', None, {},
                skill, base_changes, [], {}, None, folder, config,
                model_factory=factory, mechanism=mechanism, mount=exception_mount(), variant=self.variant,
                backend_factory=backend_factory, grade_fn=grade_fn,
            )
        self.assertEqual(outcome['decision'], 'verification_only_not_written')
        self.assertFalse(outcome['accepted'])
        self.assertFalse(outcome['written_back'])
        self.assertFalse(outcome['declares_skill_effective'])
        self.assertEqual(outcome['changes'], {})
        self.assertEqual(outcome['solve_status'], 'Submitted')
        self.assertTrue(outcome['score_resolved'])
        self.assertTrue(outcome['verification']['leaf_read'])
        self.assertTrue(outcome['verification']['opened_naturally'])
        self.assertEqual(outcome['verification']['support']['status'], 'supported')
        self.assertEqual(base_changes['SKILL.md'], experience)
        self.assertEqual((skill / 'SKILL.md').read_text(encoding='utf-8'), experience)
        self.assertEqual(official_bytes(), before)
        stored = read_json(folder / 'expansion' / 'expansion.json')
        self.assertEqual(stored['decision'], 'verification_only_not_written')
        self.assertEqual(stored['verification']['target_version'], outcome['verification']['target_version'])
        self.assertTrue((folder / 'expansion' / 'solve-m0' / 'rollout-0' / 'trajectory.json').is_file())
        self.assertEqual(len(solvers), 1)

    def test_multiline_premise_version_comes_from_the_expanded_node(self):
        mechanism = Mechanism(
            mechanism_id='empty-original-message',
            source_task_id='fixed-v',
            repo='example',
            category='exception-reporting',
            trigger_conditions='The caught exception originally has an empty message.\nA later report replaces that empty message.',
            anti_pattern='Replacing an empty original exception message with newly written text.',
            invariant_behavior=SECRET_A,
            check='Read the original exception message again and confirm the reported text still matches it.',
            applicability_boundary='Applies only when the original exception message text is empty.',
            candidate_skill_bullet=BULLET_A,
        )
        destination = Path(self.tmp.name) / 'multiline.yaml'
        staged = stage_mechanism_tree(load_tree(OFFICIAL_TREE), mechanism, destination, exception_mount())
        tree = load_tree(destination)
        session = ProgressiveTreeSession(tree, Path(self.tmp.name) / 'multiline-session')
        session.execute('rsi-tree expand l1-original-exception')
        session.note_environment('probe-exception', {'returncode': 0, 'output': 'exception_message=\n'})
        opened = session.execute(f"rsi-tree expand {staged['leaf_id']}")
        rendered_version = leaf_version_from_render(opened['output'])
        self.assertNotEqual(rendered_version, staged['version'])
        recorded = next(event['content_version'] for event in session.events
                        if event.get('node_after') == staged['leaf_id'])
        self.assertEqual(recorded, staged['version'])
        record = verification_from_navigation(
            session.events, tree, target_leaf_id=staged['leaf_id'], target_version=staged['version'],
            check_id=staged['check_id'], secret_text=SECRET_A)
        self.assertTrue(record['leaf_read'])
        self.assertTrue(record['opened_naturally'])
        self.assertEqual(record['opened_version'], staged['version'])
        self.assertEqual(record['support']['status'], 'supported')
        self.assertNotEqual(record['opened_version'], rendered_version)

    def test_enabled_mode_requires_the_mechanism_before_routing(self):
        with bm25_blocked():
            with self.assertRaises(ValueError) as caught:
                solve_synth_variant(self.variant, None, {}, Path(self.tmp.name), self.config(),
                                    Path(self.tmp.name) / 'missing-mechanism')
        self.assertIn('Mechanism', str(caught.exception))

    def test_old_mode_still_stops_when_the_block_was_not_injected(self):
        routed = []

        class Context:
            text = 'generic routed skill without the candidate block'

        class Routed:
            context = Context()

        def route(*args, **kwargs):
            routed.append(True)
            return Routed(), None, {'route_id': 'route-old'}

        def explode(*args, **kwargs):
            raise AssertionError('solver should not start')

        config = test_config()
        self.assertNotIn('progressive_tree', config)
        folder = Path(self.tmp.name) / 'old-mode'
        with patch('rsi.expansion.pipeline.experience_route_task', side_effect=route), \
                patch('rsi.expansion.pipeline.execute_one', side_effect=explode):
            outcome = solve_synth_variant(
                self.variant, None, {}, Path(self.tmp.name), config, folder,
                route_only_check_bullet=BULLET_A,
            )
        self.assertEqual(routed, [True])
        self.assertEqual(outcome['status'], 'NotInjected')
        self.assertTrue(outcome['skipped_solver'])
        self.assertIsNone(outcome['trajectory'])
        self.assertFalse((folder / 'progressive-verification.json').exists())

    def assert_record(self, folder, outcome, mechanism, *, opened, observation):
        record = outcome['verification']
        self.assertEqual(read_json(folder / 'progressive-verification.json'), record)
        leaf_id = candidate_leaf_id(mechanism.mechanism_id)
        self.assertEqual(record['target_leaf_id'], leaf_id)
        self.assertEqual(record['target_version'], content_version(*candidate_texts(mechanism)))
        self.assertEqual(record['leaf_read'], opened)
        self.assertEqual(record['opened_naturally'], opened)
        self.assertEqual(record['score_resolved'], True)
        self.assertEqual(record['solve_status'], 'Submitted')
        self.assertFalse(record['declares_skill_effective'])
        self.assertFalse(record['written_back'])
        self.assertEqual(record['support']['command'], 'probe-exception')
        self.assertEqual(record['support']['node'], 'l1-original-exception')
        self.assertEqual(record['support']['observation'], observation)
        if opened:
            self.assertEqual(record['support']['status'], 'supported')
            self.assertEqual(record['support']['outcome'], 'message_empty')
            self.assertEqual(record['support']['child'], leaf_id)
        else:
            self.assertEqual(record['support']['status'], 'unsupported')
            self.assertEqual(record['support']['reason'], 'target_not_opened')
            self.assertEqual(record['support']['outcome'], 'message_present')
            self.assertNotEqual(record['support']['child'], leaf_id)
        if opened:
            self.assertEqual(record['opened_leaf_id'], leaf_id)
            self.assertEqual(record['opened_version'], record['target_version'])
        else:
            self.assertNotEqual(record['opened_leaf_id'], leaf_id)
            self.assertIsNone(record['opened_version'])
        events = outcome['trajectory']['tree_navigation']
        target_expands = [event for event in events if event.get('kind') == 'expand'
                          and event.get('node_after') == leaf_id and event.get('returncode') == 0]
        self.assertEqual(bool(target_expands), opened)
        if opened:
            before = events[:events.index(target_expands[0])]
            self.assertTrue(any(event.get('kind') == 'environment' and event.get('command') == 'probe-exception'
                                for event in before))
            self.assertNotIn(mechanism.invariant_behavior, '\n'.join(event.get('output') or '' for event in before))
            self.assertIn(mechanism.invariant_behavior, target_expands[0]['output'])


def initial_text(tree):
    from rsi.skills.progressive_tree import initial_context
    return initial_context(tree)
