"""Mirrored synth grades are traced, and the tree write uses that trace.

The archived Click sample is read only. Replay containers and the formal entry
write under a temporary directory. The replay has no solver: it only shows the
grader can tell a known fix from an unrelated patch. The entry uses stand-ins
for variant generation and the solver environment, and the real grader.
"""
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi.core.common import read_json
from rsi.expansion.mechanism import sha256_text
from rsi.expansion.pipeline import (
    establish_defect_base, interpret_synth_grade, verification_basis, _grade_synth_variant,
    _orphan_synth_backend,
)
from rsi.expansion.tree_learning import _failure_invites_revision, _passed, _solve, _tests_evidence
from rsi.skills.progressive_tree import capture_workspace_baseline, comparison_base
from test_core_baseline import test_config
from test_progressive_learning import LearningBackend

ARCHIVE = Path(r'D:\RSI-core-skill-routing\runs\20261128-231115__click15-arm-c-mech-practice'
               r'\evo-f881cb75-011\expansion')
IMAGE = 'rsi-evo/pallets__click_lc_0054_fc6c7c47:5b9630f50fde'
TARGET = 'tests/test_types.py::test_file_surrogates'
TYPE0 = TARGET + '[type0]'
TYPE1 = TARGET + '[type1]'
NEARBY = [
    'tests/test_types.py::test_file_error_surrogates',
    'tests/test_types.py::test_invalid_path_with_esc_sequence',
    'tests/test_options.py::test_file_type_help_default',
]


def archived_variant():
    variant = json.loads((ARCHIVE / 'diverge' / 'variant.json').read_text(encoding='utf-8'))
    verify = json.loads((ARCHIVE / 'diverge' / 'host-verify.json').read_text(encoding='utf-8'))
    variant['verification'] = verification_basis(variant, verify)
    return variant


def archived_fix():
    return (ARCHIVE / 'retest-m1' / 'rollout-0' / 'patch.diff').read_text(encoding='utf-8')


def unrelated_keeping_defect(bug_patch):
    """A non-empty comment that still applies on the defective line."""
    defective = []
    for line in bug_patch.splitlines():
        if line.startswith('+') and not line.startswith('+++'):
            defective.append(line[1:])
        elif line.startswith('-') and not line.startswith('---'):
            continue
        elif line.startswith(' '):
            defective.append(line[1:])
    added = next(index for index, line in enumerate(defective) if 'str(e)' in line)
    indent = defective[added][:len(defective[added]) - len(defective[added].lstrip(' '))]
    rows = defective[:added + 1] + [indent + '# unrelated'] + defective[added + 1:]
    body = [('+' if index == added + 1 else ' ') + line for index, line in enumerate(rows)]
    return '\n'.join([
        'diff --git a/src/click/types.py b/src/click/types.py',
        '--- a/src/click/types.py',
        '+++ b/src/click/types.py',
        '@@ -889,7 +889,8 @@ class File(ParamType[t.IO[t.Any]]):',
        *body,
        '',
    ])


def _section(name, rows):
    lines = [f'==={name}===']
    lines.extend(f'{outcome.upper()} {nodeid}' for outcome, nodeid in rows)
    return '\n'.join(lines)


class _Env:
    def __init__(self, replies):
        self.replies = list(replies)
        self.commands = []

    def execute(self, command):
        self.commands.append(command)
        return self.replies.pop(0)


def _variant():
    return {
        'id': 'synth-sample',
        'benchmark': 'synth-debug',
        'bug_patch': 'diff --git a/a b/a\n',
        'target_tests': [TARGET],
        'nearby_tests': list(NEARBY),
        'instance': {'image': IMAGE, 'base_commit': 'abc'},
        'verification': {
            'image': IMAGE,
            'base_commit': 'abc',
            'bug_patch_sha256': sha256_text('diff --git a/a b/a\n'),
            'target_tests': [TARGET],
            'nearby_tests': list(NEARBY),
            'clean_passed': True,
            'bug_assertion_failed': True,
            'revert_passed': True,
            'failed_nodeids': [TYPE0, TYPE1],
        },
    }


def _nodes(rows):
    return '\n'.join(f'{outcome.upper()} {nodeid}' for outcome, nodeid in rows)


def _assert_block(header, location, source, message, expected=None):
    lines = [
        '_' * 25 + f' {header} ' + '_' * 25,
        f'{location}: in test_file_surrogates',
        f'    {source}',
        f'E   AssertionError: {message}',
    ]
    if expected:
        lines.append(f'E     {expected}')
    return '\n'.join(lines)


def _grade_log(target_body, *, target_rc=0, nearby_body=None, nearby_rc=0, complete=True):
    parts = ['RESET_RC=0', 'BUG_APPLY_RC=0', 'PATCH_APPLY_RC=0', '===TARGETS===', target_body,
             f'TARGET_RC={target_rc}']
    if complete:
        parts.append('TARGET_COMPLETE=1')
    if nearby_body is not None:
        parts.extend(['===NEARBY===', nearby_body, f'NEARBY_RC={nearby_rc}'])
        if complete:
            parts.append('NEARBY_COMPLETE=1')
    return '\n'.join(parts)


def _passed_log():
    return _grade_log(
        _nodes([('passed', TYPE0), ('passed', TYPE1)]),
        nearby_body=_nodes([('passed', node) for node in NEARBY]),
    )


def _leaf_gate(grade):
    evidences = {
        'navigation': {'status': 'supported'},
        'action': {'status': 'supported'},
        'tests': _tests_evidence(grade),
    }
    return evidences


_ORIGINAL = {
    'location': 'tests/test_types.py:234',
    'source': 'with pytest.raises(click.BadParameter, match=match):',
    'message': 'Regex pattern did not match.',
    'expected': ['Expected regex: "(missing)"'],
}


def _with_original_assertions(variant=None):
    variant = variant or _variant()
    variant['verification'] = {
        **variant['verification'],
        'failed_assertions': [{**_ORIGINAL, 'nodeid': node} for node in (TYPE0, TYPE1)],
    }
    return variant


def _original_failure():
    return '\n'.join(
        _assert_block(node.split('::', 1)[1], _ORIGINAL['location'], _ORIGINAL['source'],
                      _ORIGINAL['message'], _ORIGINAL['expected'][0])
        + '\n' + f'FAILED {node} - AssertionError: Regex pattern did not match.'
        for node in (TYPE0, TYPE1)
    )


class GradeReceiptTests(unittest.TestCase):
    def test_parsed_outcomes_distinguish_a_fix_from_a_persisting_assertion(self):
        variant = _variant()
        passed = interpret_synth_grade(variant, 'diff --git a/a b/a\n', _passed_log(), container_rc=0)
        self.assertTrue(passed['checked_behavior'])
        self.assertTrue(passed['success'])
        self.assertEqual(passed['reason'], 'distinguishing_tests_passed')
        self.assertEqual([item['nodeid'] for item in passed['target_results']], [TYPE0, TYPE1])
        failed = interpret_synth_grade(_with_original_assertions(), 'diff --git a/a b/a\n', _grade_log(
            _original_failure(), target_rc=1,
            nearby_body=_nodes([('passed', node) for node in NEARBY]),
        ), container_rc=0)
        self.assertTrue(failed['checked_behavior'])
        self.assertFalse(failed['success'])
        self.assertEqual(failed['reason'], 'target_assertion_persists')
        self.assertEqual(failed['contrary'], [TYPE0, TYPE1])
        self.assertTrue(all(item['outcome'] == 'passed' for item in failed['nearby_results']))

    def test_nearby_failure_blocks_without_calling_the_target_fixed(self):
        grade = interpret_synth_grade(_variant(), 'diff --git a/a b/a\n', _grade_log(
            _nodes([('passed', TYPE0), ('passed', TYPE1)]),
            nearby_body=_nodes([('passed', NEARBY[0]), ('failed', NEARBY[1]), ('passed', NEARBY[2])]),
            nearby_rc=1,
        ), container_rc=0)
        self.assertEqual(grade['reason'], 'nearby_regression_failed')
        self.assertEqual(grade['contrary'], [NEARBY[1]])
        self.assertTrue(grade['checked_behavior'])
        self.assertFalse(grade['success'])

    def test_missing_records_stay_unknown_even_when_the_container_exits_zero(self):
        variant = _variant()
        cases = {
            'empty_patch': ('', 'TARGET_RC=0\n'),
            'bug_patch_apply_failed': ('diff --git a/a b/a\n', 'RESET_RC=0\nBUG_APPLY_RC=1\n'),
            'patch_apply_failed': ('diff --git a/a b/a\n', 'RESET_RC=0\nBUG_APPLY_RC=0\nPATCH_APPLY_RC=1\n'),
            'base_commit_unavailable': ('diff --git a/a b/a\n', 'RESET_RC=1\n'),
            'collection_failed': ('diff --git a/a b/a\n',
                                  'RESET_RC=0\nBUG_APPLY_RC=0\nPATCH_APPLY_RC=0\n===TARGETS===\n'
                                  'ERROR collecting tests/test_types.py\n'),
            'all_skipped': ('diff --git a/a b/a\n', _grade_log(
                _nodes([('skipped', TYPE0), ('skipped', TYPE1)]))),
            'execution_record_missing': ('diff --git a/a b/a\n',
                                         'RESET_RC=0\nBUG_APPLY_RC=0\nPATCH_APPLY_RC=0\n===TARGETS===\nTARGET_RC=0\n'),
        }
        for reason, (patch, output) in cases.items():
            grade = interpret_synth_grade(variant, patch, output, container_rc=0)
            self.assertFalse(grade['checked_behavior'], reason)
            self.assertFalse(grade['success'], reason)
            self.assertEqual(grade['reason'], reason)
            evidence = _tests_evidence({**grade, 'checked_behavior': True})
            self.assertEqual(evidence['status'], 'unknown', reason)
            self.assertFalse(evidence['checked_behavior'], reason)

    def test_a_mismatched_verification_does_not_count_as_behavior(self):
        variant = _variant()
        variant['verification'] = {**variant['verification'], 'image': 'other'}
        grade = interpret_synth_grade(variant, 'diff --git a/a b/a\n', _passed_log(), container_rc=0)
        self.assertEqual(grade['reason'], 'verification_not_aligned')
        self.assertFalse(grade['checked_behavior'])
        variant = _variant()
        variant['verification'] = {**variant['verification'], 'clean_passed': False}
        grade = interpret_synth_grade(variant, 'diff --git a/a b/a\n', _passed_log(), container_rc=0)
        self.assertEqual(grade['reason'], 'verification_basis_missing')

    def test_defect_base_is_the_commit_after_a_successful_bug_patch(self):
        head = '1234567890abcdef1234567890abcdef12345678'
        env = _Env([
            {'returncode': 0, 'output': 'abc\n'},
            {'returncode': 0, 'output': ''},
            {'returncode': 0, 'output': head + '\n'},
            {'returncode': 0, 'output': 'PARENT=0\nCLEAN=0\nCOUNT=1\n'},
        ])
        receipt = establish_defect_base(env, 'abc', 'diff --git a/a b/a\n')
        self.assertTrue(receipt['applied'])
        self.assertEqual(receipt['reason'], 'defect_base_ready')
        self.assertEqual(receipt['base'], head)
        self.assertTrue(receipt['root_has_no_parent'])
        self.assertFalse(receipt['clean_commit_readable'])
        self.assertEqual(receipt['history_count'], 1)
        self.assertEqual(len(env.commands), 4)
        self.assertIn('git reset --hard -q abc', env.commands[0])
        self.assertIn('rm -rf .git', env.commands[2])
        self.assertIn('git init -q', env.commands[2])

    def test_a_failed_bug_patch_stops_before_a_solver_base_is_published(self):
        env = _Env([
            {'returncode': 0, 'output': 'abc\n'},
            {'returncode': 1, 'output': 'patch does not apply\n'},
        ])
        receipt = establish_defect_base(env, 'abc', 'diff --git a/a b/a\n')
        self.assertFalse(receipt['applied'])
        self.assertEqual(receipt['reason'], 'bug_patch_apply_failed')
        self.assertIsNone(receipt['base'])
        self.assertEqual(len(env.commands), 2)
        empty = establish_defect_base(_Env([]), 'abc', '   ')
        self.assertEqual(empty['reason'], 'empty_bug_patch')
        self.assertEqual(empty['applied'], False)

    def test_passed_lines_without_completion_or_exit_137_do_not_write(self):
        variant = _variant()
        patch = 'diff --git a/a b/a\n'
        missing = interpret_synth_grade(variant, patch, _grade_log(
            _nodes([('passed', TYPE0), ('passed', TYPE1)]),
            nearby_body=_nodes([('passed', node) for node in NEARBY]),
            complete=False,
        ), container_rc=0)
        killed = interpret_synth_grade(variant, patch, _passed_log(), container_rc=137)
        internal = interpret_synth_grade(variant, patch, _grade_log(
            _nodes([('passed', TYPE0), ('passed', TYPE1)]),
            target_rc=3, nearby_body=_nodes([('passed', node) for node in NEARBY]),
        ), container_rc=0)
        print('INCOMPLETE_GRADE ' + json.dumps({
            'missing_completion': _public_receipt(missing),
            'container_137': _public_receipt(killed),
            'target_rc_3': _public_receipt(internal),
        }, ensure_ascii=False))
        self.assertEqual(missing['reason'], 'execution_record_missing')
        self.assertEqual(killed['reason'], 'grade_timeout')
        self.assertEqual(internal['reason'], 'execution_inconsistent')
        for grade in (missing, killed, internal):
            self.assertFalse(grade['checked_behavior'])
            self.assertFalse(grade['success'])
            gate = _leaf_gate(grade)
            self.assertEqual(gate['tests']['status'], 'unknown')
            self.assertFalse(_passed(gate))
            self.assertFalse(_failure_invites_revision(gate))

    def test_a_different_assertion_on_the_same_node_is_not_the_original_failure(self):
        variant = _with_original_assertions()
        other = {
            'location': 'tests/test_types.py:240',
            'source': 'assert surrogate == expected',
            'message': 'assert None == expected',
            'expected': [],
        }
        changed = _grade_log(
            _assert_block('test_file_surrogates[type0]', other['location'], other['source'], other['message'])
            + '\nFAILED ' + TYPE0 + ' - AssertionError: assert None == expected\n'
            + _assert_block('test_file_surrogates[type1]', _ORIGINAL['location'], _ORIGINAL['source'],
                            _ORIGINAL['message'], _ORIGINAL['expected'][0])
            + '\nFAILED ' + TYPE1 + ' - AssertionError: Regex pattern did not match.',
            target_rc=1, nearby_body=_nodes([('passed', node) for node in NEARBY]),
        )
        grade = interpret_synth_grade(variant, 'diff --git a/a b/a\n', changed, container_rc=0)
        gate = _leaf_gate(grade)
        same = interpret_synth_grade(variant, 'diff --git a/a b/a\n', _grade_log(
            _original_failure(), target_rc=1,
            nearby_body=_nodes([('passed', node) for node in NEARBY]),
        ), container_rc=0)
        print('ASSERTION_CONTRAST ' + json.dumps({
            'original_persists': _public_receipt(same),
            'different_assertion': _public_receipt(grade),
        }, ensure_ascii=False))
        self.assertEqual(same['reason'], 'target_assertion_persists')
        self.assertTrue(_failure_invites_revision(_leaf_gate(same)))
        self.assertEqual(grade['reason'], 'unexpected_assertion_failed')
        self.assertTrue(grade['checked_behavior'])
        self.assertEqual(grade['new_failures'][0]['nodeid'], TYPE0)
        self.assertEqual(grade['new_failures'][0]['location'], other['location'])
        self.assertEqual(grade['new_failures'][0]['source'], other['source'])
        self.assertEqual(gate['tests']['status'], 'unsupported')
        self.assertFalse(_passed(gate))
        self.assertFalse(_failure_invites_revision(gate))

    def test_mirrored_variant_does_not_reuse_the_task_grader(self):
        seen = {}

        def fake_solve(variant, pool, seeds, skill, config, folder, **kwargs):
            seen['kwargs'] = kwargs
            return {'resolved': False, 'grade': {'resolved': False, 'checked_behavior': False}}

        config = {'progressive_tree': {}, 'skill_routing': {}, 'repository_skill': {}}
        mirrored = {
            'benchmark': 'synth-debug', 'bug_patch': 'diff\n',
            'instance': {'image': IMAGE, 'base_commit': 'abc'},
        }
        local = {'benchmark': 'swe', 'prompt': 'local', 'instance': {}}
        with patch('rsi.expansion.tree_learning.solve_synth_variant', fake_solve):
            _solve(config, None, None, None, mirrored, Path('m'), object(), LearningBackend, Path('tree'))
            self.assertNotIn('backend_factory', seen['kwargs'])
            self.assertNotIn('grade_fn', seen['kwargs'])
            _solve(config, None, None, None, local, Path('m'), object(), LearningBackend, Path('tree'))
        self.assertIs(seen['kwargs']['backend_factory'], LearningBackend)
        self.assertTrue(callable(seen['kwargs']['grade_fn']))


def _public_receipt(grade):
    receipt = {key: value for key, value in grade.items() if key != 'test_output'}
    receipt['basis'] = grade.get('basis')
    return receipt


class SolverIsolationTests(unittest.TestCase):
    def test_solver_repository_root_is_the_defect_snapshot(self):
        variant = archived_variant()
        base_commit = variant['instance']['base_commit']
        removed = next(line[1:] for line in variant['bug_patch'].splitlines()
                       if line.startswith('-') and not line.startswith('---'))
        config = test_config()
        folder = Path(tempfile.mkdtemp(prefix='rsi-solver-'))
        backend = None
        try:
            backend = _orphan_synth_backend(variant, folder, config)
            env = backend.env
            defect = env.execute('grep -n "{str(e)}" src/click/types.py')
            parent = env.execute('git rev-parse --verify HEAD^')
            clean = env.execute('git cat-file -e ' + base_commit)
            count = env.execute('git rev-list --count --all')
            logged = env.execute('git log -p -1 -- src/click/types.py')
            head = env.execute('git rev-parse HEAD')['output'].strip()
            self.assertEqual(defect['returncode'], 0)
            self.assertNotEqual(parent['returncode'], 0)
            self.assertNotEqual(clean['returncode'], 0)
            self.assertEqual(count['output'].strip(), '1')
            self.assertNotIn(removed, logged['output'])
            self.assertEqual(head, backend.base)
            disclosed = comparison_base(env, backend.base)
            snapshot = capture_workspace_baseline(env, base=disclosed)
            code = (
                'from pathlib import Path\n'
                'p = Path("src/click/types.py")\n'
                'text = p.read_text()\n'
                'old = "{str(e)}\\","\n'
                'new = old + "\\n                # solver-edit"\n'
                'if old not in text:\n'
                '    raise SystemExit(2)\n'
                'p.write_text(text.replace(old, new, 1))\n'
            )
            edited = env.execute('python -c ' + shlex.quote(code))
            self.assertEqual(edited['returncode'], 0, edited.get('output'))
            patch = backend.artifact()
            grade = _grade_synth_variant(variant, patch, folder / 'grade')
            receipt = {
                'stand_ins': [],
                'real': ['orphan_synth_backend', 'click_image', 'grade_synth_variant'],
                'defect_base': read_json(folder / 'defect-base.json'),
                'head': head,
                'disclosure_base': disclosed,
                'snapshot_status': snapshot.get('status'),
                'snapshot_base': snapshot.get('base'),
                'patch_sha256': sha256_text(patch),
                'patch_has_solver_edit': 'solver-edit' in patch,
                'patch_has_clean_deletion': removed in patch,
                'grade_reason': grade['reason'],
                'grade_checked': grade['checked_behavior'],
                'container_rc': grade.get('container_rc'),
            }
            print('SOLVER_ISOLATION ' + json.dumps(receipt, ensure_ascii=False))
            self.assertEqual(disclosed, backend.base)
            self.assertEqual(snapshot.get('status'), 'captured')
            self.assertEqual(snapshot.get('base'), backend.base)
            self.assertNotIn('solver-edit', snapshot.get('diff') or '')
            self.assertIn('solver-edit', patch)
            self.assertNotIn(removed, patch)
            self.assertNotIn(base_commit, patch)
            self.assertEqual(grade['reason'], 'target_assertion_persists')
            self.assertTrue(grade['checked_behavior'])
        finally:
            if backend is not None:
                backend.close()


class ArchivedReplayTests(unittest.TestCase):
    def test_archived_fix_and_unrelated_patch_receive_different_scores(self):
        variant = archived_variant()
        fix = archived_fix()
        other = unrelated_keeping_defect(variant['bug_patch'])
        self.assertTrue(other.strip())
        self.assertNotEqual(sha256_text(fix), sha256_text(other))
        self.assertEqual(variant['instance']['image'], IMAGE)
        self.assertTrue(variant['verification']['clean_passed'])
        self.assertTrue(variant['verification']['bug_assertion_failed'])
        self.assertTrue(variant['verification']['revert_passed'])
        self.assertEqual(variant['verification']['failed_nodeids'], [TYPE0, TYPE1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fix_grade = _grade_synth_variant(variant, fix, root / 'fix')
            other_grade = _grade_synth_variant(variant, other, root / 'unrelated')
        fix_receipt = _public_receipt(fix_grade)
        other_receipt = _public_receipt(other_grade)
        print('REPLAY_FIX ' + json.dumps(fix_receipt, ensure_ascii=False))
        print('REPLAY_UNRELATED ' + json.dumps(other_receipt, ensure_ascii=False))
        print('REPLAY_COMPONENTS ' + json.dumps({
            'stand_ins': [],
            'real': ['image', 'base_commit', 'bug_patch', 'archived_fix_replay', 'grade_synth_variant'],
            'proves': 'the grader distinguishes behavior; it does not run a solver or write a leaf',
        }, ensure_ascii=False))
        self.assertEqual(fix_grade['reason'], 'distinguishing_tests_passed', fix_grade.get('test_output'))
        self.assertTrue(fix_grade['checked_behavior'])
        self.assertEqual(other_grade['reason'], 'target_assertion_persists', other_grade.get('test_output'))
        self.assertEqual(other_grade['contrary'], [TYPE0, TYPE1])
        for grade, patch in ((fix_grade, fix), (other_grade, other)):
            self.assertEqual(grade['image'], IMAGE)
            self.assertEqual(grade['base_commit'], variant['instance']['base_commit'])
            self.assertEqual(grade['bug_patch_sha256'], sha256_text(variant['bug_patch']))
            self.assertEqual(grade['patch_sha256'], sha256_text(patch))
            self.assertEqual(grade['target_tests'], [TARGET])
            self.assertEqual(grade['nearby_tests'], NEARBY)
            self.assertEqual([item['nodeid'] for item in grade['target_results']], [TYPE0, TYPE1])
            self.assertEqual([item['nodeid'] for item in grade['nearby_results']], NEARBY)
        self.assertTrue(all(item['outcome'] == 'passed' for item in fix_grade['target_results']))
        self.assertTrue(all(item['outcome'] == 'passed' for item in fix_grade['nearby_results']))
        self.assertTrue(all(item['outcome'] == 'failed' for item in other_grade['target_results']))
        self.assertTrue(all(item['outcome'] == 'passed' for item in other_grade['nearby_results']))


class _MirrorEnv:
    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        if command == 'check-config-priority':
            return {'returncode': 0, 'output': 'config_priority=file\n'}
        if 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}

    def capture_workspace_baseline(self, base=None):
        return {'status': 'unavailable', 'diff': None, 'reason': 'solver_stand_in'}


class _MirrorBackend:
    patch_text = ''

    def __init__(self, task, folder, config):
        self.task = task
        self.folder = folder
        self.env = _MirrorEnv()
        self.base = None

    def artifact(self):
        return self.patch_text

    def close(self):
        return None


class FormalEntryTests(unittest.TestCase):
    def setUp(self):
        from test_progressive_learning import ProgressiveLearningTests
        self.host = ProgressiveLearningTests('setUp')
        self.host.setUp()

    def tearDown(self):
        try:
            self.host.tearDown()
        finally:
            self.host.doCleanups()

    def _run_mirrored(self, policy, patch_text):
        import rsi.expansion.pipeline as pipeline
        variant = archived_variant()
        _MirrorBackend.patch_text = patch_text
        calls = []
        original = pipeline._grade_synth_variant

        def observe(variant, submitted, grade_dir):
            calls.append(variant.get('id'))
            return original(variant, submitted, grade_dir)

        def generate(mechanism, task, model_call, out_dir, max_turns=1, allow_same_file=False):
            destination = Path(out_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / 'variant.json').write_text(
                json.dumps(variant, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')
            return {'accepted': True, 'gates': [], 'variant': variant, 'history': []}

        task = {
            'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue',
            'instance': {
                'instance_id': 'task-0',
                'repo': variant['instance']['repo'],
                'base_commit': variant['instance']['base_commit'],
                'image': variant['instance']['image'],
            },
        }
        before = list(LearningBackend.instances)
        with patch('rsi.expansion.tree_learning.synthesize_variant_in_docker', generate), \
                patch('rsi.expansion.pipeline._orphan_synth_backend', _MirrorBackend), \
                patch('rsi.expansion.pipeline._grade_synth_variant', observe):
            output = Path(self.host.tmp.name) / policy
            self.host.run_tasks([task], policy=policy, output=output)
        update = read_json(output / 'task-0' / 'update.json')
        return update, calls, before, output

    def test_natural_read_with_passing_tests_writes_the_leaf(self):
        update, calls, before, output = self._run_mirrored('follow', archived_fix())
        evidences = update['tree_evidences']
        print('ENTRY_PASS ' + json.dumps({
            'stand_ins': ['variant_generator', 'solver_environment'],
            'real': ['grade_synth_variant', 'write_gate'],
            'tree_accepted': update['tree_accepted'],
            'tree_decision': update['tree_decision'],
            'navigation': evidences['navigation']['status'],
            'action': evidences['action']['status'],
            'action_reason': evidences['action']['reason'],
            'tests': evidences['tests'],
            'dedicated_grade_calls': calls,
        }, ensure_ascii=False))
        self.assertEqual(calls, ['synth-58754c24f845-bd14ae19'])
        self.assertFalse(any((item.task or {}).get('benchmark') == 'synth-debug'
                             for item in LearningBackend.instances))
        self.assertEqual(len(LearningBackend.instances), len(before) + 5)
        self.assertEqual([evidences[name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'supported'])
        self.assertEqual(evidences['tests']['reason'], 'distinguishing_tests_passed')
        self.assertTrue(evidences['tests']['checked_behavior'])
        self.assertEqual(evidences['tests']['contrary'], [])
        self.assertTrue(update['tree_accepted'])
        self.assertEqual(update['tree_decision'], 'leaf_accepted')
        self.assertNotEqual(update['after_tree_version'], update['before_tree_version'])
        self.assertTrue((output / 'task-0' / 'expansion' / 'solve-m0' / 'grade' / 'grade.json').is_file())
        self.assertEqual(read_json(output / 'task-0' / 'expansion' / 'solve-m0' / 'rollout-0' / 'trajectory.json')['status'],
                         'Submitted')

    def test_natural_read_with_a_failed_target_does_not_write_the_leaf(self):
        variant = archived_variant()
        update, calls, before, output = self._run_mirrored(
            'mirror-fail', unrelated_keeping_defect(variant['bug_patch']))
        evidences = update['tree_evidences']
        print('ENTRY_FAIL ' + json.dumps({
            'stand_ins': ['variant_generator', 'solver_environment'],
            'real': ['grade_synth_variant', 'write_gate'],
            'tree_accepted': update['tree_accepted'],
            'tree_decision': update['tree_decision'],
            'navigation': evidences['navigation']['status'],
            'action': evidences['action']['status'],
            'action_reason': evidences['action']['reason'],
            'tests': evidences['tests'],
            'dedicated_grade_calls': calls,
        }, ensure_ascii=False))
        self.assertEqual(calls, ['synth-58754c24f845-bd14ae19'])
        self.assertFalse((output / 'task-0' / 'expansion' / 'retest-m1').exists())
        self.assertEqual([evidences[name]['status'] for name in ('navigation', 'action', 'tests')],
                         ['supported', 'supported', 'unsupported'])
        self.assertEqual(evidences['tests']['reason'], 'target_assertion_persists')
        self.assertEqual(evidences['tests']['contrary'], [TYPE0, TYPE1])
        self.assertTrue(all(item['outcome'] == 'passed' for item in evidences['tests']['nearby_results']))
        self.assertEqual(read_json(output / 'task-0' / 'expansion' / 'solve-m0' / 'rollout-0' / 'trajectory.json')['status'],
                         'Submitted')
        self.assertFalse(update['tree_accepted'])
        self.assertEqual(update['after_tree_version'], update['before_tree_version'])
        self.host._assert_success_still_commits(output)

    def test_a_grade_timeout_records_the_reason_and_still_commits_the_skill(self):
        import subprocess
        import rsi.expansion.pipeline as pipeline
        variant = archived_variant()
        _MirrorBackend.patch_text = archived_fix()
        original_run = pipeline._docker_run_script

        def timeout_run(image, script, timeout=300):
            return original_run(image, 'sleep 30\n', timeout=1)

        def generate(mechanism, task, model_call, out_dir, max_turns=1, allow_same_file=False):
            destination = Path(out_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / 'variant.json').write_text(
                json.dumps(variant, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')
            return {'accepted': True, 'gates': [], 'variant': variant, 'history': []}

        task = {
            'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix the visible priority issue',
            'instance': {
                'instance_id': 'task-0',
                'repo': variant['instance']['repo'],
                'base_commit': variant['instance']['base_commit'],
                'image': variant['instance']['image'],
            },
        }
        with patch('rsi.expansion.tree_learning.synthesize_variant_in_docker', generate), \
                patch('rsi.expansion.pipeline._orphan_synth_backend', _MirrorBackend), \
                patch('rsi.expansion.pipeline._docker_run_script', timeout_run):
            output = Path(self.host.tmp.name) / 'timeout'
            self.host.run_tasks([task], policy='follow', output=output)
        update = read_json(output / 'task-0' / 'update.json')
        tests = update['tree_evidences']['tests']
        name = tests.get('container_name')
        inspected = subprocess.run(['docker', 'inspect', name or 'rsi-grade-missing'],
                                   capture_output=True, text=True)
        print('GRADE_TIMEOUT ' + json.dumps({
            'stand_ins': ['variant_generator', 'solver_environment'],
            'injected': ['grade_timeout'],
            'real': ['docker_container', 'write_gate', 'skill_commit'],
            'tests_reason': tests.get('reason'),
            'tests_status': tests.get('status'),
            'container_name': name,
            'container_removed': inspected.returncode != 0,
            'tree_accepted': update['tree_accepted'],
            'tree_decision': update['tree_decision'],
            'before_skill_version': update['before_skill_version'],
            'after_skill_version': update['after_skill_version'],
            'before_tree_version': update['before_tree_version'],
            'after_tree_version': update['after_tree_version'],
        }, ensure_ascii=False))
        self.assertEqual(tests['reason'], 'grade_timeout')
        self.assertEqual(tests['status'], 'unknown')
        self.assertFalse(tests['checked_behavior'])
        self.assertFalse((output / 'task-0' / 'expansion' / 'retest-m1').exists())
        self.assertNotEqual(inspected.returncode, 0)
        self.assertTrue(name)
        committed = self.host._assert_success_still_commits(output)
        self.assertNotEqual(committed['before_skill_version'], committed['after_skill_version'])
        self.assertEqual(committed['before_tree_version'], committed['after_tree_version'])
