"""Unit tests for spec-driven old-test obsolescence triage in public CI."""
import json
import tempfile
import unittest
from pathlib import Path

from rsi.benchmarks.spec_obsolescence import (
    extract_test_source_snippet,
    has_fatal_test_crash,
    parse_failed_nodeids,
    quote_grounded_in_spec,
    triage_old_test_failures,
)


SPEC = (
    "# Upgrade Specification from 2.0.0 to 2.0.1\n"
    "Blueprint names may no longer contain dots ('.'); registering a blueprint with a dotted name must raise ValueError.\n"
    "Opening the session now occurs before endpoint matching so request.endpoint may be None in open_session.\n"
)

PYTEST_LOG_OBSOLETE = """
___________________________ test_dotted_names ___________________________
def test_dotted_names():
>       bp = flask.Blueprint("a.b", __name__)
E       ValueError: 'name' may not contain a dot '.' character.
FAILED tests/test_blueprints.py::test_dotted_names - ValueError: 'name' may not contain a dot
FAILED tests/test_session.py::test_open_session_endpoint - AssertionError: assert None is not None
2 failed, 461 passed in 1.50s
"""

TEST_SOURCES = {
    'tests/test_blueprints.py': (
        'import flask\n\n'
        'def test_dotted_names():\n'
        '    bp = flask.Blueprint("a.b", __name__)\n'
        '    assert bp.name == "a.b"\n'
    ),
    'tests/test_session.py': (
        'def test_open_session_endpoint():\n'
        '    assert request.endpoint is not None\n'
    ),
}


class SpecObsolescenceTests(unittest.TestCase):
    def test_parse_and_ast_extract(self):
        nodeids = parse_failed_nodeids(PYTEST_LOG_OBSOLETE)
        self.assertEqual(nodeids, [
            'tests/test_blueprints.py::test_dotted_names',
            'tests/test_session.py::test_open_session_endpoint',
        ])
        snippet = extract_test_source_snippet(TEST_SOURCES['tests/test_blueprints.py'], nodeids[0])
        self.assertIn('def test_dotted_names():', snippet)
        self.assertTrue(quote_grounded_in_spec("Blueprint names may no longer contain dots ('.')", SPEC))
        self.assertFalse(quote_grounded_in_spec('Completely invented quote not in spec', SPEC))
        self.assertTrue(has_fatal_test_crash('ERROR collecting tests/test_app.py\nSyntaxError: bad'))
        self.assertFalse(has_fatal_test_crash(PYTEST_LOG_OBSOLETE))

    def test_grounded_obsolete_waives_and_caches_across_rollouts(self):
        calls = []

        def judge(system_prompt, user_json):
            calls.append(json.loads(user_json))
            return json.dumps({'verdicts': [
                {
                    'nodeid': 'tests/test_blueprints.py::test_dotted_names',
                    'verdict': 'obsolete_by_spec',
                    'spec_quote': "Blueprint names may no longer contain dots ('.'); registering a blueprint with a dotted name must raise ValueError.",
                    'reason': 'Old test asserts dotted blueprint name works, contradicting 2.0.1 spec.',
                },
                {
                    'nodeid': 'tests/test_session.py::test_open_session_endpoint',
                    'verdict': 'obsolete_by_spec',
                    'spec_quote': 'Opening the session now occurs before endpoint matching so request.endpoint may be None in open_session.',
                    'reason': 'Old test asserts request.endpoint is not None in open_session.',
                },
            ]})

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'spec-obsolescence-cache.json'
            res1 = triage_old_test_failures(
                task_id='flask-01-2.0.1', task_spec=SPEC, log_text=PYTEST_LOG_OBSOLETE,
                test_source_loader=TEST_SOURCES.get, judge_caller=judge, cache_path=cache,
            )
            self.assertTrue(res1['all_obsolete'])
            self.assertEqual(len(res1['obsolete']), 2)
            self.assertEqual(res1['regressions'], [])
            self.assertEqual(len(calls), 1)
            # Second rollout reuses disk cache with 0 LLM calls!
            res2 = triage_old_test_failures(
                task_id='flask-01-2.0.1', task_spec=SPEC, log_text=PYTEST_LOG_OBSOLETE,
                test_source_loader=TEST_SOURCES.get, judge_caller=judge, cache_path=cache,
            )
            self.assertTrue(res2['all_obsolete'])
            self.assertEqual(len(calls), 1)

    def test_hallucinated_quote_or_fatal_crash_or_too_many_failures_fail_closed(self):
        calls = []

        def bad_judge(system_prompt, user_json):
            calls.append(1)
            return json.dumps({'verdicts': [
                {
                    'nodeid': 'tests/test_blueprints.py::test_dotted_names',
                    'verdict': 'obsolete_by_spec',
                    'spec_quote': 'This fabricated quote does not exist anywhere in the specification!',
                    'reason': 'Hallucinated waiver',
                },
                {
                    'nodeid': 'tests/test_session.py::test_open_session_endpoint',
                    'verdict': 'obsolete_by_spec',
                    'spec_quote': 'Opening the session now occurs before endpoint matching so request.endpoint may be None in open_session.',
                    'reason': 'Valid waiver',
                },
            ]})

        res = triage_old_test_failures(
            task_id='flask-01-2.0.1', task_spec=SPEC, log_text=PYTEST_LOG_OBSOLETE,
            test_source_loader=TEST_SOURCES.get, judge_caller=bad_judge,
        )
        self.assertFalse(res['all_obsolete'])
        self.assertEqual(res['regressions'], ['tests/test_blueprints.py::test_dotted_names'])
        self.assertEqual(len(calls), 1)

        # Too many failures -> 0 LLM calls
        many_log = '\n'.join(f'FAILED tests/test_a.py::test_{i}' for i in range(15))
        res_many = triage_old_test_failures(
            task_id='flask-01-2.0.1', task_spec=SPEC, log_text=many_log,
            test_source_loader=TEST_SOURCES.get, judge_caller=bad_judge, max_candidates=12,
        )
        self.assertFalse(res_many['all_obsolete'])
        self.assertEqual(len(calls), 1)

        # Fatal crash -> 0 LLM calls
        res_crash = triage_old_test_failures(
            task_id='flask-01-2.0.1', task_spec=SPEC,
            log_text='SyntaxError: invalid syntax\nFAILED tests/test_a.py::test_1',
            test_source_loader=TEST_SOURCES.get, judge_caller=bad_judge,
        )
        self.assertFalse(res_crash['all_obsolete'])
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
