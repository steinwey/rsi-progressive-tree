"""Offline unit and integration tests for the ReasoningBank + MaTTS (Parallel Scaling) baseline.

Covers:
1. configuration validation for ``configs/agent/zero-gt-matts.yaml`` and its benchmark
   harnesses, including rejection of protocol-breaking variants;
2. the physical Update-Before-Score ordering (memory snapshot on disk inside score());
3. a two-milestone chain where milestone 0's memory item is retrieved and injected into
   all five milestone 1 solver prompts;
4. post-hoc five-route official grading aggregating Pass@5 / Avg@5 / Submit@1;
5. checkpoint resume verification and integrity failures of the memory bank.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json, write_json
from rsi.core.config import apply_benchmark_execution, load_benchmark_config, load_config
from rsi.experiment.checkpoints import resume_request
from rsi.frameworks import matts

SECRET = 'SECRET_FORMAL_GRADER_TOKEN'
CHAIN_ID = 'pallets__click_test_L2'

DIFF_CORE = """diff --git a/src/click/core.py b/src/click/core.py
index 1111111..2222222 100644
--- a/src/click/core.py
+++ b/src/click/core.py
@@ -100,6 +100,9 @@ class Context:
     def lookup_default(self, name: str, call: bool = True):
-        return self.default_map.get(name)
+        value = self.default_map.get(name, Sentinel.UNSET)
+        if value is Sentinel.UNSET:
+            return None
+        return value
"""

DIFF_COMPLETION = """diff --git a/src/click/shell_completion.py b/src/click/shell_completion.py
index 3333333..4444444 100644
--- a/src/click/shell_completion.py
+++ b/src/click/shell_completion.py
@@ -10,4 +10,5 @@ import shlex
 def split_arg_string(string: str):
-    return string.split()
+    return shlex.split(string)
"""

TASK0_PROMPT = (
    'Implement this click project-evolution milestone as one coherent step.\n\n'
    'Milestone goal:\n- Hide `Sentinel.UNSET` values as `None` in `lookup_default()` '
    'in src/click/core.py'
)
TASK1_PROMPT = (
    'Implement this click project-evolution milestone as one coherent step.\n\n'
    'Milestone goal:\n- Preserve `lookup_default()` and `Sentinel.UNSET` masking in '
    'src/click/core.py, and fix `shlex.split` quoting in src/click/shell_completion.py'
)

SENTINEL_ITEM = {
    'title': 'Guard Sentinel.UNSET before returning defaults',
    'description': (
        'Applies whenever `lookup_default()` in src/click/core.py can hand an internal '
        'Sentinel.UNSET placeholder to a public caller.'
    ),
    'content': (
        'Resolve `lookup_default()` through `default_map` with Sentinel.UNSET as the '
        'explicit missing marker, convert that marker to None immediately before '
        'returning, and run the module pytest suite twice: once for the unset case and '
        'once for an explicitly stored None.'
    ),
    'outcome_type': 'success',
    'keywords': ['src/click/core.py', 'lookup_default', 'Sentinel.UNSET', 'default_map'],
}

COMPLETION_ITEM = {
    'title': 'Reuse shlex parsing for shell completion arguments',
    'description': (
        'Applies when shell completion argument splitting must preserve quoting in '
        'src/click/shell_completion.py.'
    ),
    'content': (
        'Parse completion input with `shlex.split` instead of whitespace splitting, then '
        're-run the completion tests with a quoted argument to confirm the behaviour is '
        'unchanged for unquoted input.'
    ),
    'outcome_type': 'contrast',
    'keywords': ['src/click/shell_completion.py', 'shlex.split', 'split_arg_string'],
}

REGRESSION_ITEM = {
    'title': 'Inventory call sites before editing a shared helper',
    'description': (
        'Applies whenever a milestone changes a helper that many modules already call.'
    ),
    'content': (
        'Grep the repository for every caller of the helper before editing it, classify '
        'those callers as internal or public, and only then decide whether the new '
        'behaviour belongs on the helper or in a wrapper.'
    ),
    'outcome_type': 'failure',
    'keywords': ['grep', 'call sites', 'public api'],
}


def _judge_reply(selected: int) -> dict:
    return {
        'best_rollout': selected,
        'best_reason': f'Route {selected} is the most complete and verified candidate patch.',
        'routes': [
            {
                'rollout': index,
                'proxy_success': True,
                'local_test_verified': True,
                'confidence': 'high',
                'reason': f'Route {index} applied a coherent patch and observed local pytest output.',
            }
            for index in range(5)
        ],
        'summary': 'All five routes converged on the same module; one is clearly more complete.',
    }


class MattsStubBackend:
    """Deterministic five-route backend recording when official grading happens."""

    events: list[tuple[str, str]] = []
    score_calls: list[tuple[str, int, str]] = []
    score_fn = None
    diffs: dict[str, str] = {}
    instances: list['MattsStubBackend'] = []

    def __init__(self, task, folder, config):
        self.task = task
        self.folder = Path(folder)
        self.config = config
        self.closed = False
        self.env = self
        self.rollout = int(self.folder.name.split('-')[-1]) if self.folder.name.startswith('rollout-') else 0
        MattsStubBackend.instances.append(self)

    def execute(self, action, cwd=''):
        command = action.get('command', '') if isinstance(action, dict) else str(action)
        if 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in command:
            return {'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n', 'returncode': 0}
        if 'pytest' in command:
            if self.rollout == 0:
                return {'output': '1 failed in 0.04s\nAssertionError: None case failed\n', 'returncode': 1}
            return {'output': '3 passed in 0.05s\n', 'returncode': 0}
        return {'output': 'ok\n', 'returncode': 0}

    def get_template_vars(self):
        return {'system': 'Linux', 'release': '6', 'version': '1', 'machine': 'x86_64'}

    def artifact(self):
        return MattsStubBackend.diffs.get(self.task['id'], DIFF_CORE)

    def score(self, artifact):
        task_dir = self.folder.parent
        MattsStubBackend.events.append(('formal_score', self.task['id']))
        MattsStubBackend.score_calls.append((self.task['id'], self.rollout, artifact))
        if MattsStubBackend.score_fn is not None:
            return MattsStubBackend.score_fn(self.task, self.rollout, task_dir, artifact)
        return {'success': True, 'hidden_marker': SECRET}

    def close(self):
        self.closed = True


class MattsModels:
    """Deterministic solver, zero-GT proxy judge and MaTTS self-contrast extractor."""

    def __init__(self, *, judge_by_task=None, items_by_task=None, fail_extract_tasks=()):
        self.judge_by_task = dict(judge_by_task or {})
        self.items_by_task = dict(items_by_task or {})
        self.fail_extract_tasks = set(fail_extract_tasks)
        self.all_prompts: list[str] = []
        self.extract_calls: list[tuple[str, dict, list[dict]]] = []
        self.judge_payloads: list[dict] = []
        self.judge_calls = 0

    def __call__(self, config):
        owner = self
        is_json = (config.get('response_format') or {}).get('type') == 'json_object'

        class Client:
            def __init__(self):
                self.n_calls = 0
                self.cost = 0.0
                self.deadline = None
                self.stream_log = None
                self._step = 0
                self.last_finish_reason = 'stop'
                self.config = type('Cfg', (), {'model_name': config.get('name', 'mock')})()

            def get_template_vars(self):
                return {'model_name': config.get('name', 'mock')}

            def query(self, messages):
                self.n_calls += 1
                system = str(messages[0].get('content') or '') if messages else ''
                owner.all_prompts.append('\n'.join(str(m.get('content') or '') for m in messages))
                if is_json and 'zero-ground-truth software engineering verifier' in system:
                    owner.judge_calls += 1
                    payload = json.loads(messages[1]['content'])
                    owner.judge_payloads.append(copy.deepcopy(payload))
                    MattsStubBackend.events.append(('proxy_judge', payload['task_id']))
                    reply = owner.judge_by_task.get(payload['task_id'], _judge_reply(0))
                    return {'content': json.dumps(reply)}
                if is_json and 'ReasoningBank memory extractor' in system:
                    payload = json.loads(messages[1]['content'])
                    task_id = payload['task_id']
                    owner.extract_calls.append((task_id, copy.deepcopy(payload), copy.deepcopy(messages)))
                    MattsStubBackend.events.append(('matts_extract', task_id))
                    if task_id in owner.fail_extract_tasks:
                        raise RuntimeError('transient extractor transport failure')
                    items = owner.items_by_task.get(task_id, [])
                    return {'content': json.dumps({
                        'reason': f'Contrasted the five visible routes of {task_id}.',
                        'items': items,
                    })}
                # Solver rollout turns: run a targeted test, then submit.
                self._step += 1
                if self._step == 1:
                    return {'content': 'Running targeted test.\n```bash\npytest tests/test_mod.py\n```'}
                return {'content': 'Done.\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```'}

            def stats(self):
                return {'calls': self.n_calls, 'input_tokens': 100 * self.n_calls,
                        'output_tokens': 25 * self.n_calls, 'cost_usd': 0.0}

        return Client()


def _base_task(task_id: str, index: int, prompt: str, length: int = 2) -> dict:
    return {
        'id': task_id,
        'benchmark': 'swe',
        'prompt': prompt,
        'instance': {'instance_id': task_id, 'repo': 'pallets/click'},
        'chain': {
            'id': CHAIN_ID,
            'index': index,
            'length': length,
            'source_instance_id': f'pallets__click_lc_{index:04d}',
        },
    }


def _two_tasks() -> list[dict]:
    return [
        _base_task('evo-matts-000', 0, TASK0_PROMPT),
        _base_task('evo-matts-001', 1, TASK1_PROMPT),
    ]


def _item_complete() -> dict:
    return {
        'id': 'mem-fixture-0001',
        'title': 'Guard Sentinel.UNSET before returning defaults',
        'description': 'Applies when lookup_default in src/click/core.py returns a sentinel.',
        'content': 'Convert Sentinel.UNSET to None before returning and run pytest.',
        'outcome_type': 'failure',
        'source_task_id': 'evo-matts-000',
        'milestone_index': 0,
        'scope_key': CHAIN_ID,
        'keywords': ['src/click/core.py', 'lookup_default'],
        'created_ts': 1.0,
    }


class MattsConfigTests(unittest.TestCase):
    def test_deepseek_1017_matts_solver_keeps_max_judge_and_extractor(self):
        cfg = load_config(ROOT / 'configs/agent/aligned-matts-deepseek-v41-flash-1017.yaml')
        self.assertEqual(cfg['model']['name'], 'deepseek-v4.1-flash-1017')
        self.assertFalse(cfg['model']['extra_body']['enable_thinking'])
        self.assertEqual(cfg['model']['temperature'], 0.7)
        self.assertEqual((cfg['rollouts'], cfg['rollout_workers']), (5, 5))
        for role in ('judge_model', 'skill_editor_model', 'skill_success_model', 'skill_error_model'):
            self.assertEqual(cfg[role]['name'], 'qwen3.8-max')

    def test_agent_config_encodes_the_zero_gt_matts_protocol(self):
        config = load_config(ROOT / 'configs/agent/zero-gt-matts.yaml')
        self.assertEqual(config['skill_update_method'], 'matts')
        self.assertEqual(config['model']['name'], 'qwen3.8-flash')
        self.assertEqual(config['model']['temperature'], 0.7)
        self.assertEqual(config['judge_model']['name'], 'qwen3.8-max')
        self.assertEqual(config['skill_editor_model']['name'], 'qwen3.8-max')
        self.assertEqual(config['skill_editor_model']['temperature'], 0.0)
        self.assertEqual(config['rollouts'], 5)
        self.assertEqual(config['execution_mode'], 'parallel')
        self.assertEqual(config['step_limit'], 100)
        self.assertTrue(config['online_zero_gt']['enabled'])
        self.assertEqual(config['online_zero_gt']['submission_policy'], 'proxy_best')
        self.assertTrue(config['online_zero_gt']['post_update_grade_all'])
        self.assertNotIn('progressive_tree', config)
        self.assertEqual(config['matts']['top_k'], 3)
        self.assertEqual(config['matts']['char_budget'], 3000)
        self.assertEqual(config['matts']['max_items_per_task'], 3)
        self.assertEqual(config['matts']['scope'], 'chain')

    def test_benchmark_configs_select_the_right_manifests_and_datasets(self):
        expected = {
            'sqlfluff10-specified-zero-gt-matts.yaml': (
                'tasks/sqlfluff-chain-10-specified.json',
                'evaluation-sqlfluff10-specified-b6b3d5057d6e5bb9.json',
            ),
            'click15-zero-gt-matts.yaml': (
                'tasks/click-chain-15.json',
                'evaluation-e77c3282aa468ee5.json',
            ),
        }
        for name, (tasks_path, dataset) in expected.items():
            options = load_benchmark_config(ROOT / 'configs/benchmark' / name)
            self.assertTrue(options['tasks'].endswith(tasks_path.replace('/', '\\')), msg=name)
            self.assertTrue(options['swe_dataset'].endswith(dataset), msg=name)
            self.assertFalse(options['fixed_skill'])
            config = load_config(options['config'])
            config['evolve'] = not options['fixed_skill']
            apply_benchmark_execution(config, options)
            self.assertEqual(config['execution_mode'], 'parallel', msg=name)
            self.assertEqual(config['rollouts'], 5, msg=name)
            self.assertEqual(config['skill_update_method'], 'matts', msg=name)

    def _mutated_config(self, directory: str, mutate) -> Path:
        raw = yaml.safe_load((ROOT / 'configs/agent/zero-gt-matts.yaml').read_text(encoding='utf-8'))
        mutate(raw)
        path = Path(directory) / 'variant.yaml'
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
        return path

    def test_invalid_protocol_configs_are_rejected(self):
        cases = [
            (
                'single-rollout execution',
                lambda raw: raw.update(rollouts=1, execution_mode='single'),
                'five parallel rollouts',
            ),
            (
                'progressive tree',
                lambda raw: raw.update(progressive_tree={'enabled': True, 'tree': 'tree.yaml'}),
                'progressive_tree',
            ),
            (
                'managed skill directory',
                lambda raw: raw.update(skill_directory={'schema': 1}),
                'skill_directory.schema 0',
            ),
            (
                'zero ground truth disabled',
                lambda raw: raw.update(online_zero_gt={'enabled': False}),
                'online_zero_gt.enabled',
            ),
            (
                'selector submission policy',
                lambda raw: raw.update(online_zero_gt={**raw['online_zero_gt'], 'submission_policy': 'selector'}),
                'proxy_best',
            ),
            (
                'single-route grading',
                lambda raw: raw.update(online_zero_gt={**raw['online_zero_gt'], 'post_update_grade_all': False}),
                'post_update_grade_all',
            ),
            (
                'unknown matts option',
                lambda raw: raw.update(matts={**raw['matts'], 'top_p': 0.9}),
                'Unknown matts settings',
            ),
            (
                'invalid top_k',
                lambda raw: raw.update(matts={**raw['matts'], 'top_k': 0}),
                'top_k',
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for label, mutate, message in cases:
                with self.subTest(label):
                    path = self._mutated_config(tmp, mutate)
                    with self.assertRaisesRegex(ValueError, message):
                        load_config(path)

    def test_settings_validation_and_zero_item_budget(self):
        settings = matts.matts_settings({'matts': {'max_items_per_task': 0}})
        self.assertEqual(settings['max_items_per_task'], 0)
        self.assertEqual(settings['top_k'], 3)
        bad_values = [
            ({'scope': 'globalish'}, 'matts.scope'),
            ({'min_score': 1.5}, 'min_score'),
            ({'dedupe_threshold': -0.1}, 'dedupe_threshold'),
            ({'bm25_weight': 0, 'keyword_weight': 0, 'path_weight': 0}, 'weights'),
            ({'max_items_per_task': -1}, 'max_items_per_task'),
            ({'fallback_on_invalid_json': 'yes'}, 'fallback_on_invalid_json'),
            ({'unknown': 1}, 'Unknown matts settings'),
        ]
        for block, message in bad_values:
            with self.subTest(block):
                with self.assertRaisesRegex(ValueError, message):
                    matts.matts_settings({'matts': block})
        with self.assertRaisesRegex(ValueError, 'must be a mapping'):
            matts.matts_settings({'matts': []})


class MattsMemoryUnitTests(unittest.TestCase):
    def test_snapshot_store_is_immutable_and_hash_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            empty = matts.materialize_matts(output, [])
            self.assertEqual(empty, matts.items_digest([]))
            self.assertEqual(matts.load_matts_items(output, empty), [])
            self.assertEqual(matts.materialize_matts(output, []), empty)

            item = _item_complete()
            version = matts.materialize_matts(output, [item])
            self.assertNotEqual(version, empty)
            self.assertEqual(matts.load_matts_items(output, version), [item])
            snapshot = output / 'matts' / 'versions' / f'{version}.json'
            self.assertTrue(snapshot.is_file())

            state, current = matts.ensure_matts_store(output, {})
            self.assertEqual(current, empty)
            matts.publish_matts(output, {'current_matts_version': version})
            self.assertEqual(read_json(output / 'matts' / 'current.json')['count'], 1)
            lines = (output / 'matts' / 'items.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 1)

            payload = read_json(snapshot)
            payload['items'][0]['title'] = 'tampered title'
            write_json(snapshot, payload)
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                matts.load_matts_items(output, version)

    def test_retrieval_uses_bm25_plus_identifier_and_path_coverage(self):
        relevant = _item_complete() | {'id': 'mem-relevant'}
        unrelated = {
            **_item_complete(),
            'id': 'mem-unrelated',
            'title': 'Regenerate the Sphinx documentation theme',
            'description': 'Applies when docs/conf.py theme settings are stale.',
            'content': 'Rebuild the documentation theme and check rendered HTML output.',
            'keywords': ['docs/conf.py', 'sphinx', 'theme'],
        }
        query = matts.extract_query(TASK1_PROMPT)
        self.assertIn('src/click/core.py', query['file_hints'])
        self.assertIn('lookup_default', query['symbols'])

        settings = matts.matts_settings({})
        selected, diagnostics = matts.retrieve_items(query, [unrelated, relevant], settings)
        self.assertEqual([item['id'] for item in selected], ['mem-relevant'])
        by_id = {entry['item_id']: entry for entry in diagnostics}
        self.assertEqual(by_id['mem-relevant']['s_path'], 1.0)
        self.assertGreater(by_id['mem-relevant']['s_keyword'], 0.5)
        self.assertLess(by_id['mem-unrelated']['score'], by_id['mem-relevant']['score'])

        strict = matts.matts_settings({'matts': {'min_score': 0.99}})
        self.assertEqual(matts.retrieve_items(query, [unrelated, relevant], strict), ([], diagnostics))

        top_one = matts.matts_settings({'matts': {'top_k': 1}})
        selected_one, _ = matts.retrieve_items(query, [unrelated, relevant], top_one)
        self.assertEqual([item['id'] for item in selected_one], ['mem-relevant'])

        other_scope = _item_complete() | {'id': 'mem-other', 'scope_key': 'other__repo_L2'}
        self.assertEqual(
            [item['id'] for item in matts.scope_items([relevant, other_scope], 'chain', CHAIN_ID)],
            ['mem-relevant'],
        )
        self.assertEqual(len(matts.scope_items([relevant, other_scope], 'global', CHAIN_ID)), 2)

    def test_rendering_respects_char_budget(self):
        items = [
            _item_complete()
            | {'id': f'mem-{index}', 'content': 'Verify the guardrail with targeted pytest. ' * 40}
            for index in range(5)
        ]
        rendered, included = matts.render_memory_block(items, char_budget=900)
        self.assertTrue(included)
        self.assertLessEqual(len(rendered), 900)
        self.assertIn(matts.MEMORY_BLOCK_OPEN, rendered)
        self.assertIn(matts.MEMORY_BLOCK_CLOSE, rendered)
        self.assertIn('remains authoritative', rendered)
        self.assertEqual(matts.render_memory_block([], char_budget=900), ('', []))

    def test_extraction_rejects_literal_patches_and_dedupes_known_lessons(self):
        task = _base_task('evo-matts-000', 0, TASK0_PROMPT)
        literal = {
            'title': 'Patched lookup_default',
            'description': 'Copy of the winning patch.',
            'content': DIFF_CORE,
            'outcome_type': 'success',
            'keywords': ['lookup_default'],
        }
        accepted, dropped, reason = matts.validate_extraction_reply(
            {'reason': 'contrast', 'items': [literal]},
            task=task, scope_key=CHAIN_ID, max_items=3, created_ts=1.0,
        )
        self.assertEqual(accepted, [])
        self.assertEqual(reason, 'contrast')
        self.assertTrue(any(item['reason'].startswith('banned_marker') for item in dropped))

        accepted, dropped, _ = matts.validate_extraction_reply(
            {'reason': 'contrast', 'items': [
                {'title': '', 'description': 'x', 'content': 'y', 'outcome_type': 'success'},
                {'title': 't', 'description': 'd', 'content': 'c', 'outcome_type': 'unknown'},
                SENTINEL_ITEM,
                COMPLETION_ITEM,
            ]},
            task=task, scope_key=CHAIN_ID, max_items=1, created_ts=1.0,
        )
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]['title'], SENTINEL_ITEM['title'])
        self.assertEqual(accepted[0]['source_task_id'], 'evo-matts-000')
        self.assertEqual(accepted[0]['scope_key'], CHAIN_ID)
        self.assertEqual(set(accepted[0]), set(matts.ITEM_FIELDS))
        self.assertTrue(any('over_max_items' in item['reason'] for item in dropped))

        existing = [accepted[0]]
        duplicate = {**accepted[0], 'id': 'mem-duplicate', 'created_ts': 2.0}
        fresh = matts.validate_extraction_reply(
            {'reason': 'contrast', 'items': [COMPLETION_ITEM]},
            task=task, scope_key=CHAIN_ID, max_items=1, created_ts=2.0,
        )[0][0]
        merged, deduped = matts.merge_memory_items(existing, [duplicate, fresh], threshold=0.85)
        self.assertEqual([item['id'] for item in merged], [fresh['id']])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]['existing_id'], existing[0]['id'])


class MattsZeroGtChainTests(unittest.TestCase):
    def setUp(self):
        MattsStubBackend.events = []
        MattsStubBackend.score_calls = []
        MattsStubBackend.score_fn = None
        MattsStubBackend.instances = []
        MattsStubBackend.diffs = {
            'evo-matts-000': DIFF_CORE,
            'evo-matts-001': DIFF_COMPLETION,
        }
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'run'
        self.config = load_config(ROOT / 'configs/agent/zero-gt-matts.yaml')

    def _run(self, tasks, models, *, resume=False, output=None):
        with patch('rsi.agent.runner.functional_gate', return_value={'passed': True}):
            return run_experiment(
                tasks, self.config, output or self.output, resume=resume,
                backend_factory=MattsStubBackend, model_factory=models,
            )

    def test_update_before_score_physical_ordering(self):
        task = _base_task('evo-matts-000', 0, TASK0_PROMPT, length=1)
        models = MattsModels(
            judge_by_task={'evo-matts-000': _judge_reply(0)},
            items_by_task={'evo-matts-000': [SENTINEL_ITEM]},
        )
        observed: list[dict] = []
        run_dir = self.output

        def verify_timing(current_task, rollout, task_dir, artifact):
            # Everything below must already be committed BEFORE handle.score() is invoked.
            proxy_path = task_dir / 'proxy-supervision.json'
            items_path = task_dir / 'matts' / 'items.json'
            self.assertTrue(proxy_path.is_file(), msg='proxy supervision must precede scoring')
            self.assertTrue(items_path.is_file(), msg='matts/items.json must precede scoring')
            items = read_json(items_path)
            self.assertEqual(items['status'], 'completed')
            self.assertEqual(len(items['items']), 1)
            self.assertNotEqual(items['after_version'], items['before_version'])
            snapshot = run_dir / 'matts' / 'versions' / f"{items['after_version']}.json"
            self.assertTrue(snapshot.is_file(), msg='new memory snapshot must precede scoring')
            self.assertEqual(len(read_json(snapshot)['items']), 1)
            observed.append({'rollout': rollout, 'after_version': items['after_version']})
            return {'success': rollout in (0, 2), 'hidden_marker': SECRET}

        MattsStubBackend.score_fn = verify_timing
        reports = self._run([task], models)

        self.assertEqual(len(observed), 5)
        self.assertEqual(len({entry['after_version'] for entry in observed}), 1)
        checkpoint = read_json(self.output / 'checkpoint.json')
        self.assertEqual(checkpoint['current_matts_version'], observed[0]['after_version'])
        self.assertEqual(len(checkpoint['completed']), 1)
        self.assertEqual(
            [event[0] for event in MattsStubBackend.events],
            ['proxy_judge', 'matts_extract', 'formal_score', 'formal_score', 'formal_score',
             'formal_score', 'formal_score'],
        )
        for prompt in models.all_prompts:
            self.assertNotIn(SECRET, prompt)
        report = reports[0]
        self.assertEqual(report['phase'], 'online_eval')
        self.assertEqual(report['graded_rollouts'], [0, 1, 2, 3, 4])
        update = read_json(self.output / 'evo-matts-000' / 'update.json')
        self.assertEqual(update['decision'], 'matts_updated')
        self.assertEqual(update['matts_added'], 1)
        self.assertTrue(update['update_completed_before_scoring'])
        self.assertFalse(update['ground_truth_used'])
        self.assertFalse(update['matts_ground_truth_used'])
        self.assertTrue((self.output / 'evo-matts-000' / 'matts' / 'extract.request.json').is_file())
        self.assertTrue((self.output / 'evo-matts-000' / 'matts' / 'extract.response.json').is_file())
        usage = read_json(self.output / 'evo-matts-000' / 'matts' / 'usage.json')
        self.assertEqual(usage['total']['calls'], 1)
        extractor_payload = models.extract_calls[0][1]
        self.assertEqual(extractor_payload['task_id'], 'evo-matts-000')
        self.assertEqual(len(extractor_payload['rollouts']), 5)
        self.assertEqual(len(extractor_payload['proxy_verdicts']), 5)
        self.assertTrue(all(v['proxy_success'] for v in extractor_payload['proxy_verdicts']))
        self.assertNotIn(SECRET, json.dumps(extractor_payload))

    def test_memory_is_retrieved_and_injected_into_all_five_routes(self):
        tasks = _two_tasks()
        models = MattsModels(
            judge_by_task={'evo-matts-000': _judge_reply(0), 'evo-matts-001': _judge_reply(1)},
            items_by_task={
                'evo-matts-000': [SENTINEL_ITEM, COMPLETION_ITEM],
                'evo-matts-001': [REGRESSION_ITEM],
            },
        )

        def scores(current_task, rollout, task_dir, artifact):
            passing = {'evo-matts-000': (0, 2), 'evo-matts-001': (1, 3)}
            return {'success': rollout in passing[current_task['id']], 'hidden_marker': SECRET}

        MattsStubBackend.score_fn = scores
        reports = self._run(tasks, models)

        # Cold start: milestone 0 has no prior memory.
        first = read_json(self.output / 'evo-matts-000' / 'matts' / 'retrieval.json')
        self.assertEqual(first['candidate_count'], 0)
        self.assertFalse(first['injected'])
        self.assertEqual(first['rendered_chars'], 0)

        # Milestone 1 retrieves milestone 0's items and injects them into every route.
        second = read_json(self.output / 'evo-matts-001' / 'matts' / 'retrieval.json')
        self.assertTrue(second['injected'])
        self.assertGreaterEqual(second['candidate_count'], 2)
        self.assertLessEqual(second['rendered_chars'], 3000)
        self.assertIn(SENTINEL_ITEM['title'], second['rendered_memory'])
        stored_items = read_json(self.output / 'evo-matts-000' / 'matts' / 'items.json')['items']
        self.assertEqual(len(stored_items), 2)
        self.assertTrue(set(second['selected_item_ids']).issubset({item['id'] for item in stored_items}))

        for rollout in range(5):
            trajectory = read_json(self.output / 'evo-matts-001' / f'rollout-{rollout}' / 'trajectory.json')
            user_prompt = next(message['content'] for message in trajectory['messages']
                               if message['role'] == 'user')
            self.assertIn(matts.MEMORY_BLOCK_OPEN, user_prompt)
            self.assertIn(SENTINEL_ITEM['title'], user_prompt)
            self.assertIn(TASK1_PROMPT, user_prompt)

        # The proxy judge keeps judging the original milestone, never the injected advice.
        judge_task1 = next(payload for payload in models.judge_payloads
                           if payload['task_id'] == 'evo-matts-001')
        self.assertEqual(judge_task1['task'], TASK1_PROMPT)
        self.assertNotIn(matts.MEMORY_BLOCK_OPEN, judge_task1['task'])

        # The bank is append-only and the base Skill document was never touched.
        state, _, _ = resume_request(self.output)
        self.assertEqual(state['initial_skill_version'], state['current_skill_version'])
        versions = sorted((self.output / 'matts' / 'versions').glob('*.json'))
        self.assertGreaterEqual(len(versions), 3)
        lines = (self.output / 'matts' / 'items.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(read_json(self.output / 'matts' / 'current.json')['count'], 3)

        # Pass@5 / Avg@5 / Submit@1 use exactly the PT-Online aggregation path.
        self.assertEqual([report['pass_at_k'] for report in reports], [True, True])
        self.assertEqual([report['route_pass_count'] for report in reports], [2, 2])
        self.assertEqual([report['success'] for report in reports], [True, True])
        self.assertEqual([report['selected'] for report in reports], [0, 1])
        audit = read_json(self.output / 'evo-matts-001' / 'proxy-supervision-audit.json')
        self.assertEqual(audit['selected_rollout'], 1)
        self.assertEqual(audit['route_pass_count'], 2)
        self.assertEqual(audit['route_count'], 5)
        self.assertTrue(audit['pass_at_k'])
        metrics = read_json(self.output / 'metrics.json')
        self.assertEqual(metrics['pass_at_k_accuracy'], 1.0)
        self.assertAlmostEqual(metrics['avg_route_accuracy'], 0.4)
        self.assertEqual(metrics['accuracy'], 1.0)
        self.assertEqual(metrics['tasks'], 2)
        for task_id in ('evo-matts-000', 'evo-matts-001'):
            summary = read_json(self.output / task_id / 'summary.json')
            self.assertEqual(summary['framework'], 'matts')
            self.assertEqual(summary['graded_rollouts'], [0, 1, 2, 3, 4])

    def test_resume_replays_memory_chain_and_detects_tampering(self):
        tasks = _two_tasks()
        models = MattsModels(
            judge_by_task={'evo-matts-000': _judge_reply(0), 'evo-matts-001': _judge_reply(1)},
            items_by_task={
                'evo-matts-000': [SENTINEL_ITEM],
                'evo-matts-001': [REGRESSION_ITEM],
            },
            fail_extract_tasks={'evo-matts-001'},
        )
        with self.assertRaisesRegex(RuntimeError, 'transient extractor transport failure'):
            self._run(tasks, models)

        state, _, _ = resume_request(self.output)
        self.assertEqual(len(state['completed']), 1)
        self.assertEqual(len(matts.load_matts_items(self.output, state['current_matts_version'])), 1)
        self.assertTrue((self.output / 'evo-matts-000' / 'matts' / 'items.json').is_file())
        failed_update = read_json(self.output / 'evo-matts-001' / 'update.json')
        self.assertEqual(failed_update['decision'], 'update_error')
        self.assertIn('transient extractor transport failure', failed_update['error'])

        # Resume finishes milestone 1 without duplicating milestone 0's item.
        models.fail_extract_tasks.clear()
        reports = self._run(tasks, models, resume=True)
        self.assertEqual(len(reports), 2)
        state, _, _ = resume_request(self.output)
        self.assertEqual(len(state['completed']), 2)
        items = matts.load_matts_items(self.output, state['current_matts_version'])
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]['title'], SENTINEL_ITEM['title'])
        self.assertEqual(items[1]['title'], REGRESSION_ITEM['title'])
        self.assertEqual(len(list((self.output / 'attempts').iterdir())), 1)

        # A corrupted pointer must be rejected by the resume audit.
        checkpoint = read_json(self.output / 'checkpoint.json')
        original = checkpoint['current_matts_version']
        checkpoint['current_matts_version'] = 'f' * 16
        write_json(self.output / 'checkpoint.json', checkpoint)
        with self.assertRaisesRegex(ValueError, 'pointer mismatch'):
            resume_request(self.output)
        checkpoint['current_matts_version'] = original
        write_json(self.output / 'checkpoint.json', checkpoint)

        # A missing immutable snapshot must be reported instead of silently ignored.
        snapshot = self.output / 'matts' / 'versions' / f'{original}.json'
        payload = read_json(snapshot)
        snapshot.unlink()
        with self.assertRaisesRegex(ValueError, 'Missing ReasoningBank memory snapshot'):
            resume_request(self.output)
        write_json(snapshot, payload)
        state, _, _ = resume_request(self.output)
        self.assertEqual(len(state['completed']), 2)

    def test_frozen_matts_run_is_rejected_before_any_work(self):
        config = copy.deepcopy(self.config)
        config['evolve'] = False
        task = _base_task('evo-matts-000', 0, TASK0_PROMPT, length=1)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'frozen'
            with self.assertRaisesRegex(ValueError, 'requires evolve: true'):
                run_experiment([task], config, output,
                               backend_factory=MattsStubBackend, model_factory=MattsModels())
            self.assertFalse(output.exists())

    def test_zero_item_budget_keeps_the_bank_unchanged(self):
        config = copy.deepcopy(self.config)
        config['matts']['max_items_per_task'] = 0
        self.config = config
        task = _base_task('evo-matts-000', 0, TASK0_PROMPT, length=1)
        models = MattsModels(judge_by_task={'evo-matts-000': _judge_reply(0)},
                             items_by_task={'evo-matts-000': [SENTINEL_ITEM]})
        self._run([task], models)

        self.assertEqual(models.extract_calls, [])
        update = read_json(self.output / 'evo-matts-000' / 'update.json')
        self.assertEqual(update['decision'], 'matts_no_changes')
        self.assertEqual(update['matts_added'], 0)
        self.assertEqual(update['before_matts_version'], update['after_matts_version'])
        state, _, _ = resume_request(self.output)
        self.assertEqual(state['current_matts_version'], matts.items_digest([]))
        self.assertEqual(matts.load_matts_items(self.output, state['current_matts_version']), [])


if __name__ == '__main__':
    unittest.main()
