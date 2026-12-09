import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from rsi.agent.runner import run_experiment
from rsi.core.common import read_json
from rsi.expansion.mechanism import Mechanism
from rsi.expansion.skill_refinement import FEEDBACK_PROMPT, MERGE_PROMPT, REWRITE_PROMPT, refine_candidate
from rsi.expansion.pipeline import _phase_record
from rsi.expansion.tree_learning import _candidate_expansion_context, run_progressive_asymmetric
from rsi.skills.progressive_tree import (
    SkillTree, TreeNode, candidate_texts, content_version, dump_tree_version, load_tree,
    materialize_open_leaf,
)
from test_progressive_success_tree import (
    Scenario, SuccessTreeBackend, SuccessTreeModels, _fake_evolve, _seed,
)
from test_progressive_trace2skill_first import (
    _fake_model_factory, _general_seed, _make_config, _make_fake_evolve, _make_rollouts_and_scores,
    _make_skill, _make_solve_result, _make_task,
)


def _feedback(field, evidence_ref, *, decision='revise'):
    return {'decision': decision, 'findings': [
        {'field': field, 'issue': 'The scope is too broad.', 'evidence_refs': [evidence_ref],
         'edit': 'Limit the rule to the demonstrated case.'},
    ]}


class RefinementModels:
    def __init__(self, feedback, changes=None, other_models=None, *, merge_review=None):
        self.feedback = feedback
        self.changes = changes
        self.other_models = other_models
        self.merge_review = merge_review
        self.requests = []

    def __call__(self, config):
        if config.get('response_format') != {'type': 'json_object'} and self.other_models:
            return self.other_models(config)
        owner = self

        class Refiner:
            calls = 0

            def query(self, messages):
                prompt = messages[0]['content']
                payload = json.loads(messages[1]['content'])
                self.calls += 1
                owner.requests.append((prompt, payload))
                if prompt == FEEDBACK_PROMPT:
                    result = owner.feedback(payload) if callable(owner.feedback) else owner.feedback
                elif prompt == MERGE_PROMPT:
                    result = owner.merge_review
                else:
                    result = {'changes': owner.changes}
                return {'content': json.dumps(result)}

            def stats(self):
                return {'calls': self.calls, 'input_tokens': self.calls * 11, 'output_tokens': self.calls * 7}

        return Refiner()


class SkillSelfRefineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mechanism = Mechanism(
            'mech-example', 'task-0', 'demo/repo', 'configuration',
            'Applies when choosing a parameter default.', 'Ignore an explicit default.',
            'Preserve explicit file defaults.', 'Run the option regression.',
            'Applies to the demonstrated code path.', '- **File defaults:** preserve explicit values.',
            excluded_files=['src/options.py'], excluded_symbols=['resolve_default'],
        )
        root = TreeNode('l0-root', 0, 'contract', 'Workflow', 'Inspect current behavior.')
        leaf = TreeNode('l2-file', 2, 'skill', 'File defaults', 'Preserve explicit file defaults.',
                        premise='Applies when choosing a parameter default.',
                        operation='Preserve explicit file defaults.', verification='Run the option regression.')
        self.tree = SkillTree('demo-tree', root.id, {root.id: root, leaf.id: leaf}, 'seed')
        self.config = {'progressive_tree': {'self_refine': {'enabled': True}},
                       'skill_editor_model': {'name': 'qwen3.8-max'}}
        self.receipt = self.root / 'refine.json'

    def _run(self, model, **options):
        return refine_candidate(
            self.mechanism, tree=self.tree, config=self.config,
            evidence={'passing_patch': 'Preserve the configured file default when priorities collide.'},
            model_factory=model, receipt_path=self.receipt, **options,
        )

    def test_rewrite_is_two_calls_and_preserves_expansion_constraints(self):
        new_rule = 'Preserve explicit file defaults when priorities collide.'
        model = RefinementModels(_feedback('invariant_behavior', 'passing_patch'),
                                 {'invariant_behavior': new_rule})
        revised = self._run(model)
        self.assertEqual([prompt for prompt, _ in model.requests], [FEEDBACK_PROMPT, REWRITE_PROMPT])
        self.assertEqual(model.requests[0][1]['tree_context']['related_leaves'][0]['id'], 'l2-file')
        self.assertEqual(model.requests[1][1]['feedback'], model.feedback)
        self.assertEqual(revised.invariant_behavior, new_rule)
        self.assertIn(new_rule, revised.candidate_skill_bullet)
        self.assertNotEqual(revised.mechanism_id, self.mechanism.mechanism_id)
        self.assertEqual(revised.excluded_files, self.mechanism.excluded_files)
        self.assertEqual(revised.excluded_symbols, self.mechanism.excluded_symbols)
        self.assertEqual(read_json(self.receipt)['usage'], {'calls': 2, 'input_tokens': 22, 'output_tokens': 14})

    def test_missing_evidence_or_unapproved_edit_keeps_original(self):
        for model, expected_calls in (
            (RefinementModels(_feedback('check', 'missing')), 1),
            (RefinementModels(_feedback('check', 'passing_patch'),
                              {'excluded_files': 'Remove the expansion exclusion.'}), 2),
        ):
            with self.subTest(calls=expected_calls):
                self.assertIs(self._run(model), self.mechanism)
                self.assertEqual(len(model.requests), expected_calls)
                self.assertEqual(read_json(self.receipt)['decision'], 'keep')
                self.assertIn('error', read_json(self.receipt))

    def test_sibling_ref_derived_bullet_and_long_rewrite_succeed(self):
        # Reproduces Flask #2 (sibling_candidate ref) and Flask #3 (candidate_skill_bullet + >1800 chars)
        fb = {'decision': 'revise', 'findings': [
            {'field': 'invariant_behavior', 'issue': 'Add detail from sibling comparison.',
             'evidence_refs': ['passing_patch', 'sibling_candidate'], 'edit': 'Refine rule.'},
        ]}
        long_rule = ('Preserve explicit file defaults across nested layers and validate ordering. ' * 40).strip()
        model = RefinementModels(fb, {
            'invariant_behavior': long_rule,
            'candidate_skill_bullet': '- **File defaults:** auto-derived duplicate field',
            'trigger_conditions': self.mechanism.trigger_conditions,  # verbatim unchanged echo
        })
        revised = self._run(model, sibling_candidate={'title': 'Sibling failure leaf'})
        self.assertEqual(read_json(self.receipt)['decision'], 'revise')
        self.assertNotIn('error', read_json(self.receipt))
        self.assertLessEqual(len(revised.invariant_behavior), 2200)
        self.assertNotEqual(revised.mechanism_id, self.mechanism.mechanism_id)

    def test_only_the_tree_context_arm_can_skip_a_retrieved_duplicate(self):
        decision = _feedback('invariant_behavior', 'l2-file', decision='duplicate')
        decision['duplicate_of'] = 'l2-file'
        premise, operation, check = candidate_texts(self.mechanism)
        self.tree.nodes['l2-file'] = replace(
            self.tree.nodes['l2-file'], premise=premise, operation=operation, verification=check,
        )
        self.assertIsNone(self._run(RefinementModels(decision)))
        self.assertEqual(read_json(self.receipt)['decision'], 'duplicate')
        self.config['progressive_tree']['self_refine']['use_tree_context'] = False
        model = RefinementModels(decision)
        self.assertIs(self._run(model), self.mechanism)
        self.assertNotIn('tree_context', model.requests[0][1])

    def test_duplicate_review_does_not_discard_an_uncovered_check(self):
        decision = _feedback('check', 'l2-file', decision='duplicate') | {'duplicate_of': 'l2-file'}
        review = {
            'decision': 'keep_existing', 'reason': 'The old leaf covers the operation.',
            'evidence_refs': ['passing_patch'],
            'coverage': {'trigger': 'covered', 'operation': 'covered', 'check': 'new'},
        }
        model = RefinementModels(decision, merge_review=review)
        self.assertIs(self._run(model, verification_tier='success_trace'), self.mechanism)
        self.assertEqual([prompt for prompt, _ in model.requests], [FEEDBACK_PROMPT, MERGE_PROMPT])
        self.assertIn('coverage assessment', read_json(self.receipt)['error'])

    def test_weaker_diagnostic_does_not_overwrite_a_success_leaf(self):
        leaf = replace(self.tree.nodes['l2-file'],
                       provenance={'verification_tier': 'success_trace'},
                       calibration={'provisional': True, 'cross_path_verified': False})
        self.tree.nodes[leaf.id] = leaf
        current = content_version(leaf.premise, leaf.operation, leaf.verification)
        decision = _feedback('check', leaf.id, decision='duplicate') | {'duplicate_of': leaf.id}
        review = {
            'decision': 'merge', 'reason': 'Add the new regression check.',
            'evidence_refs': ['passing_patch'],
            'coverage': {'trigger': 'covered', 'operation': 'covered', 'check': 'new'},
            'changes': {},
        }
        model = RefinementModels(decision, merge_review=review)
        self.assertIs(self._run(model, accepted_leaves={leaf.id: current}, verification_tier='origin_pass'),
                      self.mechanism)
        self.assertNotIn('merged_into', read_json(self.receipt))

    def test_expansion_hint_is_archived_in_both_arms_and_used_only_when_enabled(self):
        receipt = self.root / 'skill-self-refine' / 'failure.json'
        hint = {'condition_change': 'Use an explicit file default in another parser.',
                'rationale': 'The same precedence applies across parser entry points.',
                'observable_signal': 'The explicit default takes priority when both are present.'}
        model = RefinementModels({'decision': 'keep', 'findings': [], 'expansion_hint': hint})
        result = refine_candidate(
            self.mechanism, tree=self.tree, config=self.config,
            evidence={'source': 'A passing patch preserved explicit file defaults.'},
            model_factory=model, receipt_path=receipt, request_expansion_hint=True,
        )
        self.assertIs(result, self.mechanism)
        self.assertEqual(read_json(receipt)['expansion_hint'], hint)
        self.assertIsNone(_candidate_expansion_context(self.config, self.root, None))
        self.config['progressive_tree']['self_refine']['use_expansion_hint'] = True
        self.assertEqual(_candidate_expansion_context(self.config, self.root, None),
                         [{'source': 'current_candidate', **hint}])

    def test_variant_grade_matches_file_selector_to_completed_nearby_tests(self):
        log = 'NEARBY_RC=0\nNEARBY_COMPLETE=1\n'
        rows = [{'nodeid': 'tests/test_options.py::test_default[one]', 'outcome': 'passed'}]
        self.assertIsNone(_phase_record(log, 'NEARBY', rows, ['tests/test_options.py']))
        self.assertEqual(_phase_record(log, 'NEARBY', rows, ['tests/test_option.py']),
                         'execution_record_missing')

    def test_success_refine_writes_a_provisional_leaf_and_counts_usage(self):
        tree_path = self.root / 'success.yaml'
        _seed(tree_path)
        config = _make_config(tree_path)
        config['progressive_tree']['success_to_tree'] = True
        config['progressive_tree']['self_refine'] = {'enabled': True}
        config['model']['name'] = 'solver'
        Scenario.mode = 'all-pass'
        Scenario.editor_style = 'bullet'
        task = {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Solve task zero'}
        output = self.root / 'success'
        trigger = 'Apply when raw input will be normalized downstream.'
        model = RefinementModels(_feedback('trigger_conditions', 'passing_patch_0'),
                                 {'trigger_conditions': trigger}, SuccessTreeModels())
        with patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve):
            reports = run_experiment([task], config, output,
                                     backend_factory=SuccessTreeBackend, model_factory=model)
        update = read_json(output / 'task-0' / 'update.json')
        self.assertEqual(update['skill_self_refine'], {
            'decisions': {'success': 'revise'},
            'usage': {'calls': 2, 'input_tokens': 22, 'output_tokens': 14},
        })
        self.assertEqual(reports[0]['tokens'], reports[0]['input_tokens'] + reports[0]['output_tokens'])
        tree = load_tree(output / 'trees' / 'versions' / f"{update['after_tree_version']}.yaml")
        leaf = tree.nodes[update['success_tree_leaf']['leaf_id']]
        self.assertIn(trigger, leaf.premise)
        self.assertIn(trigger, leaf.summary)
        self.assertEqual(leaf.calibration, {'provisional': True, 'cross_path_verified': False})

    def test_success_duplicate_versions_the_existing_leaf_without_adding_another(self):
        tree_path = self.root / 'success.yaml'
        _seed(tree_path)
        config = _make_config(tree_path)
        config['progressive_tree']['success_to_tree'] = True
        config['progressive_tree']['self_refine'] = {'enabled': True}
        config['model']['name'] = 'solver'
        Scenario.mode = 'all-pass'
        Scenario.editor_style = 'bullet'
        tasks = [{'id': f'task-{i}', 'benchmark': 'swe', 'prompt': f'Inspect parsed nodes {i}.'}
                 for i in range(2)]
        output = self.root / 'merged'
        old_text = 'Inspect the raw parsed structure only after normalization has finished.'
        merged_check = 'Verify that both raw parsed data and the normalized result retain the expected value.'

        def feedback(payload):
            candidates = payload['tree_context']['related_leaves']
            target = next((node for node in candidates if node['id'].startswith('l2-mech-')), None)
            if target is None:
                return _feedback('invariant_behavior', 'passing_patch_0')
            return _feedback('check', 'unresolved_advisory_ref', decision='duplicate') | {
                'duplicate_of': target['id'],
            }

        model = RefinementModels(feedback, {'invariant_behavior': old_text}, SuccessTreeModels(),
                                 merge_review={
                                     'decision': 'merge', 'evidence_refs': ['passing_patch_0'],
                                     'reason': 'Correct the inspection order and check both results.',
                                     'coverage': {'trigger': 'covered', 'operation': 'conflict', 'check': 'new'},
                                     'changes': {'check': merged_check},
                                 })
        with patch('rsi.agent.runner.evolve_skill', side_effect=_fake_evolve):
            run_experiment(tasks, config, output, backend_factory=SuccessTreeBackend, model_factory=model)

        before, after = [read_json(output / task['id'] / 'update.json') for task in tasks]
        leaf_id = before['success_tree_leaf']['leaf_id']
        self.assertEqual(after['success_tree_leaf']['leaf_id'], leaf_id)
        self.assertEqual(set(after['accepted_leaves']), {leaf_id})
        self.assertNotEqual(before['accepted_leaves'][leaf_id], after['accepted_leaves'][leaf_id])
        self.assertTrue(after['success_tree_leaf']['revised'])
        self.assertEqual(after['skill_self_refine']['decisions'], {'success': 'merge'})
        previous, current = [
            load_tree(output / 'trees' / 'versions' / f"{update['after_tree_version']}.yaml")
            for update in (before, after)
        ]
        self.assertEqual(previous.nodes[previous.root].children, current.nodes[current.root].children)
        self.assertIn(old_text, previous.nodes[leaf_id].operation)
        self.assertNotIn(old_text, current.nodes[leaf_id].operation)
        self.assertIn(f'NODE_BODY {leaf_id}\n', current.nodes[leaf_id].operation)
        self.assertEqual(current.nodes[leaf_id].verification, merged_check)
        self.assertEqual(current.nodes[leaf_id].provenance['source_task_id'], 'task-1')
        self.assertEqual(current.nodes[leaf_id].provenance['self_refine_previous_version'],
                         before['accepted_leaves'][leaf_id])

    def test_failure_refine_reaches_variant_solver_before_three_evidence_gate(self):
        tree_path = self.root / 'failure.yaml'
        _general_seed(tree_path)
        skill = _make_skill(self.root / 'skill')
        output = self.root / 'failure'
        task = _make_task()
        folder = output / task['id']
        folder.mkdir(parents=True)
        config = _make_config(tree_path)
        config['progressive_tree']['self_refine'] = {'enabled': True}
        results, scores, supervision = _make_rollouts_and_scores()
        trigger = 'Apply when the repository config file specifies priority.'
        model = RefinementModels(_feedback('trigger_conditions', 'analysis_report'),
                                 {'trigger_conditions': trigger}, _fake_model_factory([]))

        def solve(_config, _skill, mechanism, _variant, _folder, _model, _backend, _tree):
            self.assertEqual(mechanism.trigger_conditions, trigger)
            return _make_solve_result(opened=True, action_matched=True, tests_status='supported', mechanism=mechanism)

        with patch('rsi.expansion.tree_learning._solve_open_root', side_effect=solve):
            _, result = run_progressive_asymmetric(
                task, results, scores, skill, config, folder, output,
                model_factory=model, backend_factory=None, supervision=supervision,
                prepared_evidence=([], []), evolve=_make_fake_evolve(pass_rollouts=[1], calls_log=[]),
                tree_path=tree_path, accepted_leaves={},
            )
        self.assertEqual(result['decision'], 'open_leaf_accepted')
        self.assertEqual(read_json(folder / 'expansion' / 'mechanism.json')['trigger_conditions'], trigger)
        tree = load_tree(output / 'trees' / 'versions' / f"{result['version']}.yaml")
        leaf = tree.nodes[result['leaf']['leaf_id']]
        self.assertIn(trigger, leaf.premise)
        self.assertTrue(leaf.calibration['cross_path_verified'])

    def test_origin_pass_pipeline_refines_without_expansion(self):
        tree_path = self.root / 'origin.yaml'
        _general_seed(tree_path)
        skill = _make_skill(self.root / 'skill')
        task = _make_task()
        results, scores, supervision = _make_rollouts_and_scores()
        trigger = 'Apply when an explicit file value decides priority.'
        for enabled, pass_rollouts in ((False, [1]), (True, [1]), (True, [])):
            with self.subTest(enabled=enabled, pass_rollouts=pass_rollouts):
                output = self.root / f'origin-{enabled}-{bool(pass_rollouts)}'
                folder = output / task['id']
                folder.mkdir(parents=True)
                config = _make_config(tree_path, failure_pipeline='trace2skill_pass')
                config['progressive_tree']['self_refine'] = {'enabled': enabled}
                model = RefinementModels(_feedback('trigger_conditions', 'diagnostic_lesson'),
                                         {'trigger_conditions': trigger}, _fake_model_factory([]))
                with (patch('rsi.expansion.tree_learning.generate_variant', side_effect=AssertionError),
                      patch('rsi.expansion.tree_learning._retry_pending', side_effect=AssertionError)):
                    _, result = run_progressive_asymmetric(
                        task, results, scores, skill, config, folder, output,
                        model_factory=model, backend_factory=None, supervision=supervision,
                        prepared_evidence=([], []),
                        evolve=_make_fake_evolve(pass_rollouts=pass_rollouts, calls_log=[]),
                        tree_path=tree_path, accepted_leaves={},
                    )
                self.assertFalse((folder / 'expansion').exists())
                self.assertEqual(len(model.requests), 2 if enabled and pass_rollouts else 0)
                if not pass_rollouts:
                    self.assertFalse(result['accepted'])
                    self.assertEqual(result['decision'], 'no_origin_pass_lesson')
                    continue
                self.assertEqual(result['decision'], 'origin_pass_leaf_accepted')
                tree = load_tree(output / 'trees' / 'versions' / f"{result['version']}.yaml")
                leaf = tree.nodes[result['leaf']['leaf_id']]
                self.assertEqual(leaf.calibration, {'provisional': True, 'cross_path_verified': False})
                self.assertEqual(leaf.provenance['verification_tier'], 'origin_pass')
                if enabled:
                    self.assertIn(trigger, leaf.premise)
                    self.assertNotIn('request_expansion_hint', model.requests[0][1])

    def test_verified_diagnostic_merges_into_existing_leaf_in_both_failure_pipelines(self):
        seed_path = self.root / 'origin.yaml'
        _general_seed(seed_path)
        tree = load_tree(seed_path)
        existing = replace(
            self.mechanism,
            trigger_conditions='When merging file configuration and environment defaults.',
            invariant_behavior='Use environment defaults before explicit file config keys.',
        )
        prior = materialize_open_leaf(
            tree, tree.root, existing, {}, title='Preserve file config priority',
            summary='When merging explicit file config and environment defaults.',
            provenance={'verification_tier': 'origin_pass'},
            calibration={'provisional': True, 'cross_path_verified': False},
        )
        leaf_id = prior['leaf_id']
        decision = _feedback('invariant_behavior', leaf_id, decision='duplicate') | {'duplicate_of': leaf_id}
        task = _make_task()
        skill = _make_skill(self.root / 'skill')
        results, scores, supervision = _make_rollouts_and_scores()
        check = 'Verify that a file config key takes precedence over the same environment key.'
        for pipeline, evidence_ref in (('trace2skill_pass', 'diagnostic_patch_1'),
                                       ('trace2skill_first', 'passing_patch')):
            with self.subTest(pipeline=pipeline):
                output = self.root / pipeline
                folder = output / task['id']
                folder.mkdir(parents=True)
                stored = dump_tree_version(output, prior['document'])
                config = _make_config(seed_path, failure_pipeline=pipeline)
                config['progressive_tree']['self_refine'] = {'enabled': True}
                model = RefinementModels(decision, other_models=_fake_model_factory([]), merge_review={
                    'decision': 'merge', 'evidence_refs': [evidence_ref],
                    'reason': 'The verified diagnostic patch preserves file priority.',
                    'coverage': {'trigger': 'covered', 'operation': 'conflict', 'check': 'new'},
                    'changes': {'check': check},
                })
                with patch('rsi.expansion.tree_learning.generate_variant', side_effect=AssertionError):
                    _, result = run_progressive_asymmetric(
                        task, results, scores, skill, config, folder, output,
                        model_factory=model, backend_factory=None, supervision=supervision,
                        prepared_evidence=([], []),
                        evolve=_make_fake_evolve(pass_rollouts=[1], calls_log=[]),
                        tree_path=stored['path'], accepted_leaves=prior['accepted_leaves'],
                    )
                self.assertEqual(result['decision'], 'origin_pass_leaf_merged')
                self.assertEqual(set(result['accepted_leaves']), {leaf_id})
                self.assertTrue(result['leaf']['revised'])
                updated = load_tree(output / 'trees' / 'versions' / f"{result['version']}.yaml")
                self.assertEqual(updated.nodes[leaf_id].verification, check)
                self.assertFalse(updated.nodes[leaf_id].calibration['cross_path_verified'])
