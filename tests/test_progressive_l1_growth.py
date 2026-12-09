"""Tests for P0-P2 progressive tree L1 growth: infra_probe decoupling, kind: route, Rich Rows, @see, and regroup."""
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_experiment
from rsi.core.common import read_json, write_json
from rsi.core.config import load_config
from rsi.experiment import checkpoints
from rsi.expansion.mechanism import Mechanism, induce_mechanism
from rsi.expansion.tree_learning import _retry_pending, learn_failure_on_tree
from rsi.skills.directory import directory_schema, read_skill_directory
from rsi.skills.progressive_tree import (
    FACETS, ProgressiveTreeSession, action_evidence, candidate_leaf_id, commit_tree, content_version,
    grounded_mount, initial_context, load_tree, materialize_open_leaf, regroup_open_leaves, render_node,
    settings as progressive_settings, validate_tree,
)
from test_core_baseline import test_config


SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'


def _bash(cmd):
    return f'```bash\n{cmd}\n```'


def _commands(messages):
    blob = '\n'.join(m.get('content') or '' for m in messages)
    return re.findall(r'```bash\n(.*?)\n```', blob, re.S)


def _render(messages):
    for m in reversed(messages):
        content = m.get('content') or ''
        if re.search(r'^node: ', content, re.M):
            return content
    return ''


def _infra_seed_doc():
    return {
        'schema': 1,
        'id': 'infra-growth-seed',
        'root': 'l0-root',
        'nodes': {
            'l0-root': {
                'level': 0, 'kind': 'contract', 'title': 'General SWE Contract',
                'summary': 'Check probes, routes, or recorded leaves before editing.',
                'body': 'NODE_BODY l0-root\nRun rsi-tree show first.',
                'children': ['l1-layout-probe'],
            },
            'l1-layout-probe': {
                'level': 1, 'kind': 'check', 'node_role': 'infra_probe',
                'title': 'Check repository layout',
                'summary': 'Read-only layout probe.',
                'body': 'NODE_BODY l1-layout-probe\nlayout=src -> src\nlayout=root -> root',
                'check_command': 'check-layout',
                'outcomes': [
                    {'observation': 'src', 'child': 'l2-src-slot', 'match': r'(?m)^layout=src\s*$'},
                    {'observation': 'root', 'child': 'l2-root-slot', 'match': r'(?m)^layout=root\s*$'},
                ],
                'children': ['l2-src-slot', 'l2-root-slot'],
            },
            'l2-src-slot': {
                'level': 2, 'kind': 'skill', 'title': 'src layout note',
                'summary': 'Repository uses src layout.',
                'premise': 'Probe returned layout=src.',
                'operation': 'NODE_BODY l2-src-slot\nLocate modules under src/.',
                'verification': 'Confirm pytest imports from workspace src/.',
            },
            'l2-root-slot': {
                'level': 2, 'kind': 'skill', 'title': 'root layout note',
                'summary': 'Repository uses root layout.',
                'premise': 'Probe returned layout=root.',
                'operation': 'NODE_BODY l2-root-slot\nLocate modules from repository root.',
                'verification': 'Confirm pytest imports from workspace root.',
            },
        },
    }


def _make_mech(tag, *, facet='input', secondary_facet='', action='apply-safe-fix'):
    return Mechanism(
        mechanism_id=f'mech-{tag}',
        source_task_id=f'task-{tag}',
        repo='example/repo',
        category=f'{facet}-handling',
        trigger_conditions=f'Parser encounters unexpected token in {tag} path.',
        anti_pattern=f'Skipping validation for {tag}.',
        invariant_behavior=f'ALWAYS_VALIDATE_{tag.upper()}',
        check=f'Re-run checks for {tag}.',
        applicability_boundary=f'Applies to {tag} paths.',
        candidate_skill_bullet=f'- **{tag.title()} guard:** when parsing {tag}, run `{action}` before continuing.',
        facet=facet,
        secondary_facet=secondary_facet,
    )


class InfraEnv:
    def __init__(self, owner):
        self.owner = owner

    def get_template_vars(self):
        return {}

    def execute(self, command, cwd=''):
        if command == SUBMIT:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        if command == 'check-layout':
            return {'returncode': 0, 'output': 'layout=src\n'}
        if command.startswith('apply-'):
            self.owner.ran.append(command)
            return {'returncode': 0, 'output': f'applied {command}\n'}
        return {'returncode': 0, 'output': 'ok\n'}


class InfraBackend:
    def __init__(self, task, folder, config):
        self.task = task
        self.folder = Path(folder)
        self.env = InfraEnv(self)
        self.base = 'base'
        self.ran = []

    def artifact(self):
        if self.ran:
            return f'diff --git a/src/a.py b/src/a.py\n+{self.ran[-1]}\n'
        return 'diff --git a/src/a.py b/src/a.py\n+attempt = 1\n'

    def score(self, artifact):
        expected = self.task.get('expected_action')
        if expected:
            return {'success': expected in (artifact or ''), 'checked_behavior': True}
        return {'success': False, 'checked_behavior': True}

    def close(self):
        pass


class ProgressiveL1GrowthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / 'seed.yaml'
        self.seed.write_text(
            yaml.safe_dump(_infra_seed_doc(), allow_unicode=True, sort_keys=False, width=10**9),
            encoding='utf-8', newline='\n',
        )

    def test_infra_probe_never_mounts_and_reports_only_infra_probes_observed(self):
        tree = load_tree(self.seed)
        results = [{
            'rollout': 0,
            'tree_navigation': [
                {'sequence': 1, 'kind': 'show', 'returncode': 0, 'node_before': 'l0-root', 'node_after': 'l0-root'},
                {'sequence': 2, 'kind': 'expand', 'returncode': 0, 'node_before': 'l0-root', 'node_after': 'l1-layout-probe'},
                {'sequence': 3, 'kind': 'environment', 'returncode': 0, 'node_before': 'l1-layout-probe',
                 'node_after': 'l1-layout-probe', 'command': 'check-layout', 'output': 'layout=src\n'},
            ],
        }]
        grounded = grounded_mount(tree, results, 0)
        self.assertIsNone(grounded['mount'])
        self.assertEqual(grounded['reason'], 'only_infra_probes_observed')
        self.assertEqual(len(grounded['candidates']), 1)

    def test_general_seed_declares_infra_probes_and_config_enables_routes(self):
        tree = load_tree(ROOT / 'skills/progressive/general-python-swe.yaml')
        checks = [n for n in tree.nodes.values() if n.kind == 'check']
        self.assertEqual(len(checks), 2)
        for node in checks:
            self.assertEqual(node.role, 'infra_probe')

        cfg = load_config(ROOT / 'configs/agent/progressive-g4-general-fallback-b.yaml')
        parsed = progressive_settings(cfg)
        self.assertTrue(parsed['open_root_expansion'])
        self.assertTrue(parsed['success_to_tree'])
        self.assertTrue(parsed['routes']['enabled'])
        self.assertEqual(parsed['routes']['min_group'], 2)

        # Protected Click seeds must remain untouched.
        protected = {
            ROOT / 'skills/progressive/parameter-defaults.yaml':
                '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
            ROOT / 'skills/progressive/click-parameter-defaults.yaml':
                'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
        }
        for path, expected in protected.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)

    def test_route_schema_rich_rows_and_see_also_navigation(self):
        doc = _infra_seed_doc()
        doc['nodes']['l0-root']['children'].extend(['l1-route-input', 'l1-route-error'])
        doc['nodes']['l1-route-input'] = {
            'level': 1, 'kind': 'route', 'title': FACETS['input'][0], 'summary': FACETS['input'][1],
            'body': 'NODE_BODY l1-route-input\nSelect by symptom.',
            'children': ['l2-leaf-a'],
        }
        doc['nodes']['l1-route-error'] = {
            'level': 1, 'kind': 'route', 'title': FACETS['error'][0], 'summary': FACETS['error'][1],
            'body': 'NODE_BODY l1-route-error\nSelect by error symptom.',
            'children': ['l2-leaf-b'],
            'see_also': ['l2-leaf-a'],
        }
        doc['nodes']['l2-leaf-a'] = {
            'level': 2, 'kind': 'skill', 'title': 'Token guard', 'summary': 'Token guard summary.',
            'premise': 'Unexpected token.', 'operation': 'NODE_BODY l2-leaf-a\nRun `fix-token`.',
            'verification': 'Run parser tests.',
            'provenance': {'facet': 'input', 'secondary_facet': 'error',
                           'trigger_cue': 'Parser raises token error on dialect cast.'},
        }
        doc['nodes']['l2-leaf-b'] = {
            'level': 2, 'kind': 'skill', 'title': 'Error guard', 'summary': 'Error guard summary.',
            'premise': 'Bad exception.', 'operation': 'NODE_BODY l2-leaf-b\nRun `fix-error`.',
            'verification': 'Run error tests.',
            'provenance': {'facet': 'error', 'trigger_cue': 'NODE_BODY l2-leaf-b'},  # must be suppressed!
        }
        tree = validate_tree(doc)
        root_out = render_node(tree, 'l0-root')
        self.assertIn(f"child: l1-route-input | {FACETS['input'][0]} — {FACETS['input'][1]}", root_out)

        err_out = render_node(tree, 'l1-route-error')
        self.assertNotIn('NODE_BODY l2-leaf-b', err_out)  # leaking trigger_cue suppressed!
        self.assertIn('see_also: l2-leaf-a | Token guard — Parser raises token error on dialect cast. (primary: l1-route-input)', err_out)

        session = ProgressiveTreeSession(tree, Path(self.tmp.name) / 'nav')
        self.assertEqual(session.execute('rsi-tree show')['returncode'], 0)
        self.assertEqual(session.execute('rsi-tree expand l1-route-error')['returncode'], 0)
        other_res = session.execute('rsi-tree other')
        self.assertEqual(other_res['returncode'], 0)
        self.assertIn('L1-OTHER', other_res['output'])
        # Expand via @see cross-branch stub, then back returns to l1-route-error!
        exp = session.execute('rsi-tree expand l2-leaf-a')
        self.assertEqual(exp['returncode'], 0)
        self.assertIn('NODE_BODY l2-leaf-a', exp['output'])
        self.assertTrue(session.events[-1].get('via_see_also'))
        back = session.execute('rsi-tree back')
        self.assertEqual(back['returncode'], 0)
        self.assertEqual(session.current, 'l1-route-error')

        # Invalid route with check_command is rejected.
        bad = yaml.safe_load(yaml.safe_dump(doc))
        bad['nodes']['l1-route-input']['check_command'] = 'echo hi'
        with self.assertRaises(ValueError):
            validate_tree(bad)

        # Invalid see_also overlapping children is rejected.
        bad2 = yaml.safe_load(yaml.safe_dump(doc))
        bad2['nodes']['l1-route-error']['see_also'] = ['l2-leaf-b']
        with self.assertRaises(ValueError):
            validate_tree(bad2)

    def test_initial_directory_topics_follow_current_public_metadata_only(self):
        doc = _infra_seed_doc()
        nodes = doc['nodes']
        nodes['l0-root']['children'].extend(['l1-route-error', 'l2-direct'])
        nodes['l1-route-error'] = dict(level=1, kind='route', title='Errors', summary='RouteSummary',
                                       body='NODE_BODY l1-route-error', children=['l2-a', 'l2-b'])
        for key, title, cue in [
            ('l2-a', 'Check pending_xref', 'In pkg.autodoc.mock check _MockObject and OtherThing'),
            ('l2-b', 'Fix signature_from_str', 'Check PENDING_XREF, ValueError, alpha_key, beta_key'),
            ('l2-direct', 'Direct title', 'DirectCue'),
        ]:
            nodes[key] = dict(level=2, kind='skill', title=title, summary='HiddenSummary',
                              premise='PrivatePremise', operation=f'NODE_BODY {key}\nPrivateOperation',
                              verification='HiddenVerification', provenance={'trigger_cue': cue})
        tree = validate_tree(doc)
        guide = initial_context(tree)
        self.assertIn('child: l2-direct | Direct title\n', guide)
        row = next(line for line in guide.splitlines() if 'child: l1-route-error' in line)
        self.assertIn('[2 leaves: pending_xref, signature_from_str,', row)
        self.assertEqual(row.lower().count('pending_xref'), 1)
        self.assertLessEqual(len(row.split(', ')), 6)
        self.assertIn(row.split('[')[1], render_node(tree, tree.root))
        for hidden in ('PrivateOperation', 'PrivatePremise', 'HiddenVerification', 'NODE_BODY',
                       'l2-a', 'l2-b', 'DirectCue', 'RouteSummary', 'HiddenSummary'):
            self.assertNotIn(hidden, guide)
        nodes['l2-b']['title'] = 'Fix replacement_name'
        updated = initial_context(validate_tree(doc))
        self.assertNotIn('signature_from_str', updated)
        self.assertIn('replacement_name', updated)

    def test_route_may_repeat_trigger_when_revising_an_open_leaf(self):
        tree = load_tree(self.seed)
        m = _make_mech('trigger')
        prior = materialize_open_leaf(tree, tree.root, m, {}, title='Guard', summary='Guard',
                                      calibration={'provisional': True})
        doc, leaf = prior['document'], prior['leaf_id']
        nodes = doc['nodes']
        nodes[tree.root]['children'].remove(leaf)
        nodes[tree.root]['children'].append('l1-topic-guard')
        nodes['l1-topic-guard'] = dict(level=1, kind='route', title='Guard', children=[leaf],
                                       summary=m.trigger_conditions, body=m.applicability_boundary)
        updated = _make_mech('trigger', action='changed-action')
        def revise():
            return materialize_open_leaf(validate_tree(doc), tree.root, updated, prior['accepted_leaves'],
                                         title='Guard', summary='Guard', revise_leaf_id=leaf)
        self.assertEqual(revise()['leaf_id'], leaf)
        nodes['l1-topic-guard']['body'] = updated.candidate_skill_bullet
        with self.assertRaisesRegex(ValueError, 'exposes candidate text'):
            revise()

    def test_regroup_preserves_versions_is_idempotent_caps_fanout_and_wires_see_also(self):
        tree = load_tree(self.seed)
        accepted = {}
        # 1st input leaf -> stays on L0 (singleton, < min_group=2)
        m1 = _make_mech('alpha', facet='input', secondary_facet='error', action='apply-alpha')
        ad1 = materialize_open_leaf(tree, tree.root, m1, accepted, title='Alpha', summary='Alpha.',
                                    provenance={'facet': 'input', 'secondary_facet': 'error'})
        tree = validate_tree(ad1['document'])
        accepted = ad1['accepted_leaves']
        self.assertIsNone(regroup_open_leaves(tree, min_group=2, max_root_leaves=8, max_route_leaves=12))

        # 2nd input leaf -> triggers l1-route-input creation!
        m2 = _make_mech('beta', facet='input', action='apply-beta')
        ad2 = materialize_open_leaf(tree, tree.root, m2, accepted, title='Beta', summary='Beta.',
                                    provenance={'facet': 'input'})
        tree = validate_tree(ad2['document'])
        accepted = ad2['accepted_leaves']
        before_versions = {
            nid: content_version(n.premise, n.operation, n.verification, n.exclusions)
            for nid, n in tree.nodes.items() if n.kind == 'skill'
        }
        regrouped = regroup_open_leaves(tree, min_group=2, max_root_leaves=8, max_route_leaves=12)
        self.assertIsNotNone(regrouped)
        tree2 = validate_tree(regrouped['document'])
        self.assertIn('l1-route-input', tree2.nodes[tree2.root].children)
        self.assertEqual(set(tree2.nodes['l1-route-input'].children),
                         {candidate_leaf_id(m1.mechanism_id), candidate_leaf_id(m2.mechanism_id)})
        # Strict content_version invariance!
        for nid, old_ver in before_versions.items():
            n = tree2.nodes[nid]
            self.assertEqual(content_version(n.premise, n.operation, n.verification, n.exclusions), old_ver)
        # Idempotent!
        self.assertIsNone(regroup_open_leaves(tree2, min_group=2, max_root_leaves=8, max_route_leaves=12))

        # Add 2 error leaves -> creates l1-route-error AND wires @see stub for alpha (secondary_facet='error')!
        for tag in ('err1', 'err2'):
            me = _make_mech(tag, facet='error', action=f'apply-{tag}')
            ade = materialize_open_leaf(tree2, tree2.root, me, accepted, title=tag, summary=tag,
                                        provenance={'facet': 'error'})
            tree2 = validate_tree(ade['document'])
            accepted = ade['accepted_leaves']
        regrouped2 = regroup_open_leaves(tree2, min_group=2, max_root_leaves=8, max_route_leaves=12)
        self.assertIsNotNone(regrouped2)
        tree3 = validate_tree(regrouped2['document'])
        self.assertIn('l1-route-error', tree3.nodes)
        self.assertIn(candidate_leaf_id(m1.mechanism_id), tree3.nodes['l1-route-error'].see_also)
        self.assertIsNone(regroup_open_leaves(tree3, min_group=2, max_root_leaves=8, max_route_leaves=12))

        # Root fanout cap overflow -> moves unfaceted direct leaves into l1-route-other!
        for idx in range(4):
            mu = _make_mech(f'misc{idx}', facet='', action=f'apply-misc{idx}')
            adu = materialize_open_leaf(tree3, tree3.root, mu, accepted, title=f'Misc {idx}', summary=f'Misc {idx}.')
            tree3 = validate_tree(adu['document'])
            accepted = adu['accepted_leaves']
        regrouped3 = regroup_open_leaves(tree3, min_group=2, max_root_leaves=2, max_route_leaves=2)
        self.assertIsNotNone(regrouped3)
        tree4 = validate_tree(regrouped3['document'])
        direct_after = [c for c in tree4.nodes[tree4.root].children if tree4.nodes[c].kind == 'skill']
        self.assertLessEqual(len(direct_after), 2)
        self.assertIn('l1-route-other', tree4.nodes)

    def test_induce_mechanism_normalizes_facet_and_secondary_facet(self):
        evidence = {
            'task_id': 't1', 'repo': 'org/repo', 'changed_files': ['src/a.py'],
            'wrong_patch': '', 'passing_patch': '', 'failure_output': 'err',
            'analysis_report': '', 'task_prompt': 'fix bug',
        }
        reply = json.dumps({
            'category': 'parser',
            'facet': 'INPUT',
            'secondary_facet': 'error',
            'trigger_conditions': 'When input token is missing.',
            'anti_pattern': 'Ignoring missing tokens.',
            'invariant_behavior': 'Validate tokens upfront.',
            'check': 'Run parser tests.',
            'applicability_boundary': 'Parser module.',
            'candidate_skill_bullet': '- **Token check:** when input token is missing, validate upfront.',
            'search_hints': ['token'],
            'excluded_symbols': ['parse'],
        })
        mech = induce_mechanism(evidence, lambda _s, _u: reply)
        self.assertEqual(mech.facet, 'input')
        self.assertEqual(mech.secondary_facet, 'error')

    def test_open_root_on_infra_probe_preserves_layout_leaf_and_pending_retry_works(self):
        config = test_config()
        config['progressive_tree'] = {
            'enabled': True, 'tree': str(self.seed), 'open_root_expansion': True,
            'routes': {'enabled': True, 'min_group': 2, 'max_root_leaves': 8, 'max_route_leaves': 12},
        }
        config['expansion'] = {'mode': 'off', 'asymmetric': 'B'}
        for role in ('model', 'judge_model', 'skill_editor_model', 'skill_error_model', 'skill_success_model'):
            config[role]['name'] = role

        def model_factory(mcfg):
            role = mcfg['name']

            class Client:
                def __init__(self):
                    self.n_calls = 0
                    self.cost = 0.0
                    self.input_tokens = 0
                    self.output_tokens = 0
                    self.reasoning_tokens = 0

                def get_template_vars(self):
                    return {}

                def query(self, messages):
                    self.n_calls += 1
                    text = '\n'.join(m.get('content') or '' for m in messages)
                    if role == 'model':
                        cmds = _commands(messages)
                        render = _render(messages)
                        if re.search(r'^kind: skill\s*$', render, re.M):
                            m = re.search(r'`(apply-[a-z0-9-]+)`', render)
                            if m and m.group(1) not in cmds:
                                return {'content': _bash(m.group(1))}
                            return {'content': _bash(SUBMIT)}
                        if re.search(r'^kind: contract\s*$', render, re.M):
                            mech_children = []
                            for line in render.splitlines():
                                match = re.match(r'child:\s+(l2-mech-\S+)\s+\|', line.strip())
                                if match:
                                    mech_children.append(match.group(1))
                            if mech_children:
                                return {'content': _bash(f'rsi-tree expand {mech_children[-1]}')}
                            return {'content': _bash(SUBMIT)}
                        return {'content': _bash('rsi-tree show')}
                    if 'PROGRESSIVE_VARIANT_REQUEST' in text:
                        return {'content': json.dumps({
                            'action': 'apply-token-fix',
                            'prompt': 'Fix the cross-path token bug.',
                            'issue_description': 'Parser fails on missing token.',
                        })}
                    return {'content': json.dumps({
                        'category': 'token-parsing',
                        'facet': 'input',
                        'secondary_facet': 'error',
                        'trigger_conditions': 'Parser raises error when keyword token is unregistered.',
                        'anti_pattern': 'Referencing an unregistered keyword literal.',
                        'invariant_behavior': 'Register keywords in dialect tables.',
                        'check': 'Re-run parser dialect test.',
                        'applicability_boundary': 'Applies to parser keyword lookups.',
                        'candidate_skill_bullet': '- **Register keywords:** when parser raises keyword error, run `apply-token-fix` before parsing.',
                        'search_hints': ['keyword'],
                        'excluded_symbols': ['parse_kw'],
                    })}

                def stats(self):
                    return {'calls': self.n_calls, 'input_tokens': 10, 'output_tokens': 5, 'cost_usd': 0}

            return Client()

        out_dir = Path(self.tmp.name) / 'open-run'
        skill_dir = Path(self.tmp.name) / 'skill'
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / 'SKILL.md').write_text('# Skill\n', encoding='utf-8')
        results = [{
            'rollout': 0,
            'artifact': 'diff --git a/src/a.py b/src/a.py\n+x = 1\n',
            'tree_navigation': [
                {'sequence': 1, 'kind': 'show', 'returncode': 0, 'node_before': 'l0-root', 'node_after': 'l0-root'},
                {'sequence': 2, 'kind': 'expand', 'returncode': 0, 'node_before': 'l0-root', 'node_after': 'l1-layout-probe'},
                {'sequence': 3, 'kind': 'environment', 'returncode': 0, 'node_before': 'l1-layout-probe',
                 'node_after': 'l1-layout-probe', 'command': 'check-layout', 'output': 'layout=src\n'},
            ],
        }]
        scores = {0: {'success': False, 'graded': True}}
        res = learn_failure_on_tree(
            {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix parser'},
            results, scores, skill_dir, config, out_dir / 'task-0', out_dir,
            model_factory=model_factory, backend_factory=InfraBackend,
            tree_path=self.seed, accepted_leaves={},
        )
        self.assertTrue(res['accepted'])
        self.assertEqual(res['decision'], 'open_leaf_accepted')
        self.assertEqual(res['source_mount']['reason'], 'only_infra_probes_observed')
        tree_after = load_tree(out_dir / 'trees' / 'versions' / f"{res['version']}.yaml")
        # Layout leaf must NOT be deleted or overwritten!
        self.assertIn('l2-src-slot', tree_after.nodes)
        self.assertIn('Locate modules under src/.', tree_after.nodes['l2-src-slot'].operation)
        new_leaf = tree_after.nodes[res['leaf']['leaf_id']]
        self.assertEqual(new_leaf.provenance.get('facet'), 'input')
        self.assertEqual(new_leaf.provenance.get('secondary_facet'), 'error')
        self.assertTrue(new_leaf.provenance.get('trigger_cue'))

        # Now test _retry_pending on task-1 with ONLY infra probes present -> promotes via open-root and regroups into l1-route-input!
        pending_mech = _make_mech('pending2', facet='input', action='apply-token-fix')
        pool = {
            'schema': 1,
            'entries': [{
                'candidate_key': 'k1',
                'source_task_id': 'task-prev',
                'leaf_id': candidate_leaf_id(pending_mech.mechanism_id),
                'leaf_version': content_version(
                    f'{pending_mech.trigger_conditions} {pending_mech.applicability_boundary}',
                    f'NODE_BODY {candidate_leaf_id(pending_mech.mechanism_id)}\n{pending_mech.invariant_behavior}\n{pending_mech.candidate_skill_bullet}',
                    pending_mech.check,
                ),
                'mechanism': pending_mech.to_dict(),
                'status': 'pending_variant',
                'missing_evidence': ['tests'],
                'retry_trigger': 'variant_available',
                'attempts': 0,
                'max_attempts': 1,
            }],
        }
        retry = _retry_pending(
            {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Another parser issue'},
            results, scores, skill_dir, config, out_dir / 'task-1', out_dir, pool,
            model_factory=model_factory, backend_factory=InfraBackend,
            tree_path=out_dir / 'trees' / 'versions' / f"{res['version']}.yaml",
            accepted_leaves=res['accepted_leaves'],
        )
        self.assertIsNotNone(retry)
        self.assertTrue(retry['accepted'])
        self.assertEqual(retry['decision'], 'pending_promoted')
        tree_regrouped = load_tree(out_dir / 'trees' / 'versions' / f"{retry['version']}.yaml")
        # Both input leaves were automatically compacted into l1-route-input!
        self.assertIn('l1-route-input', tree_regrouped.nodes)
        self.assertEqual(len(tree_regrouped.nodes['l1-route-input'].children), 2)

    def test_no_direct_dump_tree_version_outside_progressive_tree(self):
        offenders = []
        for path in sorted((ROOT / 'rsi').rglob('*.py')):
            if path.resolve() == (ROOT / 'rsi' / 'skills' / 'progressive_tree.py').resolve():
                continue
            text = path.read_text(encoding='utf-8')
            if 'dump_tree_version' in text:
                offenders.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(offenders, [])

    def test_fallback_b_inherits_facet_and_compacts_into_route_end_to_end(self):
        config = test_config()
        config['progressive_tree'] = {
            'enabled': True, 'tree': str(self.seed), 'open_root_expansion': True,
            'success_to_tree': True,
            'routes': {'enabled': True, 'min_group': 2, 'max_root_leaves': 8, 'max_route_leaves': 12},
        }
        config['expansion'] = {'mode': 'off', 'asymmetric': 'B'}
        for role in ('model', 'judge_model', 'skill_editor_model', 'skill_error_model', 'skill_success_model'):
            config[role]['name'] = role

        def model_factory(mcfg):
            role = mcfg['name']

            class Client:
                def __init__(self):
                    self.n_calls = 0
                    self.cost = 0.0
                    self.input_tokens = 0
                    self.output_tokens = 0
                    self.reasoning_tokens = 0

                def get_template_vars(self):
                    return {}

                def query(self, messages):
                    self.n_calls += 1
                    text = '\n'.join(m.get('content') or '' for m in messages)
                    if role == 'model':
                        cmds = _commands(messages)
                        if 'rsi-tree show' not in cmds:
                            return {'content': _bash('rsi-tree show')}
                        if 'rsi-tree expand l1-layout-probe' not in cmds:
                            return {'content': _bash('rsi-tree expand l1-layout-probe')}
                        if 'check-layout' not in cmds:
                            return {'content': _bash('check-layout')}
                        return {'content': _bash(SUBMIT)}
                    if 'PROGRESSIVE_VARIANT_REQUEST' in text:
                        return {'content': json.dumps({'thought': 'none', 'action': 'give_up', 'reason': 'none'})}
                    return {'content': json.dumps({
                        'category': 'dialect-parsing',
                        'facet': 'input',
                        'secondary_facet': 'error',
                        'trigger_conditions': 'Parser fails when keyword is missing.',
                        'anti_pattern': 'Missing keyword registration.',
                        'invariant_behavior': 'Register missing keywords.',
                        'check': 'Run dialect tests.',
                        'applicability_boundary': 'Parser keywords.',
                        'candidate_skill_bullet': '- **Register keyword:** when parser fails on keyword, register it.',
                        'search_hints': ['keyword'],
                        'excluded_symbols': ['parse'],
                    })}

                def stats(self):
                    return {'calls': self.n_calls, 'input_tokens': 10, 'output_tokens': 5, 'cost_usd': 0}

            return Client()

        def fake_evolve(*args, **kwargs):
            task, skill, cfg = args[0], args[2], args[3]
            folder = Path(kwargs['folder'])
            root = folder / 'trace2skill'
            root.mkdir(parents=True, exist_ok=True)
            write_json(root / 'usage.json', {'total': {
                'calls': 1, 'input_tokens': 10, 'output_tokens': 5, 'reasoning_tokens': 0, 'cost_usd': 0,
            }, 'clients': []})
            write_json(root / 'failure-filter-summary.json', {
                'total_reports': 1, 'statuses': {'PASS': 1, 'FAIL': 0, 'UNVERIFIED': 0, 'ERROR': 0},
                'accepted_reports': 1, 'rejected_reports': 0, 'reports_passed_to_skill_editor': 1,
            })
            tid = task['id']
            write_json(root / 'editor-records.json', [{
                'record_source': 'error',
                'instance_id': f'{tid}:rollout-0',
                'items': [{
                    'type': 'failure_memory',
                    'title': f'Fallback rule {tid}',
                    'description': f'Parser raised keyword error on {tid}.',
                    'content': f'Ensure parser handles {tid} grammar tokens cleanly before downstream rules.',
                }],
            }])
            files = read_skill_directory(skill, directory_schema=directory_schema(cfg))
            return {'changes': {'SKILL.md': files['SKILL.md'] + f'\n- **Fallback rule {tid}:** Ensure parser handles {tid}.\n'},
                    'reason': 'pass', 'evidence_rollouts': [0], 'changelog': [], 'model_changelog': [], 'completion': 'complete'}

        output = Path(self.tmp.name) / 'fb-routes'
        tasks = [
            {'id': 'task-0', 'benchmark': 'swe', 'prompt': 'Fix input bug 0'},
            {'id': 'task-1', 'benchmark': 'swe', 'prompt': 'Fix input bug 1'},
        ]
        with patch('rsi.agent.runner.functional_gate', return_value={'passed': True}), \
                patch('rsi.agent.runner.evolve_skill', side_effect=fake_evolve):
            run_experiment(tasks, config, str(output), backend_factory=InfraBackend, model_factory=model_factory)

        u0 = read_json(output / 'task-0' / 'update.json')
        u1 = read_json(output / 'task-1' / 'update.json')
        self.assertEqual(u0['tree_decision'], 'fallback_pass_leaf_accepted')
        self.assertEqual(u1['tree_decision'], 'fallback_pass_leaf_accepted')
        tree_final = load_tree(output / 'trees' / 'versions' / f"{u1['after_tree_version']}.yaml")
        self.assertIn('l1-route-input', tree_final.nodes)
        self.assertEqual(len(tree_final.nodes['l1-route-input'].children), 2)
        self.assertIn('l2-src-slot', tree_final.nodes)
        state, _cfg, _tasks = checkpoints.resume_request(output)
        self.assertEqual(state['current_tree_version'], u1['after_tree_version'])

    def test_bare_prose_identifiers_fall_through_to_prose_code_judgment_without_weakening_code_anchors(self):
        prose_with_idents = (
            'NODE_BODY l2-mech-emul\n'
            'Return an emulator object implementing `__getitem__`, `__getattr__`, and `__call__` '
            'while guarding dunder lookups with `AttributeError`.'
        )
        prod_diff = (
            '--- a/src/app/dbt.py\n'
            '+++ b/src/app/dbt.py\n'
            '@@ -10,1 +10,1 @@\n'
            '-    return args[-1]\n'
            '+    return RelationEmulator(args[-1])\n'
        )
        comment_only = (
            '--- a/src/app/dbt.py\n'
            '+++ b/src/app/dbt.py\n'
            '@@ -10,0 +10,1 @@\n'
            '+# TODO: use RelationEmulator\n'
        )
        base = dict(
            leaf_id='l2-mech-emul', leaf_version='v1', expand_sequence=2,
            opened_naturally=True, opened_version='v1',
            workspace_baseline='', workspace_baseline_status='captured',
        )
        ok = action_evidence([], prose_with_idents, prod_diff, **base)
        self.assertEqual(ok['status'], 'supported')
        self.assertEqual(ok['reason'], 'prose_code_change_applied')
        self.assertEqual(ok['path'], 'src/app/dbt.py')

        bad = action_evidence([], prose_with_idents, comment_only, **base)
        self.assertEqual(bad['status'], 'unknown')

        # Genuine code statement anchors still require literal implementation.
        strict_anchor = 'NODE_BODY l2-mech-a\nKeep `priority = read_file_priority()` in loader.'
        miss = action_evidence([], strict_anchor, prod_diff, **base)
        self.assertEqual(miss['status'], 'unknown')
        self.assertEqual(miss['reason'], 'prescribed_action_not_observed')

    def test_diverge_prompt_discourages_trivial_self_revealing_omissions(self):
        from rsi.expansion.pipeline import DIVERGE_SYSTEM_PROMPT
        self.assertIn('avoid trivial self-revealing omissions', DIVERGE_SYSTEM_PROMPT)


if __name__ == '__main__':
    unittest.main()
