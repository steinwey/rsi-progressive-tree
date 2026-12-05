"""L0 to L2 links, open-edge navigation, and the three tree-evolution primitives."""
import copy
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from rsi import ROOT
from rsi.agent.runner import run_group
from rsi.core.common import read_json
from rsi.expansion.mechanism import Mechanism
from rsi.skills.progressive_tree import (
    CANDIDATE, CheckMount, OutcomeMount, ProgressiveTreeSession, content_version,
    dump_tree_version, initial_context, leaf_version_from_render, load_tree,
    materialize_open_leaf, narrow_verified_leaf, render_node, split_direct_leaf,
    validate_tree, verification_from_navigation,
)
from test_core_baseline import test_config


OFFICIAL = ROOT / 'skills' / 'progressive' / 'parameter-defaults.yaml'
POINTER = ROOT / 'skills' / 'progressive' / 'current.json'
CLICK = ROOT / 'skills' / 'progressive' / 'click-parameter-defaults.yaml'
PROTECTED = {
    OFFICIAL: '2c1b292edc44d4d7535495d375e32ceff364760ec043ee3f46c8d949c8710131',
    POINTER: 'a91899a9dac16ea6838a915cc4454ab301a860579038adedd366b5d8dd234b75',
    CLICK: 'df3675169469f7d8dad6700b293915258d0f68655f850b1a2c11b0d0e3928ee4',
}
DIRECT_SENTENCE = '把这条单独成立的规则留在直接叶子上。'
EAGER_SENTENCE = '把这次提前执行的默认值读取移到省略该参数的调用上。'
STABLE_SENTENCE = '检查调用点是否显式传入了该参数，或在查询前用别的绑定替换了默认值。'
KEPT_SENTENCE = '把已验收的直接规则原样保留。'
OPEN_SENTENCE = '把开放边上验证过的机制写成直接叶子。'
SPLIT_SENTENCE = '把裂分出来的新机制写进候选叶子。'
SUBMIT = 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'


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


def _joined(messages):
    return '\n'.join(message.get('content') or '' for message in messages)


def _historical(premise, operation, verification):
    payload = premise.strip() + '\n---\n' + operation.strip() + '\n---\n' + verification.strip()
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _skill(node_id, premise, operation, verification, **extra):
    mapped = {'level': 2, 'kind': 'skill', 'title': extra.pop('title', '规则'),
              'summary': extra.pop('summary', '一条清晰规则'),
              'premise': premise, 'operation': operation, 'verification': verification}
    mapped.update(extra)
    return mapped


def _contract(node_id, body, children, title='契约', summary='上层摘要'):
    return {'level': 0, 'kind': 'contract', 'title': title, 'summary': summary,
            'body': body, 'children': list(children)}


def _document(tree_id, root, nodes):
    return {'schema': 1, 'id': tree_id, 'root': root, 'nodes': nodes}


def _write(folder, document):
    path = Path(folder) / f"{document['id']}.yaml"
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=10**9),
                    encoding='utf-8', newline='\n')
    return path


def _mechanism(mechanism_id, invariant):
    return Mechanism(
        mechanism_id=mechanism_id, source_task_id='task-evolution', repo='local', category='direct',
        trigger_conditions='触发条件是这条规则单独就能判别。',
        anti_pattern='不要把这条规则再套进多余的中间层。',
        invariant_behavior=invariant,
        check='验证时读到叶子正文即算这条规则被打开。',
        applicability_boundary='适用范围只包含这一条已经说清的规则。',
        candidate_skill_bullet='- 沿这条已经验证的规则直接写入叶子。',
    )


def _direct_document():
    leaf = 'l2-direct-rule'
    return _document('direct-leaf', 'l0-direct', {
        'l0-direct': _contract('l0-direct', 'NODE_BODY l0-direct\n先展开唯一的直接叶子。', [leaf],
                               title='直接契约', summary='一条规则即可'),
        leaf: _skill(leaf, '这条规则单独成立，不再需要中间判别。',
                     f'NODE_BODY {leaf}\n{DIRECT_SENTENCE}',
                     '展开后能读到这条直接规则的正文。', title='直接规则'),
    })


def _kept_document():
    leaf = 'l2-kept-rule'
    return _document('kept-leaf', 'l0-kept', {
        'l0-kept': _contract('l0-kept', 'NODE_BODY l0-kept\n当前只有一条已经验收的直接叶子。', [leaf],
                             title='已验收契约', summary='直接叶子等待裂分'),
        leaf: _skill(leaf, '这条已验收规则单独成立，边界已经写明。',
                     f'NODE_BODY {leaf}\n{KEPT_SENTENCE}',
                     '展开后仍能读到已验收规则的原句。',
                     title='已验收直接规则', summary='原叶内容保持不变',
                     exclusions=['这条规则不覆盖显式传入的调用。'],
                     provenance={'milestone_t': 3, 'anchor_symbols': ['kept'], 'anchor_hash': 'kept-hash'},
                     calibration={'verified_hits': 2, 'verified_milestones': ['m3']}),
    })


class _Guarded(unittest.TestCase):
    def setUp(self):
        self._protected = {path: path.read_bytes() for path in PROTECTED}
        for path, digest in PROTECTED.items():
            self.assertEqual(hashlib.sha256(self._protected[path]).hexdigest(), digest)
        self.addCleanup(self._files_unchanged)

    def _files_unchanged(self):
        for path, raw in self._protected.items():
            self.assertEqual(path.read_bytes(), raw)


class DirectLeafTests(_Guarded):
    def test_direct_leaf_loads_renders_and_opens_through_one_route(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, _direct_document())
            tree = load_tree(path)
            self.assertEqual(tree.nodes['l0-direct'].children, ('l2-direct-rule',))
            self.assertEqual(tree.nodes['l2-direct-rule'].level, 2)
            shown = render_node(tree, 'l0-direct')
            self.assertIn('child: l2-direct-rule | 直接规则', shown)
            self.assertNotIn(DIRECT_SENTENCE, shown)
            self.assertNotIn(DIRECT_SENTENCE, initial_context(tree))
            opened = render_node(tree, 'l2-direct-rule')
            self.assertIn(DIRECT_SENTENCE, opened)

            skill = Path(folder) / 'skill'
            skill.mkdir()
            (skill / 'SKILL.md').write_text('SKILL_MD_SHOULD_NOT_LEAK\n', encoding='utf-8', newline='\n')
            config = test_config()
            config.update(evolve=False, execution_mode='single', rollouts=1, rollout_workers=1)
            config['progressive_tree'] = {'enabled': True, 'tree': str(path)}
            solvers = []

            def factory(_config):
                model = _DirectSolver()
                solvers.append(model)
                return model

            task = {'id': 'direct-leaf', 'benchmark': 'swe',
                    'prompt': '先读取当前节点，再展开唯一的直接叶子，确认正文后提交。'}
            run = Path(folder) / 'run'
            with patch('rsi.skills.routing.retrieve_bm25', side_effect=AssertionError('bm25')), \
                    patch('rsi.skills.repository_skill.retrieve_bm25', side_effect=AssertionError('bm25')), \
                    patch('rsi.agent.runner.route_skill', side_effect=AssertionError('bm25 route')), \
                    patch('rsi.agent.execution.skill_prompt', side_effect=AssertionError('full skill')):
                _report, results, _rest = run_group(task, run, skill, config, backend_factory=_backend,
                                                    model_factory=factory)
            rollout = run / 'rollout-0'
            trajectory = read_json(rollout / 'trajectory.json')
            self.assertEqual(trajectory['status'], 'Submitted')
            self.assertEqual(results[0]['tree_navigation'], trajectory['tree_navigation'])
            system = next(message['content'] for message in trajectory['messages'] if message['role'] == 'system')
            self.assertNotIn(DIRECT_SENTENCE, system)
            self.assertNotIn(DIRECT_SENTENCE, _joined(solvers[0].queries[0]))
            log = _command_log(rollout)
            commands = [row['command'] for row in log]
            self.assertEqual(commands[:2], ['rsi-tree show', 'rsi-tree expand l2-direct-rule'])
            self.assertNotIn(DIRECT_SENTENCE, log[0]['output'])
            self.assertIn(DIRECT_SENTENCE, log[1]['output'])
            self.assertEqual(trajectory['progressive_tree']['current'], 'l2-direct-rule')

    def test_illegal_shapes_are_rejected(self):
        direct = _direct_document()
        with_children = copy.deepcopy(direct)
        with_children['nodes']['l2-direct-rule']['children'] = ['l0-direct']
        shared = _document('shared-leaf', 'l0-root', {
            'l0-root': _contract('l0-root', 'NODE_BODY l0-root\n同时指向检查和叶子。',
                                 ['l1-check', 'l2-shared']),
            'l1-check': _check('l1-check', ['l2-other', 'l2-shared']),
            'l2-shared': _skill('l2-shared', '共享叶子的前提已经写明。', 'NODE_BODY l2-shared\n共享叶子正文。',
                                '共享叶子的验证句。'),
            'l2-other': _skill('l2-other', '另一片叶子的前提已经写明。', 'NODE_BODY l2-other\n另一片叶子正文。',
                               '另一片叶子的验证句。'),
        })
        cycle = _document('cycle-leaf', 'l0-root', {
            'l0-root': _contract('l0-root', 'NODE_BODY l0-root\n自己指向自己。', ['l0-root']),
        })
        upward = _document('upward-leaf', 'l0-root', {
            'l0-root': _contract('l0-root', 'NODE_BODY l0-root\n下面挂一个检查。', ['l1-check']),
            'l1-check': _check('l1-check', ['l0-root', 'l2-other']),
            'l2-other': _skill('l2-other', '另一片叶子的前提已经写明。', 'NODE_BODY l2-other\n另一片叶子正文。',
                               '另一片叶子的验证句。'),
        })
        for document in (with_children, shared, cycle, upward):
            with self.subTest(tree=document['id']):
                with self.assertRaises(ValueError):
                    validate_tree(document)
        mixed = _document('mixed-leaf', 'l0-root', {
            'l0-root': _contract('l0-root', 'NODE_BODY l0-root\n直连叶子和检查可以并存。',
                                 ['l1-check', 'l2-direct']),
            'l1-check': _check('l1-check', ['l2-left', 'l2-right']),
            'l2-direct': _skill('l2-direct', '直连叶子的前提已经写明。', 'NODE_BODY l2-direct\n直连叶子正文。',
                                '直连叶子的验证句。'),
            'l2-left': _skill('l2-left', '左叶子的前提已经写明。', 'NODE_BODY l2-left\n左叶子正文。',
                              '左叶子的验证句。'),
            'l2-right': _skill('l2-right', '右叶子的前提已经写明。', 'NODE_BODY l2-right\n右叶子正文。',
                               '右叶子的验证句。'),
        })
        loaded = validate_tree(mixed)
        self.assertEqual(loaded.nodes['l0-root'].children, ('l1-check', 'l2-direct'))
        self.assertEqual(loaded.nodes['l2-direct'].level, 2)


class OpenEdgeTests(_Guarded):
    def test_other_records_open_edges_without_leaking_or_moving(self):
        tree = load_tree(OFFICIAL)
        guide = initial_context(tree)
        self.assertIn('rsi-tree other', guide)
        self.assertNotIn(EAGER_SENTENCE, guide)
        self.assertNotIn(STABLE_SENTENCE, guide)
        with tempfile.TemporaryDirectory() as folder:
            session = ProgressiveTreeSession(tree, folder)
            session.execute('rsi-tree show')
            compound = session.execute('rsi-tree other && probe-query')
            self.assertEqual(compound['returncode'], 2)
            self.assertEqual(session.current, tree.root)
            opened = session.execute('rsi-tree other')
            self.assertEqual(opened['returncode'], 0)
            self.assertIn('L0-OTHER', opened['output'])
            self.assertIn('outside this contract', opened['output'])
            self.assertNotIn(EAGER_SENTENCE, opened['output'])
            self.assertNotIn(STABLE_SENTENCE, opened['output'])
            self.assertNotIn('NODE_BODY l2-', opened['output'])
            self.assertEqual(session.current, tree.root)
            self.assertEqual(session.snapshot()['stack'], [tree.root])
            session.note_environment('probe-counter', {'returncode': 0, 'output': 'call_count=0\n'})
            stayed = session.execute('rsi-tree show')
            self.assertNotIn('NODE_BODY l2-', stayed['output'])
            session.execute('rsi-tree expand l1-call-count-probe')
            inner = session.execute('rsi-tree other')
            self.assertEqual(inner['returncode'], 0)
            self.assertIn('L1-OTHER', inner['output'])
            self.assertIn('inside the current contract', inner['output'])
            self.assertNotIn(EAGER_SENTENCE, inner['output'])
            self.assertNotIn(STABLE_SENTENCE, inner['output'])
            self.assertEqual(session.current, 'l1-call-count-probe')
            leaf = session.execute('rsi-tree expand l2-eager-evaluation')
            self.assertIn(EAGER_SENTENCE, leaf['output'])
            refused = session.execute('rsi-tree other')
            self.assertEqual(refused['returncode'], 2)
            self.assertIn('rsi-tree back', refused['output'])
            self.assertEqual(session.current, 'l2-eager-evaluation')
            self.assertEqual([item['edge'] for item in session.snapshot()['open_edges']], ['L0-OTHER', 'L1-OTHER'])
            state = read_json(Path(folder) / 'tree-state.json')
            self.assertEqual(state['open_edges'], session.snapshot()['open_edges'])
            self.assertEqual(state['current'], 'l2-eager-evaluation')
            backed = session.execute('rsi-tree back')
            self.assertIn('moved: yes', backed['output'])
            self.assertNotIn(EAGER_SENTENCE, backed['output'])
            switched = session.execute('rsi-tree expand l2-call-site-binding')
            self.assertIn(STABLE_SENTENCE, switched['output'])
            kinds = [event['kind'] for event in session.events if event['kind'] == 'other']
            self.assertEqual(kinds, ['other', 'other'])
            edges = [event['edge'] for event in session.events if event['kind'] == 'other']
            self.assertEqual(edges, ['L0-OTHER', 'L1-OTHER'])


class MetadataTests(_Guarded):
    def test_optional_fields_roundtrip_and_empty_exclusions_keep_the_old_hash(self):
        premise = '可选字段的前提已经写明。'
        operation = 'NODE_BODY l2-meta\n可选字段只在展开后出现。'
        verification = '展开后能读到可选字段。'
        document = _document('meta-leaf', 'l0-meta', {
            'l0-meta': _contract('l0-meta', 'NODE_BODY l0-meta\n展开带可选字段的叶子。', ['l2-meta']),
            'l2-meta': _skill('l2-meta', premise, operation, verification,
                              exclusions=['第一条已证实的反例。', '第二条已证实的反例。'],
                              provenance={'milestone_t': 5, 'anchor_symbols': ['meta'], 'anchor_hash': 'meta-hash'},
                              calibration={'verified_hits': 4, 'verified_milestones': ['m5']}),
        })
        with tempfile.TemporaryDirectory() as folder:
            loaded = load_tree(_write(folder, document))
        leaf = loaded.nodes['l2-meta']
        self.assertEqual(leaf.exclusions, ('第一条已证实的反例。', '第二条已证实的反例。'))
        self.assertEqual(leaf.provenance['milestone_t'], 5)
        self.assertEqual(leaf.provenance['anchor_symbols'], ['meta'])
        self.assertEqual(leaf.calibration['verified_hits'], 4)
        rendered = render_node(loaded, 'l2-meta')
        self.assertIn('exclusion: 第一条已证实的反例。', rendered)
        self.assertIn('exclusion: 第二条已证实的反例。', rendered)
        self.assertIn('"milestone_t": 5', rendered)
        self.assertIn('"verified_hits": 4', rendered)
        self.assertEqual(leaf_version_from_render(rendered),
                         content_version(premise, operation, verification, leaf.exclusions))
        bare = content_version(premise, operation, verification)
        self.assertEqual(bare, _historical(premise, operation, verification))
        self.assertEqual(content_version(premise, operation, verification, ()), bare)
        self.assertEqual(content_version(premise, operation, verification, []), bare)
        self.assertNotEqual(content_version(premise, operation, verification, leaf.exclusions), bare)
        official = load_tree(OFFICIAL)
        eager = official.nodes['l2-eager-evaluation']
        self.assertEqual(eager.exclusions, ())
        self.assertEqual(eager.provenance, {})
        self.assertEqual(eager.calibration, {})
        official_render = render_node(official, 'l2-eager-evaluation')
        self.assertNotIn('exclusion:', official_render)
        self.assertNotIn('provenance:', official_render)
        self.assertEqual(content_version(eager.premise, eager.operation, eager.verification),
                         _historical(eager.premise, eager.operation, eager.verification))
        self.assertEqual(leaf_version_from_render(official_render),
                         content_version(eager.premise, eager.operation, eager.verification))


class EvolutionTests(_Guarded):
    def test_materialize_open_leaf_persists_and_is_idempotent(self):
        base = validate_tree(_kept_document())
        mechanism = _mechanism('open-mech', OPEN_SENTENCE)
        provenance = {'milestone_t': 4, 'anchor_symbols': ['open_edge'], 'anchor_hash': 'open-hash'}
        created = materialize_open_leaf(base, 'l0-kept', mechanism, {}, title='开放边机制',
                                        summary='沿开放边验证后挂上的直接叶子', provenance=provenance)
        self.assertEqual(created['leaf_id'], 'l2-open-mech')
        self.assertEqual(created['accepted_leaves']['l2-open-mech'], created['version'])
        self.assertIn('l2-open-mech', created['document']['nodes']['l0-kept']['children'])
        with tempfile.TemporaryDirectory() as folder:
            stored = dump_tree_version(folder, created['document'])
            loaded = load_tree(stored['path'])
        leaf = loaded.nodes['l2-open-mech']
        self.assertEqual(leaf.provenance, provenance)
        self.assertIn(OPEN_SENTENCE, leaf.operation)
        self.assertIsNone(materialize_open_leaf(loaded, 'l0-kept', mechanism, created['accepted_leaves'],
                                                title='开放边机制', summary='沿开放边验证后挂上的直接叶子',
                                                provenance=provenance))
        leaked = copy.deepcopy(_kept_document())
        leaked['nodes']['l0-kept']['body'] = f'NODE_BODY l0-kept\n{OPEN_SENTENCE}'
        with self.assertRaises(ValueError):
            materialize_open_leaf(validate_tree(leaked), 'l0-kept', mechanism, {}, title='开放边机制',
                                  summary='这条标题不该被挂上。')
        with self.assertRaises(ValueError):
            materialize_open_leaf(base, 'l2-kept-rule', mechanism, {}, title='开放边机制', summary='挂错层级。')

    def test_narrow_verified_leaf_updates_the_version_once(self):
        tree = validate_tree(_kept_document())
        leaf = tree.nodes['l2-kept-rule']
        before = content_version(leaf.premise, leaf.operation, leaf.verification, leaf.exclusions)
        accepted = {'l2-kept-rule': before}
        narrowed = narrow_verified_leaf(tree, 'l2-kept-rule', '显式构造对象时这条规则不适用。', accepted)
        self.assertNotEqual(narrowed['version'], before)
        self.assertEqual(narrowed['accepted_leaves']['l2-kept-rule'], narrowed['version'])
        self.assertEqual(narrowed['exclusions'], leaf.exclusions + ('显式构造对象时这条规则不适用。',))
        loaded = validate_tree(narrowed['document'])
        updated = loaded.nodes['l2-kept-rule']
        self.assertEqual(updated.premise, leaf.premise)
        self.assertEqual(updated.operation, leaf.operation)
        self.assertEqual(updated.provenance, leaf.provenance)
        rendered = render_node(loaded, 'l2-kept-rule')
        self.assertIn('exclusion: 显式构造对象时这条规则不适用。', rendered)
        self.assertEqual(leaf_version_from_render(rendered), narrowed['version'])
        self.assertIsNone(narrow_verified_leaf(loaded, 'l2-kept-rule', '显式构造对象时这条规则不适用。',
                                               narrowed['accepted_leaves']))
        for exclusion in ('', '   ', '带换行\n的反例'):
            with self.subTest(exclusion=exclusion):
                with self.assertRaises(ValueError):
                    narrow_verified_leaf(loaded, 'l2-kept-rule', exclusion, narrowed['accepted_leaves'])
        with self.assertRaises(ValueError):
            narrow_verified_leaf(loaded, 'l0-kept', '不是叶子。', narrowed['accepted_leaves'])

    def test_split_direct_leaf_keeps_the_old_leaf_and_verifies_both_observations(self):
        tree = validate_tree(_kept_document())
        existing = tree.nodes['l2-kept-rule']
        preserved = content_version(existing.premise, existing.operation, existing.verification, existing.exclusions)
        mechanism = _mechanism('split-mech', SPLIT_SENTENCE)
        mount = CheckMount(
            parent_id='l0-kept', check_id='l1-split', title='两条观察', summary='区分原叶和新叶',
            body='NODE_BODY l1-split\nkept 与 new 两条观察互斥。', command='probe-split',
            outcomes=(OutcomeMount('kept', 'l2-kept-rule', r'(?m)^branch=kept\s*$'),
                      OutcomeMount('opened', CANDIDATE, r'(?m)^branch=new\s*$')),
            alternates=(), parent_summary_note='', parent_body_note='',
            candidate_title='裂分后的新机制', candidate_summary='新观察打开的候选叶子')
        accepted = {'l2-kept-rule': preserved}
        created = split_direct_leaf(tree, 'l0-kept', 'l2-kept-rule', mechanism, mount, accepted)
        self.assertEqual(created['existing_version'], preserved)
        self.assertEqual(created['accepted_leaves']['l2-kept-rule'], preserved)
        self.assertEqual(created['leaf_id'], 'l2-split-mech')
        self.assertEqual(created['accepted_leaves']['l2-split-mech'], created['version'])
        self.assertNotEqual(created['version'], preserved)
        with tempfile.TemporaryDirectory() as folder:
            stored = dump_tree_version(folder, created['document'])
            loaded = load_tree(stored['path'])
        self.assertEqual(loaded.nodes['l0-kept'].children, ('l1-split',))
        check = loaded.nodes['l1-split']
        self.assertEqual(check.level, 1)
        self.assertEqual(check.children, ('l2-kept-rule', 'l2-split-mech'))
        kept = loaded.nodes['l2-kept-rule']
        self.assertEqual((kept.premise, kept.operation, kept.verification, kept.exclusions, kept.provenance),
                         (existing.premise, existing.operation, existing.verification, existing.exclusions,
                          existing.provenance))
        self.assertEqual(content_version(kept.premise, kept.operation, kept.verification, kept.exclusions), preserved)
        self.assertIn(SPLIT_SENTENCE, loaded.nodes['l2-split-mech'].operation)
        self.assertNotIn(KEPT_SENTENCE, render_node(loaded, 'l0-kept'))
        self.assertNotIn(SPLIT_SENTENCE, render_node(loaded, 'l1-split'))
        kept_record = _verify(loaded, 'branch=kept\n', 'l2-kept-rule', preserved, KEPT_SENTENCE)
        new_record = _verify(loaded, 'branch=new\n', 'l2-split-mech', created['version'], SPLIT_SENTENCE)
        self.assertEqual(kept_record['support']['status'], 'supported')
        self.assertEqual(kept_record['support']['outcome'], 'kept')
        self.assertEqual(new_record['support']['status'], 'supported')
        self.assertEqual(new_record['support']['outcome'], 'opened')
        leaked = CheckMount(
            parent_id='l0-kept', check_id='l1-leak', title='泄露检查', summary='正文被放进了检查节点',
            body=f'NODE_BODY l1-leak\n{existing.premise}', command='probe-split',
            outcomes=mount.outcomes, alternates=(), parent_summary_note='', parent_body_note='',
            candidate_title='不该写入', candidate_summary='不该写入')
        with self.assertRaises(ValueError):
            split_direct_leaf(tree, 'l0-kept', 'l2-kept-rule', mechanism, leaked, accepted)
        shell = CheckMount(
            parent_id='l0-kept', check_id='l1-shell', title='命令检查', summary='拼接命令应被拒绝',
            body='NODE_BODY l1-shell\n这条检查不该成立。',
            command='python -B -c \'print(1)\' && rm', outcomes=mount.outcomes, alternates=(),
            parent_summary_note='', parent_body_note='', candidate_title='不该写入', candidate_summary='不该写入')
        with self.assertRaises(ValueError):
            split_direct_leaf(tree, 'l0-kept', 'l2-kept-rule', mechanism, shell, accepted)


def _check(node_id, children):
    return {'level': 1, 'kind': 'check', 'title': '检查', 'summary': '两条观察',
            'body': f'NODE_BODY {node_id}\n按观察选择叶子。', 'children': list(children),
            'check_command': 'probe-split',
            'outcomes': [{'observation': 'left', 'child': children[0], 'match': r'(?m)^branch=left\s*$'},
                         {'observation': 'right', 'child': children[1], 'match': r'(?m)^branch=right\s*$'}]}


def _verify(tree, output, leaf_id, version, secret):
    with tempfile.TemporaryDirectory() as folder:
        session = ProgressiveTreeSession(tree, folder)
        session.execute('rsi-tree show')
        session.execute('rsi-tree expand l1-split')
        session.note_environment('probe-split', {'returncode': 0, 'output': output})
        opened = session.execute(f'rsi-tree expand {leaf_id}')
        self_output = opened['output']
    if secret not in self_output:
        raise AssertionError(secret)
    return verification_from_navigation(session.events, tree, target_leaf_id=leaf_id, target_version=version,
                                       check_id='l1-split', secret_text=secret)


class _DirectSolver:
    def __init__(self):
        self.queries = []
        self.n_calls = 0
        self.cost = 0
        self.deadline = None
        self.last_finish_reason = 'stop'

    def get_template_vars(self):
        return {}

    def query(self, messages, **kwargs):
        self.n_calls += 1
        self.queries.append(copy.deepcopy(messages))
        visible = '\n'.join(_outputs(messages))
        if DIRECT_SENTENCE in visible:
            decision = _bash(SUBMIT)
        elif 'NODE_BODY l0-' not in visible:
            decision = _bash('rsi-tree show')
        else:
            child = re.search(r'^child:\s+(\S+)\s+\|', visible, re.M)
            decision = _bash(f'rsi-tree expand {child.group(1)}')
        return {'content': decision}

    def stats(self):
        return {'calls': self.n_calls, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}


class _Probe:
    def __init__(self, task, folder, config):
        self.env = self

    def execute(self, command, cwd=''):
        if SUBMIT in command:
            return {'returncode': 0, 'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'}
        return {'returncode': 0, 'output': ''}

    def get_template_vars(self):
        return {}

    def artifact(self):
        return ''

    def score(self, artifact):
        return {'success': True}

    def close(self):
        return None


def _backend(task, folder, config):
    return _Probe(task, folder, config)


def _command_log(folder):
    rows = []
    index = folder / 'commands' / 'index.jsonl'
    for line in index.read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        output = ''
        if record.get('output'):
            output = (folder / 'commands' / record['output']['path']).read_text(encoding='utf-8')
        rows.append({'command': record['command'], 'returncode': record['returncode'], 'output': output})
    return rows


if __name__ == '__main__':
    unittest.main()
