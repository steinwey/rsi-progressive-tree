"""End-to-end online Skill expansion pipeline (mech_direct / ordinary_practice / mech_practice)."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import shlex
import subprocess
import uuid
from pathlib import Path, PurePosixPath
from typing import Callable

from rsi import ROOT
from rsi.agent.execution import execute_one
from rsi.core.common import write_json
from rsi.core.model import Model
from rsi.expansion.config import expansion_settings
from rsi.expansion.mechanism import (
    INFRA_STATUSES,
    Mechanism,
    append_bullet_to_skill_md,
    check_block_accepted,
    check_rule_injected,
    classify_diverge,
    diagnose_non_injection,
    extract_block_score,
    extract_failure_evidence,
    find_block_unit_id,
    harness_infra_reason,
    induce_mechanism,
    parse_json_reply,
    revise_mechanism_rule,
    sha256_text,
    stage_temp_pool,
)
from rsi.skills.protected_blocks import format_protected_item, insert_block
from rsi.frameworks import evolve_skill
from rsi.skills.progressive_tree import (configured_tree_path, load_tree, official_tree_identity,
                                        stage_mechanism_tree, verification_from_navigation,
                                        withhold_candidate_text, enabled as progressive_tree_enabled)
from rsi.skills.repository_skill import RepositoryPool, route_task as experience_route_task
from rsi.skills.supervision import build_all_supervision

LOW_LEVEL_CRASH_RE = re.compile(
    r'\b(?:SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|NameError)\b'
)
BUG_HINT_COMMENT_RE = re.compile(
    r'^\+\s*(?:#|//|--).*\b(?:bug|anti[- ]?pattern|inject(?:ed|ing)?|intentionally|broken|violat(?:e|es|ing))\b',
    re.I,
)

DIVERGE_SYSTEM_PROMPT = """You synthesize ONE cross-path debugging practice variant inside an isolated repository container.
Given a failure mechanism M0 (anti_pattern, excluded_files, excluded_symbols), find a DIFFERENT code path in the current <= t repository snapshot that is ALREADY covered by native repository tests.
If prediction_context contains a current_candidate entry, try its condition change and observable signal first.
Confirm the signal against actual source and native tests before using the hint. Fall back to the mechanism if it does not fit.

Workflow:
1. list_files / search_code / read_source to locate a different file/class/function outside excluded scope (avoid re-reading ranges already listed in Ledger);
2. run_pytest on clean code to verify target tests pass (rc=0);
3. apply_edit to inject a minimal realistic bug matching M0.anti_pattern (source files ONLY, <=2 files, <=40 lines; NEVER add comments explaining or hinting at the injected bug in source files — put rationale ONLY in submit_variant);
4. run_pytest to verify a genuine behavioral assertion failure (NOT SyntaxError/ImportError/NameError); avoid trivial self-revealing omissions whose error message literally names the exact missing symbol/line and hands away a 1-step fix — prefer realistic logic/boundary/propagation flaws that genuinely exercise M0;
5. submit_variant (or give_up if no genuine second path exists).

Return ONLY one JSON object per turn with `thought` and `action` in:
- {"thought":"...","action":"list_files","path":".","name":"*test*.py"}  # find files by filename glob
- {"thought":"...","action":"search_code","pattern":"...","path":"."}    # non-empty grep pattern inside file contents
- {"thought":"...","action":"read_source","path":"...","start_line":1,"lines":100}
- {"thought":"...","action":"run_pytest","targets":["tests/test_x.py::test_y"]}
- {"thought":"...","action":"apply_edit","path":"...","old_text":"...","new_text":"..."}  # old_text must be unique & non-empty; returns applied git diff on success
- {"thought":"...","action":"reset_workdir"}
- {"thought":"...","action":"submit_variant","issue_description":"1-2 sentence symptom-only bug report (NO source file paths, internal function names, or fix hints)","target_tests":["..."],"nearby_tests":["..."],"rationale":"..."}
- {"thought":"...","action":"give_up","reason":"..."}
"""


def _is_test_path(rel: str) -> bool:
    p = PurePosixPath(rel.replace('\\', '/'))
    parts = [s.lower() for s in p.parts]
    return any(s in ('test', 'tests', 'testing') for s in parts[:-1]) or p.name.startswith('test_') or p.name.endswith('_test.py')


def _patch_stats(patch: str) -> dict:
    src_files, test_files = [], []
    added = removed = 0
    for line in (patch or '').splitlines():
        if line.startswith('+++ b/'):
            rel = line[6:].strip()
            if rel and rel != '/dev/null':
                (_is_test_path(rel) and test_files or src_files).append(rel)
        elif line.startswith('+') and not line.startswith('+++'):
            added += 1
        elif line.startswith('-') and not line.startswith('---'):
            removed += 1
    return {
        'source_files': list(dict.fromkeys(src_files)),
        'test_files': list(dict.fromkeys(test_files)),
        'added': added,
        'removed': removed,
    }


def _changed_lines_by_file(bug_patch: str) -> dict[str, set[int]]:
    """Extract modified new-file line numbers per source file from a unified diff."""
    changed: dict[str, set[int]] = {}
    cur_file = ''
    cur_line = 0
    for line in (bug_patch or '').splitlines():
        if line.startswith('+++ b/'):
            cur_file = PurePosixPath(line[6:].strip().replace('\\', '/')).as_posix()
            cur_line = 0
        elif line.startswith('@@'):
            m = re.search(r'\+(\d+)', line)
            cur_line = int(m.group(1)) if m else 0
        elif cur_file and cur_line > 0:
            if line.startswith('+') and not line.startswith('+++'):
                changed.setdefault(cur_file, set()).add(cur_line)
                cur_line += 1
            elif line.startswith('-') and not line.startswith('---'):
                changed.setdefault(cur_file, set()).add(cur_line)
            else:
                cur_line += 1
    return changed


def _enclosing_symbols_in_source(source_text: str, changed_lines: set[int], *, path: str = '') -> set[str]:
    """Return function/method names enclosing any changed line (AST for Python, regex fallback otherwise)."""
    if not source_text or not changed_lines:
        return set()
    syms: set[str] = set()
    if not path or path.endswith('.py'):
        import ast
        try:
            tree = ast.parse(source_text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    lo = getattr(node, 'lineno', 0)
                    hi = getattr(node, 'end_lineno', lo)
                    if any(lo <= ln <= hi for ln in changed_lines):
                        syms.add(node.name)
            return syms
        except SyntaxError:
            pass
    lines = source_text.splitlines()
    for ln in changed_lines:
        for idx in range(min(ln, len(lines)) - 1, -1, -1):
            m = re.match(r'^\s*(?:async\s+def|def|func(?:\s*\([^)]*\))?)\s+([A-Za-z_][A-Za-z0-9_]*)', lines[idx])
            if m:
                syms.add(m.group(1))
                break
    return syms


def _detect_touched_symbols_in_container(bug_patch: str, exec_fn: Callable[[str], tuple[int, str]]) -> dict[str, list[str]]:
    """Inspect modified source files inside the container to resolve exact enclosing function/method names."""
    by_file = _changed_lines_by_file(bug_patch)
    result: dict[str, list[str]] = {}
    for rel, lines in by_file.items():
        rc, text = exec_fn(f'cat -- {shlex.quote(rel)}')
        if rc == 0 and text:
            syms = sorted(_enclosing_symbols_in_source(text, lines, path=rel))
            if syms:
                result[rel] = syms
    return result


def validate_variant_patch(
    bug_patch: str,
    excluded_files: list[str],
    *,
    excluded_symbols: list[str] | None = None,
    allow_same_file: bool = False,
    max_files: int = 2,
    max_lines: int = 40,
    touched_symbols_by_file: dict[str, list[str]] | None = None,
) -> list[str]:
    gates: list[str] = []
    if not (bug_patch or '').strip():
        return ['empty_bug_patch']
    if any(BUG_HINT_COMMENT_RE.match(ln) for ln in bug_patch.splitlines()):
        gates.append('bug_hint_comment_in_patch')
    info = _patch_stats(bug_patch)
    if info['test_files']:
        gates.append('bug_touches_test_files')
    if not info['source_files']:
        gates.append('bug_has_no_source_files')
    if len(info['source_files']) > max_files:
        gates.append(f'bug_files>{max_files}')
    total = info['added'] + info['removed']
    if total < 1 or total > max_lines:
        gates.append(f'bug_lines_out_of_range({total})')
    excluded_norm = {PurePosixPath(p.replace('\\', '/')).as_posix() for p in excluded_files if p}
    touched_norm = {PurePosixPath(p.replace('\\', '/')).as_posix() for p in info['source_files']}
    overlap = sorted(excluded_norm & touched_norm)
    if not allow_same_file:
        if overlap:
            gates.append('overlaps_excluded_files:' + ','.join(overlap))
    elif overlap and excluded_symbols:
        ex_syms = {s.split('.')[-1].strip() for s in excluded_symbols if s and s.strip()}
        touched_syms: set[str] = set()
        cur_file = ''
        for line in bug_patch.splitlines():
            if line.startswith('+++ b/'):
                cur_file = PurePosixPath(line[6:].strip().replace('\\', '/')).as_posix()
            elif line.startswith('@@') and cur_file in excluded_norm:
                m_sym = re.search(r'@@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)', line)
                if m_sym:
                    touched_syms.add(m_sym.group(1))
        if touched_symbols_by_file:
            for fpath, syms in touched_symbols_by_file.items():
                if PurePosixPath(fpath.replace('\\', '/')).as_posix() in excluded_norm:
                    touched_syms.update(syms)
        sym_overlap = sorted(ex_syms & touched_syms)
        if sym_overlap:
            gates.append('overlaps_excluded_symbols:' + ','.join(sym_overlap))
    return gates


def _pytest_cmd(targets: list[str], *, report: bool = False) -> str:
    quoted = ' '.join(shlex.quote(t) for t in targets)
    summary = ' -rA' if report else ''
    return (
        'if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then '
        'source /opt/miniconda3/etc/profile.d/conda.sh; conda activate testbed; fi\n'
        f'PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q --tb=short --color=no{summary} {quoted}\n'
    )


_OUTCOME = re.compile(r'^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)')


def pytest_outcomes(text: str) -> list[dict]:
    """Node ids pytest actually reported, including parameter instances."""
    found = []
    for raw in (text or '').splitlines():
        match = _OUTCOME.match(raw.strip())
        if match:
            found.append({'nodeid': match.group(2), 'outcome': match.group(1).lower()})
    return found


_BLOCK_HEADER = re.compile(r'^_+\s+(\S.*?)\s+_+$')
_LOCATION = re.compile(r'^(.+?:\d+):\s+in\s+\S+')
_RUNTIME_EXC = re.compile(
    r'^E\s+((?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|StopIteration))\b(?::\s*(.*))?$'
)
_HARNESS_EXCS = {'SyntaxError', 'IndentationError', 'TabError', 'ImportError', 'ModuleNotFoundError'}


def _signature_from_block(lines: list[str]) -> dict | None:
    """Last assertion or runtime exception in one pytest failure block, bound to its own location."""
    location = None
    source = None
    found = None
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        located = _LOCATION.match(stripped)
        if located and not stripped.startswith('E '):
            location = located.group(1)
            source = None
            index += 1
            continue
        if re.match(r'^E\s+AssertionError\b', stripped):
            message = stripped.split('AssertionError', 1)[1].lstrip(':').strip()
            expected = []
            index += 1
            while index < len(lines):
                nxt = lines[index].strip()
                if not nxt.startswith('E '):
                    break
                detail = re.sub(r'^E\s+', '', nxt)
                if detail.startswith('Actual'):
                    break
                if detail.startswith('Expected'):
                    expected.append(detail)
                index += 1
            if location and source and message:
                found = {'location': location, 'source': source, 'message': message, 'expected': expected}
            continue
        exc_match = _RUNTIME_EXC.match(stripped)
        if exc_match:
            exc_type = exc_match.group(1)
            short_type = exc_type.rsplit('.', 1)[-1]
            exc_msg = (exc_match.group(2) or '').strip()
            index += 1
            while index < len(lines) and lines[index].strip().startswith('E '):
                index += 1
            if short_type not in _HARNESS_EXCS and location and source:
                message = f'{exc_type}: {exc_msg}' if exc_msg else exc_type
                found = {'location': location, 'source': source, 'message': message, 'expected': []}
            continue
        if stripped and not stripped.startswith('E ') and not stripped.startswith('During handling'):
            if location and not located and set(stripped) - set('^+-|'):
                source = stripped
        index += 1
    return found


def assertion_records(text: str) -> list[dict]:
    """Assertion signatures for failed node ids. The search stays inside each failure block."""
    failed_ids = []
    for item in pytest_outcomes(text):
        if item['outcome'] == 'failed' and item['nodeid'] not in failed_ids:
            failed_ids.append(item['nodeid'])
    blocks = []
    name = None
    body: list[str] = []
    for raw in (text or '').splitlines():
        header = _BLOCK_HEADER.match(raw.strip())
        if header:
            if name is not None:
                blocks.append((name, body))
            name = header.group(1).strip()
            body = []
            continue
        if 'short test summary' in raw and raw.strip().startswith('='):
            if name is not None:
                blocks.append((name, body))
                name = None
                body = []
            continue
        if name is not None:
            body.append(raw)
    if name is not None:
        blocks.append((name, body))
    records = []
    used = set()
    for header_name, lines in blocks:
        signature = _signature_from_block(lines)
        if not signature:
            continue
        matches = [node for node in failed_ids if node == header_name or node.endswith('::' + header_name)]
        nodeid = matches[0] if len(matches) == 1 else None
        signature['nodeid'] = nodeid
        signature['header'] = header_name
        if nodeid:
            used.add(nodeid)
        records.append(signature)
    unbound_nodes = [node for node in failed_ids if node not in used]
    unbound = [item for item in records if not item.get('nodeid')]
    if unbound and len(unbound) == len(unbound_nodes):
        for node, item in zip(unbound_nodes, unbound):
            item['nodeid'] = node
    public = []
    for item in records:
        if not item.get('nodeid') or not item.get('location') or not item.get('source') or not item.get('message'):
            continue
        public.append({
            'nodeid': item['nodeid'],
            'location': item['location'],
            'source': item['source'],
            'message': item['message'],
            'expected': list(item.get('expected') or []),
        })
    return public


def _assertion_key(record: dict) -> tuple:
    return (record.get('location') or '', record.get('source') or '', record.get('message') or '',
            tuple(record.get('expected') or []))


def _selector_hits(selector: str, nodeids: list[str]) -> list[str]:
    prefix = selector + ('[' if '::' in selector else '::')
    return [node for node in nodeids if node == selector or node.startswith(prefix)]


def verification_basis(variant: dict, verify: dict) -> dict:
    """The three facts a later grade must share with this variant's own check."""
    instance = (variant or {}).get('instance') or {}
    bug = (variant or {}).get('bug_patch') or ''
    output = (verify or {}).get('bug_output') or ''
    failed = []
    for item in pytest_outcomes(output):
        if item['outcome'] == 'failed' and item['nodeid'] not in failed:
            failed.append(item['nodeid'])
    bug_rc = (verify or {}).get('bug_rc')
    by_node = {item['nodeid']: item for item in assertion_records(output)}
    bound = [by_node[node] for node in failed if node in by_node]
    return {
        'image': instance.get('image') or '',
        'base_commit': instance.get('base_commit') or '',
        'bug_patch_sha256': sha256_text(bug),
        'target_tests': list((variant or {}).get('target_tests') or []),
        'nearby_tests': list((variant or {}).get('nearby_tests') or []),
        'clean_passed': (verify or {}).get('clean_rc') == 0,
        'bug_assertion_failed': bug_rc not in (0, None) and bool(failed) and len(bound) == len(failed),
        'revert_passed': (verify or {}).get('revert_rc') == 0,
        'failed_nodeids': failed,
        'failed_assertions': bound,
    }


def _basis_status(variant: dict) -> tuple[bool, bool, dict]:
    basis = (variant or {}).get('verification') or {}
    if not isinstance(basis, dict):
        basis = {}
    instance = (variant or {}).get('instance') or {}
    aligned = (
        basis.get('image') == (instance.get('image') or '')
        and basis.get('base_commit') == (instance.get('base_commit') or '')
        and basis.get('bug_patch_sha256') == sha256_text((variant or {}).get('bug_patch') or '')
        and list(basis.get('target_tests') or []) == list((variant or {}).get('target_tests') or [])
        and list(basis.get('nearby_tests') or []) == list((variant or {}).get('nearby_tests') or [])
    )
    complete = bool(basis.get('clean_passed') and basis.get('bug_assertion_failed') and basis.get('revert_passed'))
    return aligned, complete, basis


def _marked_rc(text: str, name: str) -> int | None:
    match = re.search(rf'^{name}=(-?\d+)$', text or '', re.M)
    return int(match.group(1)) if match else None


def _output_section(text: str, name: str, stops: tuple[str, ...]) -> str:
    marker = f'==={name}==='
    if marker not in (text or ''):
        return ''
    tail = text.split(marker, 1)[1]
    for stop in stops:
        end = f'==={stop}==='
        if end in tail:
            tail = tail.split(end, 1)[0]
    return tail


class DefectBaseError(RuntimeError):
    """The bug patch did not become the solver's fixed base."""


def establish_defect_base(env, base_commit: str, bug_patch: str) -> dict:
    """Reset to base_commit, apply the bug, and commit that tree as the solver base.

    A failed apply is a receipt. It does not leave a movable HEAD as the base.
    """
    commit = str(base_commit or '').strip()
    patch = bug_patch or ''
    receipt = {
        'applied': False,
        'base_commit': commit,
        'bug_patch_sha256': sha256_text(patch),
        'base': None,
        'reason': 'bug_patch_apply_failed',
    }
    if not commit or not patch.strip():
        receipt['reason'] = 'base_commit_unavailable' if not commit else 'empty_bug_patch'
        return receipt
    reset = env.execute(
        f'git reset --hard -q {shlex.quote(commit)} && git clean -fdq && git rev-parse HEAD')
    reset_out = reset.get('output') or ''
    if reset.get('returncode') or commit not in reset_out:
        receipt['reason'] = 'base_commit_unavailable'
        receipt['output'] = reset_out[-500:]
        return receipt
    payload = base64.b64encode(patch.encode('utf-8')).decode('ascii')
    applied = env.execute(
        f'printf %s {shlex.quote(payload)} | base64 -d > /tmp/rsi-bug.patch && '
        'git apply --whitespace=nowarn /tmp/rsi-bug.patch && rm -f /tmp/rsi-bug.patch')
    if applied.get('returncode'):
        receipt['reason'] = 'bug_patch_apply_failed'
        receipt['output'] = (applied.get('output') or '')[-500:]
        return receipt
    orphaned = env.execute(
        'rm -rf .git && git init -q && '
        'git add -A && git -c user.name=dev -c user.email=dev@local commit -q -m defect-base && '
        'git rev-parse HEAD')
    lines = [line.strip() for line in (orphaned.get('output') or '').splitlines() if line.strip()]
    head = lines[-1] if lines else ''
    if orphaned.get('returncode') or not re.fullmatch(r'[0-9a-f]{40}', head):
        receipt['reason'] = 'defect_base_unreadable'
        receipt['output'] = (orphaned.get('output') or '')[-500:]
        return receipt
    probe = env.execute(
        'parent=0; git rev-parse --verify HEAD^ >/dev/null 2>&1 && parent=1; '
        f'clean=0; git cat-file -e {shlex.quote(commit)} >/dev/null 2>&1 && clean=1; '
        'count=$(git rev-list --count --all); '
        'printf "PARENT=%s\\nCLEAN=%s\\nCOUNT=%s\\n" "$parent" "$clean" "$count"')
    isolated = dict(re.findall(r'^(PARENT|CLEAN|COUNT)=(\d+)$', probe.get('output') or '', re.M))
    receipt.update(root_has_no_parent=isolated.get('PARENT') == '0',
                   clean_commit_readable=isolated.get('CLEAN') == '1',
                   history_count=int(isolated['COUNT']) if isolated.get('COUNT', '').isdigit() else None)
    if probe.get('returncode') or isolated.get('PARENT') != '0' or isolated.get('CLEAN') != '0' or isolated.get('COUNT') != '1':
        receipt['reason'] = 'defect_history_visible'
        receipt['output'] = (probe.get('output') or '')[-500:]
        return receipt
    receipt.update(applied=True, reason='defect_base_ready', base=head)
    return receipt


def interpret_synth_grade(variant: dict, submitted_patch: str, output: str, *, container_rc=None) -> dict:
    """Turn one grade log into a behavior receipt. The container exit code is not the verdict."""
    instance = (variant or {}).get('instance') or {}
    aligned, complete, basis = _basis_status(variant)
    grade = {
        'resolved': False,
        'success': False,
        'checked_behavior': False,
        'reason': 'execution_record_missing',
        'variant_id': (variant or {}).get('id'),
        'image': instance.get('image'),
        'base_commit': instance.get('base_commit'),
        'bug_patch_sha256': sha256_text((variant or {}).get('bug_patch') or ''),
        'patch_sha256': sha256_text(submitted_patch or ''),
        'target_tests': list((variant or {}).get('target_tests') or []),
        'nearby_tests': list((variant or {}).get('nearby_tests') or []),
        'target_results': [],
        'nearby_results': [],
        'basis': {
            'clean_passed': bool(basis.get('clean_passed')),
            'bug_assertion_failed': bool(basis.get('bug_assertion_failed')),
            'revert_passed': bool(basis.get('revert_passed')),
            'failed_nodeids': list(basis.get('failed_nodeids') or []),
        },
        'contrary': [],
        'failures': [],
        'new_failures': [],
        'container_rc': container_rc,
        'container_name': None,
        'test_output': (output or '')[-4000:],
    }
    if not (submitted_patch or '').strip():
        grade['reason'] = 'empty_patch'
        return grade
    if not aligned:
        grade['reason'] = 'verification_not_aligned'
        return grade
    if not complete:
        grade['reason'] = 'verification_basis_missing'
        return grade
    if not grade['target_tests']:
        grade['reason'] = 'missing_target_tests'
        return grade
    text = output or ''
    named = re.search(r'^GRADE_CONTAINER=(\S+)$', text, re.M)
    if named:
        grade['container_name'] = named.group(1)
    if container_rc == 137 or 'GRADE_TIMEOUT=1' in text:
        grade['reason'] = 'grade_timeout'
        return grade
    if container_rc not in (0, None):
        grade['reason'] = 'execution_interrupted'
        return grade
    if not any(token in text for token in ('RESET_RC=', 'BUG_APPLY_RC=', 'PATCH_APPLY_RC=', '===')):
        grade['reason'] = 'execution_record_missing'
        return grade
    reset_rc = _marked_rc(text, 'RESET_RC')
    bug_apply = _marked_rc(text, 'BUG_APPLY_RC')
    patch_apply = _marked_rc(text, 'PATCH_APPLY_RC')
    if reset_rc is None:
        grade['reason'] = 'execution_record_missing'
        return grade
    if reset_rc != 0:
        grade['reason'] = 'base_commit_unavailable'
        return grade
    if bug_apply is None:
        grade['reason'] = 'execution_record_missing'
        return grade
    if bug_apply != 0:
        grade['reason'] = 'bug_patch_apply_failed'
        return grade
    if patch_apply is None:
        grade['reason'] = 'execution_record_missing'
        return grade
    if patch_apply != 0:
        grade['reason'] = 'patch_apply_failed'
        return grade
    target_text = _output_section(text, 'TARGETS', ('NEARBY',))
    nearby_text = _output_section(text, 'NEARBY', ())
    if 'ERROR collecting' in target_text or 'errors during collection' in target_text:
        grade['reason'] = 'collection_failed'
        return grade
    target_rows = pytest_outcomes(target_text)
    nearby_rows = pytest_outcomes(nearby_text)
    grade['target_results'] = target_rows
    grade['nearby_results'] = nearby_rows
    phase = _phase_record(text, 'TARGET', target_rows, grade['target_tests'])
    if phase:
        grade['reason'] = phase
        return grade
    known_ids = [node for node in (basis.get('failed_nodeids') or []) if isinstance(node, str)]
    target_ids = [item['nodeid'] for item in target_rows]
    if any(node not in target_ids for node in known_ids):
        grade['reason'] = 'execution_record_missing'
        return grade
    nearby_phase = None
    if grade['nearby_tests']:
        if 'ERROR collecting' in nearby_text or 'errors during collection' in nearby_text:
            grade['reason'] = 'collection_failed'
            return grade
        nearby_phase = _phase_record(text, 'NEARBY', nearby_rows, grade['nearby_tests'])
        if nearby_phase in ('execution_record_missing', 'execution_inconsistent', 'collection_failed'):
            grade['reason'] = nearby_phase
            return grade
    observed = {item['nodeid']: item for item in assertion_records(target_text)}
    basis_map = {item['nodeid']: item for item in (basis.get('failed_assertions') or [])
                 if isinstance(item, dict) and item.get('nodeid')}
    failed_nodes = []
    for item in target_rows:
        if item['outcome'] != 'passed' and item['nodeid'] not in failed_nodes:
            failed_nodes.append(item['nodeid'])
    persists = []
    unexpected = []
    unresolved = []
    for node in failed_nodes:
        seen = observed.get(node)
        original = basis_map.get(node)
        if not seen or not original:
            unresolved.append(node)
            continue
        record = {'nodeid': node, 'location': seen['location'], 'source': seen['source'],
                  'message': seen['message'], 'expected': list(seen.get('expected') or [])}
        if _assertion_key(seen) == _assertion_key(original):
            persists.append(record)
        else:
            unexpected.append({**record, 'basis': {
                'location': original.get('location'), 'source': original.get('source'),
                'message': original.get('message'), 'expected': list(original.get('expected') or []),
            }})
    grade['failures'] = persists
    grade['new_failures'] = unexpected
    if unresolved:
        grade['reason'] = 'assertion_unresolved'
        return grade
    if unexpected:
        grade['checked_behavior'] = True
        grade['reason'] = 'unexpected_assertion_failed'
        grade['contrary'] = [item['nodeid'] for item in unexpected]
        return grade
    if persists:
        grade['checked_behavior'] = True
        grade['reason'] = 'target_assertion_persists'
        grade['contrary'] = [item['nodeid'] for item in persists]
        return grade
    if nearby_phase:
        grade['reason'] = nearby_phase
        return grade
    if grade['nearby_tests']:
        nearby_failed = []
        for item in nearby_rows:
            if item['outcome'] == 'failed' and item['nodeid'] not in nearby_failed:
                nearby_failed.append(item['nodeid'])
        if nearby_failed:
            grade['checked_behavior'] = True
            grade['reason'] = 'nearby_regression_failed'
            grade['contrary'] = nearby_failed
            return grade
    grade['checked_behavior'] = True
    grade['success'] = True
    grade['resolved'] = True
    grade['reason'] = 'distinguishing_tests_passed'
    return grade


def _phase_record(text: str, name: str, rows: list[dict], selectors: list[str]) -> str | None:
    """A phase supports a verdict only when its completion record matches the node results."""
    rc = _marked_rc(text, f'{name}_RC')
    complete = _marked_rc(text, f'{name}_COMPLETE')
    if rc is None or complete != 1:
        return 'execution_record_missing'
    if not rows:
        return 'execution_record_missing'
    if any(item['outcome'] == 'error' and '::' not in item['nodeid'] for item in rows):
        return 'collection_failed'
    nodeids = [item['nodeid'] for item in rows]
    if any(not _selector_hits(selector, nodeids) for selector in selectors):
        return 'execution_record_missing'
    if all(item['outcome'] == 'skipped' for item in rows):
        return 'all_skipped'
    failed = any(item['outcome'] in ('failed', 'error') for item in rows)
    passed = all(item['outcome'] == 'passed' for item in rows)
    if rc == 0 and passed:
        return None
    if rc == 1 and failed:
        return None
    return 'execution_inconsistent'


def _docker_bytes(value) -> bytes:
    if not value:
        return b''
    if isinstance(value, bytes):
        return value
    return str(value).encode('utf-8', 'replace')


def _remove_grade_container(name: str) -> None:
    subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=60)


def _docker_run_script(image: str, script: str, *, timeout: int = 300) -> tuple[int, str]:
    """Run one named container. A timeout removes that container before returning."""
    name = 'rsi-grade-' + uuid.uuid4().hex[:12]
    command = ['docker', 'run', '--name', name, '--rm', '-i', '--network', 'none', '--memory', '2g',
               '--cpus', '2', '-w', '/testbed', image, 'bash', '-s']
    try:
        res = subprocess.run(command, input=script.encode('utf-8'), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _remove_grade_container(name)
        partial = _docker_bytes(exc.stdout) + _docker_bytes(exc.stderr)
        text = partial.decode('utf-8', 'replace')
        return 137, f'GRADE_CONTAINER={name}\nGRADE_TIMEOUT=1\n{text}'
    if res.returncode == 137:
        _remove_grade_container(name)
    out = _docker_bytes(res.stdout).decode('utf-8', 'replace') + _docker_bytes(res.stderr).decode('utf-8', 'replace')
    return res.returncode, out


def _verify_variant_in_docker(image: str, base_commit: str, bug_patch: str,
                              target_tests: list[str], nearby_tests: list[str]) -> dict:
    if not target_tests:
        return {'passed': False, 'gates': ['missing_target_tests'], 'bug_output': ''}
    b64 = base64.b64encode(bug_patch.encode('utf-8')).decode('ascii')
    nearby = [t for t in nearby_tests if t not in target_tests]
    script = (
        'set +e\ncd /testbed\n'
        'git config --global --add safe.directory /testbed || true\n'
        f'git reset --hard -q {base_commit}\ngit clean -fdq\n'
        "find /testbed -name '*.pyc' -delete 2>/dev/null || true\n"
        "echo '===STEP_CLEAN==='\n" + _pytest_cmd(target_tests)
        + 'echo "CLEAN_RC=$?"\n'
        f"printf %s '{b64}' | base64 -d > /tmp/rsi-bug.patch\n"
        'git apply --whitespace=nowarn /tmp/rsi-bug.patch\n'
        'echo "APPLY_RC=$?"\n'
        "echo '===STEP_BUG==='\n" + _pytest_cmd(target_tests)
        + 'echo "BUG_RC=$?"\n'
    )
    if nearby:
        script += "echo '===STEP_NEARBY_BUG==='\n" + _pytest_cmd(nearby) + 'echo "NEARBY_BUG_RC=$?"\n'
    script += (
        f'git reset --hard -q {base_commit}\ngit clean -fdq\n'
        "echo '===STEP_REVERT==='\n" + _pytest_cmd(target_tests)
        + 'echo "REVERT_RC=$?"\n'
    )
    _, combined = _docker_run_script(image, script, timeout=300)

    def _rc(name: str) -> int | None:
        m = re.search(rf'^{name}=(-?\d+)$', combined, re.M)
        return int(m.group(1)) if m else None

    clean_rc, apply_rc, bug_rc, nearby_rc, revert_rc = (
        _rc('CLEAN_RC'), _rc('APPLY_RC'), _rc('BUG_RC'), _rc('NEARBY_BUG_RC'), _rc('REVERT_RC')
    )
    bug_section = ''
    if '===STEP_BUG===' in combined:
        tail = combined.split('===STEP_BUG===', 1)[1]
        for stop in ('===STEP_NEARBY_BUG===', '===STEP_REVERT==='):
            if stop in tail:
                tail = tail.split(stop, 1)[0]
        bug_section = tail.strip()

    gates: list[str] = []
    if clean_rc != 0:
        gates.append(f'clean_tests_failed(rc={clean_rc})')
    if apply_rc != 0:
        gates.append(f'bug_patch_apply_failed(rc={apply_rc})')
    if bug_rc == 0 or bug_rc is None:
        gates.append(f'bug_did_not_fail_target_tests(rc={bug_rc})')
    else:
        crash = LOW_LEVEL_CRASH_RE.search(bug_section)
        if crash:
            gates.append(f'low_level_crash:{crash.group(0)}')
    if revert_rc != 0:
        gates.append(f'revert_did_not_restore_pass(rc={revert_rc})')
    return {
        'passed': not gates,
        'gates': gates,
        'clean_rc': clean_rc,
        'apply_rc': apply_rc,
        'bug_rc': bug_rc,
        'nearby_bug_rc': nearby_rc,
        'revert_rc': revert_rc,
        'bug_output': bug_section,
    }


def _clean_failure_excerpt(bug_output: str, *, max_chars: int = 1200) -> str:
    """Strip pytest banner/timing and legacy harness boilerplate from failure output for clean BM25 retrieval."""
    raw_text = bug_output or ''
    if 'Failure output:' in raw_text:
        raw_text = raw_text.split('Failure output:', 1)[1]
    lines: list[str] = []
    for raw in raw_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if re.fullmatch(r'[=_-]{4,}.*[=_-]{4,}', s) or re.fullmatch(r'[.FExs]+\s+\[\d+%\]', s):
            continue
        if s.startswith('BUG_RC=') or re.match(r'^\d+\s+failed\b.*\bin\s+[\d.]+s\b', s):
            continue
        if any(phrase in s for phrase in ('checked out in /testbed', 'Do not edit test files', 'restores all test files', 'Work only inside /testbed', 'Fix the bug in production code inside /testbed')):
            continue
        lines.append(raw.rstrip())
    return '\n'.join(lines)[-max_chars:].strip()


def _build_variant_texts(
    repo: str,
    issue_description: str,
    target_tests: list[str],
    bug_output: str,
) -> tuple[str, str]:
    """Build (problem_statement_for_retrieval, solver_prompt) cleanly separated from harness boilerplate."""
    issue = ' '.join((issue_description or '').split()).strip()
    excerpt = _clean_failure_excerpt(bug_output)
    tests_block = '\n'.join(f'- {t}' for t in target_tests)

    ps_parts: list[str] = []
    if issue:
        ps_parts.append(issue)
    if target_tests:
        ps_parts.append('Failing tests:\n' + tests_block)
    if excerpt:
        ps_parts.append('Failure details:\n' + excerpt)
    problem_statement = '\n\n'.join(ps_parts).strip()

    prompt_parts: list[str] = [f'Repository: {repo} (/testbed)']
    if issue:
        prompt_parts.append(f'Issue:\n{issue}')
    if target_tests:
        prompt_parts.append('Failing test(s):\n' + tests_block)
    if (bug_output or '').strip():
        prompt_parts.append('Failure output:\n' + (bug_output or '').strip()[-2400:])
    prompt_parts.append('Fix the bug in production code inside /testbed without modifying test files.')
    solver_prompt = '\n\n'.join(prompt_parts)
    return problem_statement, solver_prompt


def _make_model_caller(config: dict, model_factory=Model) -> tuple[Callable[[str, str], str], dict]:
    usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0}
    model_cfg = config.get('skill_editor_model') or config['judge_model']
    client = model_factory(model_cfg)

    def call(system_prompt: str, user_prompt: str) -> str:
        resp = client.query([
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ])
        if hasattr(client, 'stats'):
            st = client.stats()
            usage['calls'] = int(st.get('calls') or 0)
            usage['input_tokens'] = int(st.get('input_tokens') or 0)
            usage['output_tokens'] = int(st.get('output_tokens') or 0)
        else:
            usage['calls'] += 1
        return resp.get('content') or ''

    return call, usage


def _execute_search_code(act: dict, excluded_norm: set[str], exec_fn: Callable[[str], tuple[int, str]]) -> dict:
    """Run non-empty content grep with alias support and explicit zero-match feedback."""
    pat = ''
    for key in ('pattern', 'query', 'regex', 'text', 'needle'):
        val = act.get(key)
        if isinstance(val, str) and val.strip():
            pat = val.strip()
            break
    sub = '.'
    for key in ('path', 'dir', 'directory', 'subpath'):
        val = act.get(key)
        if isinstance(val, str) and val.strip():
            sub = val.strip()
            break
    if not pat:
        return {
            'rc': 1,
            'pattern': '',
            'path': sub,
            'error': "search_code requires non-empty 'pattern' (grep regex/text). To find files by filename, use action 'list_files'.",
        }
    rc, out = exec_fn(f'grep -REIn -- {shlex.quote(pat)} {shlex.quote(sub)} | head -n 60')
    lines = [ln for ln in out.splitlines() if not any(ln.startswith(ex + ':') for ex in excluded_norm)]
    if not lines:
        return {
            'rc': rc,
            'pattern': pat,
            'path': sub,
            'matches': 0,
            'output': f'No matches found for pattern {pat!r} in {sub!r} (excluding excluded_files). Try a broader pattern or list_files.',
        }
    return {
        'rc': rc,
        'pattern': pat,
        'path': sub,
        'matches': len(lines),
        'output': '\n'.join(lines)[:4000],
    }


def _execute_list_files(act: dict, excluded_norm: set[str], exec_fn: Callable[[str], tuple[int, str]]) -> dict:
    """List repository files by directory and optional filename glob."""
    sub = '.'
    for key in ('path', 'dir', 'directory', 'subpath'):
        val = act.get(key)
        if isinstance(val, str) and val.strip():
            sub = val.strip()
            break
    name = ''
    for key in ('name', 'glob', 'pattern', 'filter'):
        val = act.get(key)
        if isinstance(val, str) and val.strip():
            name = val.strip()
            break
    name_clause = f' -iname {shlex.quote(name)}' if name else ''
    cmd = (
        f"find {shlex.quote(sub)} -maxdepth 5 -type f"
        " ! -path '*/.git/*' ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*'"
        f"{name_clause} | sed 's|^\\./||' | sort | head -n 80"
    )
    rc, out = exec_fn(cmd)
    files = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip() not in excluded_norm]
    if not files:
        return {
            'rc': rc,
            'path': sub,
            'name': name,
            'count': 0,
            'output': f'No files found under {sub!r}' + (f' matching {name!r}' if name else '') + '.',
        }
    return {
        'rc': rc,
        'path': sub,
        'name': name,
        'count': len(files),
        'output': '\n'.join(files)[:4000],
    }


def _format_diverge_ledger(history: list[dict]) -> list[str]:
    """Format a compact, parameterized ledger of every turn so the model never forgets read files or searches."""
    rows: list[str] = []
    for h in history:
        turn = h.get('turn', '?')
        act = h.get('action') or 'err'
        rc = h.get('rc', '-')
        detail = ''
        if act == 'read_source':
            detail = f" {h.get('path','')}:{h.get('line_range','')}"
        elif act == 'search_code':
            detail = f" pat={h.get('pattern','')!r} path={h.get('path','.')!r} hits={h.get('matches','?')}"
        elif act in ('list_files', 'find_files'):
            detail = f" path={h.get('path','.')!r} name={h.get('name','')!r} count={h.get('count','?')}"
        elif act == 'run_pytest':
            detail = f" targets={h.get('targets', [])}"
        elif act == 'apply_edit':
            detail = f" {h.get('path','')}"
        err = f" ERR={str(h['error'])[:80]}" if h.get('error') else ''
        th = str(h.get('thought') or '')[:80]
        rows.append(f"t{turn}:{act}{detail} rc={rc}{err} | {th}")
    return rows


def _compact_recent_history(history: list[dict], *, full_last: int = 8, summary_prev: int = 10) -> list[dict]:
    """Keep full output for recent turns and compact summaries for earlier turns to prevent 6-turn amnesia."""
    window = history[-(full_last + summary_prev):]
    cutoff = max(0, len(window) - full_last)
    out: list[dict] = []
    for idx, entry in enumerate(window):
        item = dict(entry)
        if idx < cutoff and isinstance(item.get('output'), str) and len(item['output']) > 600:
            item['output'] = item['output'][:600] + '\n...[earlier turn truncated; see Ledger/re-read only if needed]'
        out.append(item)
    return out


def _execute_apply_edit(act: dict, excluded_norm: set[str], exec_fn: Callable[[str], tuple[int, str]]) -> dict:
    """Validate and apply one exact source edit inside the diverge container, returning applied diff."""
    raw_path = ''
    for key in ('path', 'file', 'file_path'):
        val = act.get(key)
        if isinstance(val, str) and val.strip():
            raw_path = val.strip()
            break
    if not raw_path:
        return {'rc': 1, 'path': '', 'error': "apply_edit requires non-empty 'path'"}
    rel = PurePosixPath(raw_path.replace('\\', '/')).as_posix()
    if rel.startswith('./'):
        rel = rel[2:]
    if rel in excluded_norm or _is_test_path(rel):
        return {'rc': 1, 'path': rel, 'error': f'editing {rel} is forbidden'}

    old_s: str | None = None
    for key in ('old_text', 'old', 'search', 'target', 'before', 'original'):
        if key in act and act[key] is not None:
            old_s = str(act[key])
            break
    new_s: str | None = None
    for key in ('new_text', 'new', 'replace', 'replacement', 'after', 'updated'):
        if key in act and act[key] is not None:
            new_s = str(act[key])
            break
    if not old_s:
        return {
            'rc': 1,
            'path': rel,
            'error': "apply_edit requires non-empty 'old_text' matching exact source lines (and 'new_text' for replacement)",
        }
    if new_s is None:
        return {
            'rc': 1,
            'path': rel,
            'error': "apply_edit requires 'new_text' (pass empty string '' only to delete old_text)",
        }
    if old_s == new_s:
        return {'rc': 1, 'path': rel, 'error': "apply_edit no-op: 'old_text' and 'new_text' are identical"}

    py = (
        'import pathlib, sys\n'
        f'rel = {rel!r}\n'
        'p = pathlib.Path(rel)\n'
        'if not p.is_file():\n'
        '    print(f"ERROR: file not found: {rel}")\n'
        '    sys.exit(2)\n'
        "text = p.read_text(encoding='utf-8')\n"
        f'old = {old_s!r}\n'
        f'new = {new_s!r}\n'
        'count = text.count(old)\n'
        'if count == 0:\n'
        '    print(f"ERROR: old_text not found in {rel}. Re-read exact lines and indentation before retrying.")\n'
        '    sys.exit(2)\n'
        'if count > 1:\n'
        '    print(f"ERROR: old_text matched {count} occurrences in {rel}. Include more surrounding context lines to make old_text unique.")\n'
        '    sys.exit(2)\n'
        "p.write_text(text.replace(old, new, 1), encoding='utf-8')\n"
    )
    b64 = base64.b64encode(py.encode('utf-8')).decode('ascii')
    cmd = (
        f"python -c \"import base64; exec(base64.b64decode('{b64}'))\" "
        f"&& git -c core.quotepath=false diff -- {shlex.quote(rel)}"
    )
    rc, out = exec_fn(cmd)
    result = {'rc': rc, 'path': rel, 'output': out[:2000]}
    if rc != 0:
        result['error'] = (out.strip()[:300] or f'apply_edit failed with rc={rc}')
    return result


def synthesize_variant_in_docker(
    mechanism: Mechanism,
    task: dict,
    model_call: Callable[[str, str], str],
    out_dir: Path,
    *,
    max_turns: int = 36,
    allow_same_file: bool = False,
    prediction_context=None,
) -> dict:
    """Synthesize a verified cross-path variant strictly from the task's <= t snapshot."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inst = task.get('instance') or {}
    image, base_commit, repo = inst.get('image') or '', inst.get('base_commit') or '', inst.get('repo') or mechanism.repo
    if not image or not base_commit:
        return {'accepted': False, 'reason': 'missing_image_or_base_commit', 'variant': None}

    cname = 'rsi-exp-div-' + uuid.uuid4().hex[:10]
    subprocess.run(
        ['docker', 'run', '-d', '--rm', '--network', 'none', '--memory', '1g', '--cpus', '1',
         '--name', cname, '-w', '/testbed', image, 'sleep', '30m'],
        check=True, capture_output=True, timeout=120,
    )

    def _exec(cmd: str, timeout: int = 90) -> tuple[int, str]:
        try:
            res = subprocess.run(['docker', 'exec', '-i', cname, 'bash', '-s'],
                                 input=cmd.encode('utf-8'), capture_output=True, timeout=timeout)
            return res.returncode, (res.stdout or b'').decode('utf-8', 'replace') + (res.stderr or b'').decode('utf-8', 'replace')
        except subprocess.TimeoutExpired as exc:
            raw_out = exc.stdout if isinstance(exc.stdout, bytes) else (exc.stdout or '').encode('utf-8')
            raw_err = exc.stderr if isinstance(exc.stderr, bytes) else (exc.stderr or '').encode('utf-8')
            tail = (raw_out.decode('utf-8', 'replace') + raw_err.decode('utf-8', 'replace'))[-1500:]
            return 124, (tail + f'\n[command timed out after {timeout}s; narrow pytest targets to specific test file/nodeid]').strip()

    history: list[dict] = []
    excluded_norm = set() if allow_same_file else {PurePosixPath(p.replace('\\', '/')).as_posix() for p in mechanism.excluded_files}
    submission = None
    give_up_reason = ''
    try:
        _exec(f'git config --global --add safe.directory /testbed || true; git reset --hard -q {base_commit} && git clean -fdq')
        mech_dict = mechanism.to_dict()
        if allow_same_file:
            mech_dict['excluded_files'] = []
        context_payload = {'repo': repo, 'mechanism': mech_dict, 'max_turns': max_turns}
        if prediction_context:
            context_payload['prediction_context'] = prediction_context
        context = json.dumps(context_payload, ensure_ascii=False, indent=2)
        for turn in range(1, max_turns + 1):
            turns_left = max_turns - turn + 1
            ledger = _format_diverge_ledger(history)
            note = f'Turn {turn}/{max_turns} (remaining={turns_left}).'
            if turns_left <= 2:
                note += ' FINAL TURNS: call submit_variant NOW if verified, otherwise give_up.'
            elif turns_left <= 10:
                note += ' Converge now: pick your best candidate path, run_pytest clean -> apply_edit -> run_pytest fail -> submit_variant (or give_up).'
            elif turn >= 12 and not any(h.get('action') == 'apply_edit' for h in history):
                note += ' Reminder: do not keep re-reading files already in Ledger; test a clean target_test and apply_edit soon.'
            raw = model_call(
                DIVERGE_SYSTEM_PROMPT,
                context + '\n\n' + note
                + '\nLedger:\n- ' + ('\n- '.join(ledger) if ledger else '(none)')
                + '\n\nRecent:\n' + json.dumps(_compact_recent_history(history), ensure_ascii=False, indent=2),
            )
            try:
                act = parse_json_reply(raw)
            except Exception as exc:  # noqa: BLE001
                history.append({'turn': turn, 'error': f'invalid_json: {exc}'})
                continue
            thought = str(act.get('thought') or '')[:200]
            kind = act.get('action')
            if kind == 'give_up':
                give_up_reason = str(act.get('reason') or 'agent gave up')
                history.append({'turn': turn, 'thought': thought, 'action': kind, 'reason': give_up_reason})
                break
            if kind == 'search_code':
                search_res = _execute_search_code(act, excluded_norm, _exec)
                history.append({'turn': turn, 'thought': thought, 'action': kind, **search_res})
            elif kind in ('list_files', 'find_files'):
                list_res = _execute_list_files(act, excluded_norm, _exec)
                history.append({'turn': turn, 'thought': thought, 'action': 'list_files', **list_res})
            elif kind == 'read_source':
                raw_path_full = str(act.get('path') or '')
                range_str = str(act.get('line_range') or '')
                if ':' in raw_path_full:
                    raw_path, tail = raw_path_full.split(':', 1)
                    if not range_str and any(ch.isdigit() for ch in tail):
                        range_str = tail
                else:
                    raw_path = raw_path_full
                rel = PurePosixPath(raw_path.replace('\\', '/')).as_posix()
                start_val = act.get('start_line') or act.get('start') or act.get('from_line')
                end_val = act.get('end_line') or act.get('end') or act.get('to_line')
                if not start_val and range_str:
                    m_rng = re.match(r'^\s*(\d+)(?:\s*[-:]\s*(\d+))?', range_str)
                    if m_rng:
                        start_val = int(m_rng.group(1))
                        if m_rng.group(2) and not end_val:
                            end_val = int(m_rng.group(2))
                start = max(1, int(start_val or 1))
                count = min(200, max(1, (int(end_val) - start + 1) if (end_val and not act.get('lines') and not act.get('count')) else int(act.get('lines') or act.get('count') or 100)))
                if rel in excluded_norm:
                    history.append({'turn': turn, 'thought': thought, 'action': kind, 'error': f'{rel} is excluded'})
                    continue
                rc, out = _exec(f"set -o pipefail; nl -ba -- {shlex.quote(rel)} | sed -n '{start},{start + count - 1}p'")
                history.append({'turn': turn, 'thought': thought, 'action': kind, 'path': rel, 'line_range': f'{start}-{start + count - 1}', 'rc': rc, 'output': out[:6000]})
            elif kind == 'run_pytest':
                targets = [str(t) for t in (act.get('targets') or []) if str(t).strip()]
                rc, out = _exec(_pytest_cmd(targets), timeout=120)
                history.append({'turn': turn, 'thought': thought, 'action': kind, 'targets': targets, 'rc': rc, 'output': out[-5000:]})
            elif kind == 'apply_edit':
                edit_res = _execute_apply_edit(act, excluded_norm, _exec)
                history.append({'turn': turn, 'thought': thought, 'action': kind, **edit_res})
            elif kind == 'reset_workdir':
                rc, _ = _exec(f'git reset --hard -q {base_commit} && git clean -fdq')
                history.append({'turn': turn, 'thought': thought, 'action': kind, 'rc': rc})
            elif kind == 'submit_variant':
                _, bug_patch = _exec(f'git -c core.quotepath=false diff {base_commit}')
                submission = {
                    'bug_patch': bug_patch,
                    'touched_symbols_by_file': _detect_touched_symbols_in_container(bug_patch, _exec),
                    'issue_description': str(act.get('issue_description') or '').strip(),
                    'target_tests': [str(t) for t in (act.get('target_tests') or []) if str(t).strip()],
                    'nearby_tests': [str(t) for t in (act.get('nearby_tests') or []) if str(t).strip()],
                    'rationale': str(act.get('rationale') or ''),
                }
                history.append({'turn': turn, 'thought': thought, 'action': kind})
                break
            else:
                history.append({'turn': turn, 'thought': thought, 'action': str(kind or ''), 'rc': 1,
                                'error': f'unknown action {kind!r}; use list_files, search_code, read_source, run_pytest, apply_edit, reset_workdir, submit_variant, or give_up'})

        # Grace wrap-up turn: if the loop ended right after a failing test on a non-empty edit, let the agent submit cleanly.
        if not submission and not give_up_reason:
            _, pending_diff = _exec(f'git -c core.quotepath=false diff {base_commit}')
            last_pytest = next((h for h in reversed(history) if h.get('action') == 'run_pytest'), None)
            if pending_diff.strip() and last_pytest and last_pytest.get('rc') not in (0, None, 4, 5):
                wrap_note = (
                    f'FINAL WRAP-UP (Turn {max_turns + 1}): Your workspace already has a non-empty diff and a failing test run '
                    f'({last_pytest.get("targets")}). Return ONLY `submit_variant` with issue_description/target_tests/nearby_tests/rationale NOW, or `give_up`.'
                )
                raw = model_call(
                    DIVERGE_SYSTEM_PROMPT,
                    context + '\n\n' + wrap_note
                    + '\nLedger:\n- ' + '\n- '.join(_format_diverge_ledger(history))
                    + '\n\nRecent:\n' + json.dumps(_compact_recent_history(history, full_last=4, summary_prev=6), ensure_ascii=False, indent=2),
                )
                try:
                    act = parse_json_reply(raw)
                    kind = act.get('action')
                    thought = str(act.get('thought') or '')[:200]
                    if kind == 'submit_variant':
                        submission = {
                            'bug_patch': pending_diff,
                            'touched_symbols_by_file': _detect_touched_symbols_in_container(pending_diff, _exec),
                            'issue_description': str(act.get('issue_description') or '').strip(),
                            'target_tests': [str(t) for t in (act.get('target_tests') or []) if str(t).strip()],
                            'nearby_tests': [str(t) for t in (act.get('nearby_tests') or []) if str(t).strip()],
                            'rationale': str(act.get('rationale') or ''),
                        }
                        history.append({'turn': max_turns + 1, 'thought': thought, 'action': kind})
                    elif kind == 'give_up':
                        give_up_reason = str(act.get('reason') or 'agent gave up on wrap-up')
                        history.append({'turn': max_turns + 1, 'thought': thought, 'action': kind, 'reason': give_up_reason})
                except Exception as exc:  # noqa: BLE001
                    history.append({'turn': max_turns + 1, 'error': f'wrap_up_invalid_json: {exc}'})
    finally:
        subprocess.run(['docker', 'rm', '-f', cname], capture_output=True, timeout=30)

    write_json(out_dir / 'diverge-trace.json', history)
    if not submission:
        res = {'accepted': False, 'reason': give_up_reason or 'turn_budget_exhausted', 'variant': None,
               'history': history}
        write_json(out_dir / 'diverge-result.json', res)
        return res

    verify = _verify_variant_in_docker(image, base_commit, submission['bug_patch'],
                                       submission['target_tests'], submission['nearby_tests'])
    write_json(out_dir / 'host-verify.json', verify)
    gates = validate_variant_patch(
        submission['bug_patch'], mechanism.excluded_files,
        excluded_symbols=mechanism.excluded_symbols, allow_same_file=allow_same_file,
        touched_symbols_by_file=submission.get('touched_symbols_by_file'),
    ) + list(verify['gates'])
    vid = f"synth-{mechanism.mechanism_id.removeprefix('mech-')}-{sha256_text(submission['bug_patch'])[:8]}"
    problem_statement, prompt = _build_variant_texts(
        repo,
        submission.get('issue_description', ''),
        submission['target_tests'],
        verify.get('bug_output') or '',
    )
    variant = {
        'id': vid,
        'benchmark': 'synth-debug',
        'source_task': task['id'],
        'mechanism_id': mechanism.mechanism_id,
        'instance': {
            'instance_id': task['id'],
            'repo': repo,
            'base_commit': base_commit,
            'image': image,
            'problem_statement': problem_statement,
        },
        'issue_description': submission.get('issue_description', ''),
        'prompt': prompt,
        'bug_patch': submission['bug_patch'],
        'target_tests': submission['target_tests'],
        'nearby_tests': submission['nearby_tests'] if verify.get('nearby_bug_rc') == 0 else [],
        'nearby_passed': verify.get('nearby_bug_rc') == 0 if submission['nearby_tests'] else True,
        'rationale': submission['rationale'],
        'gates': gates,
        'accepted': not gates,
    }
    variant['verification'] = verification_basis(variant, verify)
    write_json(out_dir / 'variant.json', variant)
    return {'accepted': not gates, 'gates': gates, 'variant': variant, 'history': history}


def _orphan_synth_backend(task: dict, folder, config: dict):
    from rsi.benchmarks.backends import SWEBackend

    class _OrphanSynthBackend(SWEBackend):
        def __init__(self, t, f, c):
            super().__init__(t, f, c)
            instance = t.get('instance') or {}
            receipt = establish_defect_base(self.env, instance.get('base_commit') or '', t.get('bug_patch') or '')
            write_json(Path(f) / 'defect-base.json', receipt)
            if not receipt['applied']:
                try:
                    self.close()
                finally:
                    raise DefectBaseError(receipt['reason'])
            self.base = receipt['base']

    return _OrphanSynthBackend(task, folder, config)


def _grade_synth_variant(variant: dict, submitted_patch: str, grade_dir: Path) -> dict:
    """Rebuild the same defect in a fresh container, then apply the solver patch."""
    grade_dir = Path(grade_dir)
    grade_dir.mkdir(parents=True, exist_ok=True)
    aligned, complete, _basis = _basis_status(variant)
    if not (submitted_patch or '').strip() or not aligned or not complete or not (variant.get('target_tests') or []):
        grade = interpret_synth_grade(variant, submitted_patch or '', '', container_rc=None)
        write_json(grade_dir / 'grade.json', {key: value for key, value in grade.items() if key != 'test_output'})
        return grade
    inst = variant['instance']
    targets = list(variant.get('target_tests') or [])
    nearby = [t for t in (variant.get('nearby_tests') or []) if t not in targets]
    bug_b64 = base64.b64encode((variant.get('bug_patch') or '').encode('utf-8')).decode('ascii')
    sub_b64 = base64.b64encode(submitted_patch.encode('utf-8')).decode('ascii')
    touched_tests = _patch_stats(submitted_patch)['test_files']
    restore = '\n'.join(
        f"git checkout {shlex.quote(inst['base_commit'])} -- {shlex.quote(tf)} || rm -f -- {shlex.quote(tf)}"
        for tf in touched_tests)
    script = (
        'set +e\ncd /testbed\ngit config --global --add safe.directory /testbed || true\n'
        f"git reset --hard -q {shlex.quote(inst['base_commit'])} && git clean -fdq\n"
        'reset_rc=$?\necho RESET_RC=$reset_rc\n'
        'if [ "$reset_rc" -ne 0 ]; then exit 0; fi\n'
        f"printf %s {shlex.quote(bug_b64)} | base64 -d > /tmp/rsi-bug.patch\n"
        'git apply --whitespace=nowarn /tmp/rsi-bug.patch\n'
        'bug_rc=$?\necho BUG_APPLY_RC=$bug_rc\n'
        'if [ "$bug_rc" -ne 0 ]; then exit 0; fi\n'
        f"printf %s {shlex.quote(sub_b64)} | base64 -d > /tmp/rsi-sub.patch\n"
        'git apply --whitespace=nowarn /tmp/rsi-sub.patch\n'
        'patch_rc=$?\necho PATCH_APPLY_RC=$patch_rc\n'
        'if [ "$patch_rc" -ne 0 ]; then exit 0; fi\n'
        f'{restore}\n'
        "find /testbed -name '*.pyc' -delete 2>/dev/null || true\n"
        "echo '===TARGETS==='\n" + _pytest_cmd(targets, report=True)
        + 'target_rc=$?\necho TARGET_RC=$target_rc\necho TARGET_COMPLETE=1\n'
        + ("echo '===NEARBY==='\n" + _pytest_cmd(nearby, report=True)
           + 'nearby_rc=$?\necho NEARBY_RC=$nearby_rc\necho NEARBY_COMPLETE=1\n' if nearby else '')
    )
    rc, out = _docker_run_script(inst['image'], script, timeout=300)
    (grade_dir / 'test_output.txt').write_text(out, encoding='utf-8')
    grade = interpret_synth_grade(variant, submitted_patch, out, container_rc=rc)
    write_json(grade_dir / 'grade.json', {key: value for key, value in grade.items() if key != 'test_output'})
    return grade


def _solve_progressive_variant(
    variant: dict,
    candidate_skill: Path,
    config: dict,
    out_dir: Path,
    *,
    mechanism: Mechanism | None,
    mount,
    model_factory,
    backend_factory,
    grade_fn,
) -> dict:
    """Solve from a temporary tree. The official tree file and pointer are only read."""
    if not isinstance(mechanism, Mechanism):
        raise ValueError('progressive_tree variant solving needs the candidate Mechanism')
    if mount is None:
        raise ValueError('progressive_tree variant solving needs an explicit CheckMount')
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_identity = official_tree_identity()
    repo_bytes = repo_identity['path'].read_bytes()
    pointer_bytes = (ROOT / 'skills/progressive/current.json').read_bytes()
    active_path = configured_tree_path(config)
    active_bytes = active_path.read_bytes()
    if active_path == repo_identity['path']:
        identity = repo_identity
    else:
        identity = {'path': active_path, 'tree': str(active_path),
                    'version': hashlib.sha256(active_bytes).hexdigest()}
    staged = stage_mechanism_tree(load_tree(identity['path']), mechanism, out_dir / 'candidate-tree.yaml', mount)
    public_skill = withhold_candidate_text(candidate_skill, mechanism, out_dir / 'public-skill')
    solver_config = copy.deepcopy(config)
    routing = dict(solver_config.get('skill_routing') or {})
    routing['enabled'] = False
    repository = dict(solver_config.get('repository_skill') or {})
    repository['enabled'] = False
    solver_config['skill_routing'] = routing
    solver_config['repository_skill'] = repository
    solver_config['progressive_tree'] = {
        'enabled': True, 'tree': str(staged['path']), 'allocation': 'shared',
        'capture_disclosure_baseline': True, 'disclosure_leaf_id': staged['leaf_id'],
    }
    result, backend = execute_one(
        variant, 0, out_dir / 'rollout-0', public_skill, solver_config,
        backend_factory=backend_factory or _orphan_synth_backend, model_factory=model_factory,
    )
    defect_path = out_dir / 'rollout-0' / 'defect-base.json'
    defect = None
    if defect_path.is_file():
        try:
            defect = json.loads(defect_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            defect = None
    try:
        if isinstance(defect, dict) and defect.get('applied') is False:
            grade = {
                'resolved': False, 'success': False, 'checked_behavior': False,
                'reason': defect.get('reason') or 'bug_patch_apply_failed',
                'defect_base': defect, 'test_output': '',
            }
        else:
            grade = (grade_fn or _grade_synth_variant)(variant, result.get('artifact') or '', out_dir / 'grade')
    finally:
        if backend is not None:
            backend.close()
    if (repo_identity['path'].read_bytes() != repo_bytes
            or (ROOT / 'skills/progressive/current.json').read_bytes() != pointer_bytes
            or active_path.read_bytes() != active_bytes):
        raise RuntimeError('official skill tree changed during verification')
    record = verification_from_navigation(
        result.get('tree_navigation') or [], load_tree(staged['path']),
        target_leaf_id=staged['leaf_id'], target_version=staged['version'],
        check_id=staged['check_id'], secret_text=mechanism.invariant_behavior.strip(),
        operation_entry=mechanism.candidate_skill_bullet.strip(),
        session=f'{out_dir.name}/rollout-0',
    )
    record.update(official_tree=identity['tree'], official_version=identity['version'],
                  rollout=result.get('rollout'), solve_status=result.get('status'),
                  score_resolved=bool(grade.get('resolved')),
                  declares_skill_effective=False, written_back=False)
    write_json(out_dir / 'progressive-verification.json', record)
    return {
        'resolved': bool(grade.get('resolved')),
        'status': result.get('status'),
        'skipped_solver': False,
        'artifact': result.get('artifact') or '',
        'trajectory': result,
        'test_output': grade.get('test_output') or '',
        'context_text': '',
        'receipt': None,
        'route_id': None,
        'usage': result.get('usage') or {},
        'verification': record,
        'grade': grade,
    }


def solve_synth_variant(
    variant: dict,
    temp_pool: RepositoryPool,
    seed_files: dict[str, str],
    candidate_skill: Path,
    config: dict,
    out_dir: Path,
    *,
    model_factory=Model,
    counter_factory=None,
    route_only_check_bullet: str | None = None,
    route_unit_id: str | None = None,
    require_full_block: bool = False,
    mechanism: Mechanism | None = None,
    mount=None,
    backend_factory=None,
    grade_fn=None,
) -> dict:
    """Solve one accepted variant.

    With progressive_tree disabled, route through experience mode and skip the
    solver when the checked block was not injected. With progressive_tree
    enabled, start from a temporary tree and do not run that BM25 precheck.
    """
    out_dir = Path(out_dir)
    if progressive_tree_enabled(config):
        return _solve_progressive_variant(
            variant, candidate_skill, config, out_dir, mechanism=mechanism, mount=mount,
            model_factory=model_factory, backend_factory=backend_factory, grade_fn=grade_fn,
        )
    route_dir = out_dir / 'route'
    route_dir.mkdir(parents=True, exist_ok=True)
    # Guarantee retrieval uses a boilerplate-free problem_statement even for legacy variant dicts.
    route_variant = variant
    inst = variant.get('instance') or {}
    if isinstance(inst, dict) and not str(inst.get('problem_statement') or '').strip():
        ps, _ = _build_variant_texts(
            inst.get('repo', ''),
            str(variant.get('issue_description') or ''),
            list(variant.get('target_tests') or []),
            str(variant.get('prompt') or ''),
        )
        route_variant = {**variant, 'instance': {**inst, 'problem_statement': ps}}
    routed, runtime, receipt = experience_route_task(
        route_variant, temp_pool, seed_files, candidate_skill, config, route_dir,
        model_factory=model_factory, counter_factory=counter_factory,
    )
    if route_only_check_bullet is not None:
        if require_full_block:
            inj = check_block_accepted(route_only_check_bullet, routed.context.text, receipt, route_unit_id)
        else:
            inj = check_rule_injected(route_only_check_bullet, routed.context.text)
        if not inj['injected']:
            return {
                'resolved': False,
                'status': 'NotInjected',
                'skipped_solver': True,
                'artifact': '',
                'trajectory': None,
                'test_output': '',
                'context_text': routed.context.text,
                'receipt': receipt,
                'route_id': receipt.get('route_id'),
                'usage': {},
            }
    rollout_dir = out_dir / 'rollout-0'
    result, backend = execute_one(
        variant, 0, rollout_dir, candidate_skill, config,
        backend_factory=_orphan_synth_backend, model_factory=model_factory,
        skill_context=routed.context, runtime_skill=runtime,
    )
    try:
        grade = _grade_synth_variant(variant, result.get('artifact') or '', out_dir / 'grade')
    finally:
        if backend is not None:
            backend.close()
    return {
        'resolved': grade['resolved'],
        'status': result.get('status'),
        'skipped_solver': False,
        'artifact': result.get('artifact') or '',
        'trajectory': result,
        'test_output': grade.get('test_output') or '',
        'context_text': routed.context.text,
        'receipt': receipt,
        'route_id': receipt.get('route_id'),
        'usage': result.get('usage') or {},
    }


def _verify_on_progressive_tree(
    task: dict,
    pool: RepositoryPool,
    seed_files: dict[str, str],
    base_skill: Path,
    base_changes: dict[str, str],
    folder: Path,
    config: dict,
    *,
    mechanism: Mechanism | None,
    mount,
    variant: dict | None,
    model_factory,
    backend_factory,
    grade_fn,
) -> dict:
    """Read one candidate on a temporary tree and leave the skill store unchanged."""
    if not isinstance(mechanism, Mechanism) or mount is None or not isinstance(variant, dict):
        raise ValueError('progressive tree verification needs the current Mechanism, CheckMount, and variant')
    exp_dir = Path(folder) / 'expansion'
    exp_dir.mkdir(parents=True, exist_ok=True)
    identity = official_tree_identity()
    official_bytes = identity['path'].read_bytes()
    pointer_bytes = (ROOT / 'skills/progressive/current.json').read_bytes()
    skill_path = Path(base_skill) / 'SKILL.md'
    skill_bytes = skill_path.read_bytes() if skill_path.is_file() else None
    experience_text = base_changes.get('SKILL.md')
    solve = solve_synth_variant(
        variant, pool, seed_files, base_skill, config, exp_dir / 'solve-m0',
        model_factory=model_factory, mechanism=mechanism, mount=mount,
        backend_factory=backend_factory, grade_fn=grade_fn,
    )
    if identity['path'].read_bytes() != official_bytes or (ROOT / 'skills/progressive/current.json').read_bytes() != pointer_bytes:
        raise RuntimeError('official skill tree changed during verification')
    if skill_bytes is not None and skill_path.read_bytes() != skill_bytes:
        raise RuntimeError('failure experience text changed during verification')
    if base_changes.get('SKILL.md') != experience_text:
        raise RuntimeError('failure experience text changed during verification')
    record = solve.get('verification') or {}
    out = {
        'mode': 'progressive_tree',
        'decision': 'verification_only_not_written',
        'accepted': False,
        'written_back': False,
        'changes': {},
        'mechanism_id': mechanism.mechanism_id,
        'variant_id': variant.get('id'),
        'task_id': task.get('id'),
        'verification': record,
        'solve_status': solve.get('status'),
        'score_resolved': bool(solve.get('resolved')),
        'declares_skill_effective': False,
    }
    write_json(exp_dir / 'expansion.json', out)
    return out


def run_task_expansion(
    task: dict,
    repo: str,
    pool: RepositoryPool,
    seed_files: dict[str, str],
    base_skill: Path,
    base_changes: dict[str, str],
    results: list[dict],
    scores: dict[int, dict],
    supervision: dict | None,
    folder: Path,
    config: dict,
    *,
    model_factory=Model,
    counter_factory=None,
    diverge_fn=None,
    solve_variant_fn=None,
    evolve_practice_fn=None,
    model_call: Callable[[str, str], str] | None = None,
    verification_only: bool = False,
    strict_block: bool = False,
    protect_blocks: bool = False,
    mechanism: Mechanism | None = None,
    mount=None,
    variant: dict | None = None,
    backend_factory=None,
    grade_fn=None,
) -> dict:
    """Execute opt-in expansion (mech_direct / ordinary_practice / mech_practice) for one task.

    `verification_only` runs the cross-path, route-first, M0→M1 loop even when `mode` is off.
    It does not read a Trace2Skill analysis report. `strict_block` accepts a block only when the
    route receipt selects its unit and the solver context contains the full block text.
    Progressive tree mode verifies the supplied M0 and variant, then returns without writing.
    """
    opts = expansion_settings(config)
    if progressive_tree_enabled(config):
        return _verify_on_progressive_tree(
            task, pool, seed_files, base_skill, base_changes, folder, config,
            mechanism=mechanism, mount=mount, variant=variant, model_factory=model_factory,
            backend_factory=backend_factory, grade_fn=grade_fn,
        )
    mode = opts['mode']
    if mode == 'off' and not verification_only:
        return {'mode': 'off', 'decision': 'disabled', 'accepted': False, 'changes': {}}

    exp_dir = Path(folder) / 'expansion'
    exp_dir.mkdir(parents=True, exist_ok=True)
    evidence = extract_failure_evidence(
        task, results, scores, folder, include_analysis_report=not verification_only)
    if evidence is None:
        out = {'mode': mode, 'decision': 'no_failure_evidence', 'accepted': False, 'changes': {}}
        write_json(exp_dir / 'expansion.json', out)
        return out

    usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0}
    if model_call is None:
        model_call, usage = _make_model_caller(config, model_factory=model_factory)

    try:
        mech = induce_mechanism(evidence, model_call)
    except Exception as exc:  # noqa: BLE001
        out = {'mode': mode, 'decision': 'induce_failed', 'accepted': False, 'changes': {}, 'error': str(exc), 'usage': usage}
        write_json(exp_dir / 'expansion.json', out)
        return out

    base_skill_md = base_changes.get('SKILL.md')
    if base_skill_md is None:
        base_skill_md = (Path(base_skill) / 'SKILL.md').read_text(encoding='utf-8')
    def _place(skill_md: str, bullet: str, mechanism_id: str) -> str:
        if protect_blocks:
            return insert_block(skill_md, format_protected_item(bullet, mechanism_id))
        return append_bullet_to_skill_md(skill_md, bullet)

    def _injection(bullet: str, solve: dict, unit_id: str | None) -> dict:
        if strict_block:
            return check_block_accepted(bullet, solve.get('context_text') or '', solve.get('receipt'), unit_id)
        return check_rule_injected(bullet, solve.get('context_text') or '')

    def _recheck_task(item: dict) -> dict:
        inst = item.get('instance') if isinstance(item.get('instance'), dict) else {}
        return {
            'id': item.get('id') or task['id'],
            'prompt': item.get('prompt') or '',
            'benchmark': item.get('benchmark') or task.get('benchmark') or 'swe',
            'instance': inst,
        }

    skill_md_m0 = _place(base_skill_md, mech.candidate_skill_bullet, mech.mechanism_id)
    write_json(exp_dir / 'mechanism.json', mech.to_dict())

    # Arm A: Mech-Direct — propose M0 as a single SKILL.md experience block without practice.
    if mode == 'mech_direct' and not verification_only:
        out = {
            'mode': mode,
            'decision': 'mech_direct_proposed',
            'accepted': True,
            'mechanism_id': mech.mechanism_id,
            'block_source_path': 'SKILL.md',
            'bullet': mech.candidate_skill_bullet,
            'changes': {'SKILL.md': skill_md_m0},
            'usage': usage,
        }
        write_json(exp_dir / 'expansion.json', out)
        return out

    # Synthesize cross-path variant on current <= t snapshot.
    div_runner = diverge_fn or (
        lambda m, t, d: synthesize_variant_in_docker(
            m, t, model_call, d, max_turns=opts['max_diverge_turns'], allow_same_file=opts['allow_same_file']
        )
    )
    try:
        div_res = div_runner(mech, task, exp_dir / 'diverge')
    except Exception as exc:  # noqa: BLE001
        if not verification_only:
            raise
        div_res = {'accepted': False, 'reason': f'{type(exc).__name__}: {exc}', 'error': str(exc),
                   'variant': None, 'history': []}
    if not isinstance(div_res, dict):
        div_res = {'accepted': False, 'reason': 'runtime_error', 'error': 'diverge returned a non-dict',
                   'variant': None, 'history': []}
    if not div_res.get('accepted') or not div_res.get('variant'):
        search = classify_diverge(div_res)
        out = {
            'mode': mode,
            'decision': 'no_valid_variant',
            'accepted': False,
            'mechanism_id': mech.mechanism_id,
            'changes': {},
            'diverge_reason': div_res.get('reason') or div_res.get('gates'),
            'diverge_class': search['class'],
            'fallback_eligible': search['eligible'] if verification_only else False,
            'inspected_paths': search['inspected_paths'],
            'injection_outcome': 'not_applicable',
            'fallback': 'none',
            'usage': usage,
        }
        write_json(exp_dir / 'expansion.json', out)
        return out
    variant = div_res['variant']

    # Stage base_changes + single M0 block in SKILL.md into an isolated temporary RepositoryPool copy.
    staged_m0_changes = dict(base_changes) | {'SKILL.md': skill_md_m0}
    temp_pool_m0, cand_m0 = stage_temp_pool(
        pool.root, repo, seed_files, staged_m0_changes, exp_dir / 'temp-pool-m0',
        maintenance=pool.maintenance, training_run_id=f"{task['id']}-m0",
    )
    m0_unit_id = find_block_unit_id(temp_pool_m0, repo, mech.candidate_skill_bullet)

    def _run_solve(var, tpool, cskill, sdir, *, check_bullet: str | None = None, unit_id: str | None = None):
        if solve_variant_fn is not None:
            return solve_variant_fn(var, tpool, cskill, sdir)
        return solve_synth_variant(
            var, tpool, seed_files, cskill, config, sdir,
            model_factory=model_factory, counter_factory=counter_factory,
            route_only_check_bullet=check_bullet,
            route_unit_id=unit_id,
            require_full_block=strict_block,
        )

    check_m0 = mech.candidate_skill_bullet if (mode == 'mech_practice' or verification_only) else None
    solve1 = _run_solve(variant, temp_pool_m0, cand_m0, exp_dir / 'solve-m0',
                        check_bullet=check_m0, unit_id=m0_unit_id)

    # Arm B: Ordinary practice — feed shared trajectory into Trace2Skill on candidate snapshot.
    if mode == 'ordinary_practice' and not verification_only:
        try:
            if evolve_practice_fn is not None:
                proposal = evolve_practice_fn(variant, solve1, cand_m0, exp_dir / 'practice-evolve', config)
            else:
                traj = dict(solve1.get('trajectory') or {'rollout': 0, 'artifact': solve1.get('artifact', ''), 'status': solve1.get('status')})
                traj.setdefault('rollout', 0)
                p_scores = {0: {'graded': True, 'success': bool(solve1.get('resolved')), 'artifact_sha256': sha256_text(traj.get('artifact', ''))}}
                p_sup = build_all_supervision(variant, [traj], 0, p_scores)
                proposal = evolve_skill(variant, [traj], cand_m0, config, model_factory,
                                        folder=exp_dir / 'practice-evolve', supervision=p_sup, prepared_evidence=([], {}))
            p_changes = proposal.get('changes') or {}
            merged = {'SKILL.md': skill_md_m0} | p_changes
            out = {
                'mode': mode,
                'decision': 'ordinary_practice_updated' if p_changes else 'ordinary_practice_kept_m0',
                'accepted': True,
                'mechanism_id': mech.mechanism_id,
                'variant_id': variant['id'],
                'block_unit_id': m0_unit_id,
                'route_id': solve1.get('route_id'),
                'changes': merged,
                'usage': usage,
            }
        except Exception as exc:  # noqa: BLE001
            out = {
                'mode': mode,
                'decision': 'ordinary_practice_error',
                'accepted': False,
                'mechanism_id': mech.mechanism_id,
                'variant_id': variant['id'],
                'block_unit_id': m0_unit_id,
                'route_id': solve1.get('route_id'),
                'changes': {},
                'error': str(exc),
                'usage': usage,
            }
        write_json(exp_dir / 'expansion.json', out)
        return out

    # Arm C: Block-level inspection & revision (`mech_practice`).
    inj1 = _injection(mech.candidate_skill_bullet, solve1, m0_unit_id)
    block_score1 = extract_block_score(solve1.get('receipt'), m0_unit_id)
    non_inj = None if inj1['injected'] else diagnose_non_injection('SKILL.md', solve1.get('receipt'), unit_id=m0_unit_id)
    resolved1 = solve1.get('resolved') is True
    status1 = solve1.get('status')
    h_infra = '' if resolved1 else harness_infra_reason(solve1.get('test_output') or '')
    infra_failed = bool(solve1.get('error')) or (status1 in INFRA_STATUSES and not resolved1) or bool(h_infra)
    if inj1.get('injected') and resolved1:
        injection_outcome = 'injected_solved'
    elif inj1.get('injected'):
        injection_outcome = 'injected_unsolved'
    else:
        injection_outcome = 'not_injected'

    base_out = {
        'mode': mode,
        'mechanism_id': mech.mechanism_id,
        'variant_id': variant['id'],
        'block_source_path': 'SKILL.md',
        'block_unit_id': m0_unit_id,
        'block_routing': block_score1,
        'route_id': solve1.get('route_id'),
        'skipped_initial_solver': bool(solve1.get('skipped_solver')),
        'initial_injection': inj1,
        'injection_outcome': injection_outcome,
        'injection_match': inj1.get('match'),
        'non_injection_diagnosis': non_inj,
        'initial_resolved': resolved1,
        'initial_status': status1,
        'fallback_eligible': False,
        'fallback': 'none',
        'diverge_class': 'variant_found',
        'usage': usage,
    }

    if inj1['injected'] and resolved1:
        out = {**base_out, 'decision': 'kept_compatible', 'accepted': True,
               'bullet': mech.candidate_skill_bullet, 'changes': {'SKILL.md': skill_md_m0}}
        if protect_blocks:
            out['protected_block'] = format_protected_item(mech.candidate_skill_bullet, mech.mechanism_id)
            out['recheck_task'] = _recheck_task(variant)
        write_json(exp_dir / 'expansion.json', {k: v for k, v in out.items() if not str(k).startswith('_')})
        out['_validated_skill_md'] = skill_md_m0
        return out

    if inj1['injected'] and infra_failed:
        out = {**base_out, 'decision': 'infra_skip', 'accepted': False, 'changes': {},
               'note': f'status={status1!r} harness={h_infra!r}'}
        write_json(exp_dir / 'expansion.json', out)
        return out

    if not inj1['injected'] and non_inj and non_inj['reason'] in ('budget_skipped', 'curator_excluded'):
        dec = 'budget_skip' if non_inj['reason'] == 'budget_skipped' else 'curator_excluded'
        out = {**base_out, 'decision': dec, 'accepted': False, 'changes': {}}
        write_json(exp_dir / 'expansion.json', out)
        return out

    if opts['max_retests'] < 1:
        out = {**base_out, 'decision': 'rejected_no_retest_budget', 'accepted': False, 'changes': {}}
        write_json(exp_dir / 'expansion.json', out)
        return out

    revise_mode = 'trigger' if not inj1['injected'] else 'residual'
    rev_ev = {
        'variant_prompt': (variant.get('prompt') or '')[:3000],
        'variant_bug_patch': (variant.get('bug_patch') or '')[:4000] if revise_mode == 'residual' else '',
        'solve_status': status1,
        'block_routing': block_score1,
        'non_injection_diagnosis': non_inj,
        'artifact': (solve1.get('artifact') or '')[:6000] if revise_mode == 'residual' else '',
        'test_output_tail': (solve1.get('test_output') or '')[-3000:] if revise_mode == 'residual' else '',
    }
    try:
        revision = revise_mechanism_rule(mech, revise_mode, rev_ev, model_call)
    except Exception as exc:  # noqa: BLE001
        out = {**base_out, 'decision': f'rejected_revision_error_{revise_mode}', 'accepted': False, 'changes': {}, 'error': str(exc)}
        write_json(exp_dir / 'expansion.json', out)
        return out

    # Swap ONLY this block (base_skill_md + M1), leaving all other blocks untouched.
    skill_md_m1 = _place(base_skill_md, revision['candidate_skill_bullet'], mech.mechanism_id)
    temp_pool_m1, cand_m1 = stage_temp_pool(
        pool.root, repo, seed_files, dict(base_changes) | {'SKILL.md': skill_md_m1}, exp_dir / 'temp-pool-m1',
        maintenance=pool.maintenance, training_run_id=f"{task['id']}-m1",
    )
    m1_unit_id = find_block_unit_id(temp_pool_m1, repo, revision['candidate_skill_bullet'])
    solve2 = _run_solve(variant, temp_pool_m1, cand_m1, exp_dir / 'retest-m1',
                        check_bullet=revision['candidate_skill_bullet'], unit_id=m1_unit_id)
    inj2 = _injection(revision['candidate_skill_bullet'], solve2, m1_unit_id)
    block_score2 = extract_block_score(solve2.get('receipt'), m1_unit_id)
    resolved2 = solve2.get('resolved') is True

    if inj2['injected'] and resolved2:
        dec = 'trigger_revised_accepted' if revise_mode == 'trigger' else 'residual_revised_accepted'
        out = {
            **base_out,
            'decision': dec,
            'accepted': True,
            'bullet': revision['candidate_skill_bullet'],
            'revision': revision,
            'retest_block_unit_id': m1_unit_id,
            'retest_block_routing': block_score2,
            'retest_route_id': solve2.get('route_id'),
            'retest_injection': inj2,
            'retest_resolved': resolved2,
            'changes': {'SKILL.md': skill_md_m1},
        }
        if protect_blocks:
            out['protected_block'] = format_protected_item(revision['candidate_skill_bullet'], mech.mechanism_id)
            out['recheck_task'] = _recheck_task(variant)
        write_json(exp_dir / 'expansion.json', {k: v for k, v in out.items() if not str(k).startswith('_')})
        out['_validated_skill_md'] = skill_md_m1
        return out
    else:
        dec = 'rejected_after_trigger_revision' if revise_mode == 'trigger' else 'rejected_after_residual_revision'
        out = {
            **base_out,
            'decision': dec,
            'accepted': False,
            'revision': revision,
            'retest_block_unit_id': m1_unit_id,
            'retest_block_routing': block_score2,
            'retest_route_id': solve2.get('route_id'),
            'retest_injection': inj2,
            'retest_resolved': resolved2,
            'changes': {},
        }
    write_json(exp_dir / 'expansion.json', {k: v for k, v in out.items() if not str(k).startswith('_')})
    return out
