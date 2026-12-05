"""Mechanism induction, validation, temporary RepositoryPool staging, and 3-way route diagnosis."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from rsi.core.common import read_json
from rsi.skills.directory import INDEX_PATH, read_skill_directory
from rsi.skills.documents import ANALYZER_ONLY_TOOLS
from rsi.skills.index import build_index
from rsi.skills.repository_skill import RepositoryPool, units_from_snapshot

TEST_FUNC_RE = re.compile(r"(?<![/\\])\btest_[a-zA-Z0-9_]{3,}\b(?!\.py\b)")
ANALYZER_SIGNAL_RE = re.compile(r"\bACTION\s*:\s*TASK_COMPLETE\b")
HARNESS_INFRA_RE = re.compile(
    r"(?:ERROR:\s+(?:not found|file or directory not found)|no tests ran|collected 0 items)",
    re.I,
)
INFRA_STATUSES = {'ActionFormatFailed', 'LimitsExceeded', 'Error', 'error', None, ''}

REQUIRED_MECH_FIELDS = (
    'category',
    'trigger_conditions',
    'anti_pattern',
    'invariant_behavior',
    'check',
    'applicability_boundary',
    'candidate_skill_bullet',
)

INDUCE_SYSTEM_PROMPT = """You are a senior software-engineering Skill Optimizer.
Given a real task failure from an agent rollout (failed patch W, passing fix F if available, failure excerpt, and diagnosis report), abstract ONE general, reusable mid-level engineering mechanism M0.

CRITICAL RULES:
1. Ground EVERY claim strictly in the provided evidence.
2. Generalize to a reusable engineering mechanism that can occur in MULTIPLE files/functions across repositories, NOT a one-off repo singleton.
3. NEVER mention Trace2Skill analyzer-only tools (`evaluate_diagnostic_patch`, `run_probe`, `read_evidence`, `read_source`) or `ACTION: TASK_COMPLETE`.
4. NEVER mention specific hidden test function names (`test_...`) or PR/milestone IDs in `candidate_skill_bullet`. For online within-repository evolution, concrete source file paths, class/method/enum names, and visible test module paths (`tests/test_foo.py`) ARE encouraged when they help later milestones in the same repository.
5. `candidate_skill_bullet` MUST be a single-line markdown bullet (`- **<Short Title>:** when <trigger>, <actionable invariant>.`).
6. Return ONLY a valid JSON object with keys:
   `category`, `facet` (one of: `input`, `validate`, `output`, `config`, `state`, `error`, `api`, `io`, `other`),
   `secondary_facet` (optional second applicable facet from the same list, or `""` if single-domain),
   `trigger_conditions`, `anti_pattern`, `invariant_behavior`, `check`,
   `applicability_boundary`, `candidate_skill_bullet`, `search_hints` (list of 2-5 grep keywords),
   `excluded_symbols` (list of 1-5 specific function/method names touched by the origin failure).
7. If `analysis_report` is empty, ground every claim in `wrong_patch`, `failure_output`, `trajectory_excerpt`, and `cross_rollout_summary` only.
8. When `cross_rollout_summary` (or multiple verified diagnosis reports) is provided, synthesize the MOST RECURRING / SHARED failure mechanism across failed rollouts rather than overfitting to one rollout's isolated typo or one-off mistake.
9. When `synth_track` is provided (dual-track mode: Track 1 = peer rollout-0..3 failure analysis; Track 2 = rollout-4's unsupervised H0 hypothesis tested in action as `h0_verified` or `h0_refuted`), fuse BOTH tracks into ONE single unified mechanism M0: if `h0_verified`, combine what peers got wrong with the verified invariant/check that made rollout-4 pass; if `h0_refuted`, combine peer failure root causes with the specific assumption in H0 that failed formal verification.
"""

REVISE_TRIGGER_PROMPT = """You refine ONLY the retrieval trigger phrasing of a single Skill experience block M0.

M0 was staged as a single experience block bullet in SKILL.md (`## Common Fix Pitfalls`), but BM25/lognormal block scoring fell below the retrieval threshold on a cross-path variant of the same failure mechanism.
- IMPORTANT INDEXING CONTRACT: ONLY the single line `candidate_skill_bullet` is written into SKILL.md and indexed by BM25 (`trigger_conditions` is metadata only and NOT indexed). Place all retrieval-relevant phrasing directly inside `candidate_skill_bullet`'s bold title and `when <condition>` clause.
- Bridge symptom-level and code-level vocabulary: pair general observable symptom terms (e.g., invalid input/value errors, mismatched output formatting, ignored config overrides, cleanup failures) with code-level mechanism terms, while keeping the bullet concise and natural (<= 50 words).
- Anti-stuffing guardrail: do NOT stuff broad unrelated keywords just to inflate BM25; every term must accurately describe when this specific failure mechanism occurs.
- NEVER hardcode specific test function names (`test_...`), single-file paths, or analyzer-only tools (`read_evidence`, `read_source`, `run_probe`, `evaluate_diagnostic_patch`, `ACTION: TASK_COMPLETE`).
- Keep the core invariant action intact as ONE single-line markdown bullet (`- **...:** when ..., ...`).
- Return ONLY JSON: {"trigger_conditions": "...", "candidate_skill_bullet": "- **...:** when ..., ...", "revision_reason": "..."}
"""

REVISE_RESIDUAL_PROMPT = """You perform residual refinement (M0 -> M1) on a Skill rule after a cross-path execution failure.

The Solver ACTUALLY RECEIVED M0 in its prompt context, finished normally (Submitted), yet STILL FAILED the cross-path variant tests.
- Inspect why reading M0 did not prevent the failure (missing boundary condition, ambiguous action, or missing local check).
- Rewrite M0 into a sharper single-line bullet M1 that closes this execution gap WITHOUT hardcoding variant-specific filenames, symbols, or test names.
- NEVER mention analyzer-only tools (`read_evidence`, `read_source`, `run_probe`, `evaluate_diagnostic_patch`) or `ACTION: TASK_COMPLETE` or `test_...` names.
- Return ONLY JSON: {"trigger_conditions": "...", "applicability_boundary": "...", "candidate_skill_bullet": "- **...:** when ..., ...", "revision_reason": "..."}
"""


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


def _norm(text: str) -> str:
    return ' '.join((text or '').split())


def parse_json_reply(raw: str) -> dict:
    """Extract the first JSON object from an LLM response (tolerant of fences and trailing prose)."""
    text = (raw or '').strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find('{')
    if start < 0:
        raise ValueError(f'No JSON object found in model reply: {text[:200]!r}')
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(text, start)
    if not isinstance(obj, dict):
        raise ValueError(f'Expected JSON object, got {type(obj).__name__}')
    return obj


def validate_skill_bullet(bullet: str, *, allow_visible_test_names: bool = False) -> list[str]:
    """Static leakage & format check for candidate Skill bullets."""
    issues: list[str] = []
    text = (bullet or '').strip()
    if not text:
        return ['empty_bullet']
    if '\n' in text:
        issues.append('bullet_must_be_single_line')
    if not text.startswith('- '):
        issues.append('bullet_must_start_with_dash')
    low = text.lower()
    for tool in ANALYZER_ONLY_TOOLS:
        if tool.lower() in low:
            issues.append(f'analyzer_tool_leakage:{tool}')
    if ANALYZER_SIGNAL_RE.search(text):
        issues.append('analyzer_signal_leakage:ACTION: TASK_COMPLETE')
    if not allow_visible_test_names:
        leaked_tests = sorted(set(TEST_FUNC_RE.findall(text)))
        if leaked_tests:
            issues.append('hidden_test_name_leakage:' + ','.join(leaked_tests[:3]))
    if len(text) > 2400:
        issues.append('bullet_too_long')
    return issues


def _clean_routing_line(text: str, limit: int = 280) -> str:
    cleaned = re.sub(r'[\r\n\[\]<>]+', ' ', text or '')
    cleaned = ' '.join(cleaned.split()).strip()
    return cleaned[:limit] or 'Diagnosing and fixing software bugs matching this failure pattern.'


def build_reference_card(mechanism_id: str, bullet: str, trigger_conditions: str) -> tuple[str, str]:
    """Format a validated schema-1 reference card path and markdown text (files-mode compatibility)."""
    issues = validate_skill_bullet(bullet)
    if issues:
        raise ValueError('Invalid candidate skill bullet: ' + '; '.join(issues))
    clean_bullet = bullet.strip()
    m_title = re.match(r'-\s*\*\*([^*]+?)(?::)?\*\*', clean_bullet)
    title = _clean_routing_line(m_title.group(1) if m_title else mechanism_id, limit=160)
    trigger = _clean_routing_line(trigger_conditions, limit=280)
    slug = re.sub(r'[^A-Za-z0-9_-]+', '-', mechanism_id).strip('-') or 'candidate-mech'
    ref_rel = f'references/{slug}.md'
    card_text = f'# {title}\n\nApplies when: {trigger}\n\n{clean_bullet}\n'
    return ref_rel, card_text


def append_bullet_to_skill_md(
    skill_md_text: str,
    bullet: str,
    *,
    section_heading: str = '## Common Fix Pitfalls',
) -> str:
    """Append one validated experience block bullet under `section_heading` in SKILL.md."""
    issues = validate_skill_bullet(bullet)
    if issues:
        raise ValueError('Invalid candidate skill bullet: ' + '; '.join(issues))
    clean_bullet = bullet.strip()
    old_text = skill_md_text or ''
    if clean_bullet in old_text:
        return old_text
    if section_heading in old_text:
        lines = old_text.splitlines()
        out_lines = []
        inserted = False
        in_section = False
        for line in lines:
            if not inserted and line.strip() == section_heading:
                in_section = True
                out_lines.append(line)
                continue
            if in_section and line.startswith('## ') and line.strip() != section_heading:
                if out_lines and out_lines[-1].strip() == '':
                    out_lines.insert(len(out_lines) - 1, clean_bullet)
                else:
                    out_lines.append(clean_bullet)
                inserted = True
                in_section = False
            out_lines.append(line)
        if not inserted:
            out_lines.append(clean_bullet)
        return '\n'.join(out_lines).rstrip() + '\n'
    return old_text.rstrip() + f'\n\n{section_heading}\n\n{clean_bullet}\n'


def find_block_unit_id(pool: RepositoryPool, repo: str, bullet: str) -> str | None:
    """Locate the deterministic Experience `unit_id` for a single candidate block bullet."""
    target_norm = _norm(bullet)
    title_match = re.match(r'-\s*\*\*([^*]+?)(?::)?\*\*', (bullet or '').strip())
    target_title = _norm(title_match.group(1)) if title_match else ''
    for snapshot, meta in pool.snapshots():
        if meta.get('source_repo') != repo:
            continue
        units = units_from_snapshot(snapshot, meta)
        for u in units:
            if target_norm and target_norm in _norm(u.markdown):
                return u.unit_id
        if target_title and len(target_title) >= 8:
            for u in units:
                if target_title in _norm(u.heading) or target_title in _norm(u.markdown):
                    return u.unit_id
    return None


def extract_block_score(receipt: dict | None, unit_id: str | None) -> dict:
    """Extract block-level BM25 score, floor, and status for one `unit_id` from skill-route.json."""
    if not isinstance(receipt, dict) or not unit_id:
        return {'unit_id': unit_id, 'bm25_score': None, 'min_score_floor': None, 'status': None}
    floor = (receipt.get('retrieval') or {}).get('min_score_floor')
    row = next((r for r in (receipt.get('candidates') or []) if r.get('unit_id') == unit_id), None)
    score = row.get('bm25_score') if row else None
    gap = round(float(floor) - float(score), 6) if (floor is not None and score is not None) else None
    return {
        'unit_id': unit_id,
        'source_path': row.get('source_path') if row else None,
        'bm25_score': score,
        'min_score_floor': floor,
        'score_gap_to_floor': gap,
        'status': row.get('status') if row else 'not_in_candidates',
    }


@dataclass
class Mechanism:
    mechanism_id: str
    source_task_id: str
    repo: str
    category: str
    trigger_conditions: str
    anti_pattern: str
    invariant_behavior: str
    check: str
    applicability_boundary: str
    candidate_skill_bullet: str
    search_hints: list[str] = field(default_factory=list)
    excluded_files: list[str] = field(default_factory=list)
    excluded_symbols: list[str] = field(default_factory=list)
    facet: str = ''
    secondary_facet: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


def _diff_source_files(patch: str) -> list[str]:
    files = []
    for line in (patch or '').splitlines():
        if line.startswith('+++ b/'):
            p = line[6:].strip()
            if p and p != '/dev/null' and p not in files:
                files.append(p)
    return files


_TRAJECTORY_ERROR = re.compile(r'(?i)\b(?:error|exception|traceback|failed|assertionerror)\b')
_TRAJECTORY_COMMAND = re.compile(r'(?i)^(?:\$ |command:|bash\b|python\b|pytest\b|git\b|sed\b|cat\b)')
_PATH_TOKEN = re.compile(r'(?:[\w.@+-]+/)+[\w.@+-]+\.[\w.+-]+')
_PATH_SIGNAL = re.compile(
    r'overlaps_excluded|excluded file|excluded path|same file|path constraint|forbidden path',
    re.I,
)
_COVERAGE_SIGNAL = re.compile(
    r'missing_target_tests|collected 0|no tests ran|no native test|not covered|without native tests|'
    r'lack(?:s|ing)? native|no test coverage|no tests cover',
    re.I,
)
_RUNTIME_REASON = re.compile(r'^(?:[A-Za-z_]*(?:Error|Exception)|Traceback)\b')
_SEARCH_ACTIONS = {'read_source', 'search_code', 'apply_edit', 'list_files', 'run_pytest', 'find_files'}


def _remember_line(lines: list[str], text: str, *, errors_only: bool = False) -> None:
    for raw in str(text or '').splitlines():
        line = ' '.join(raw.strip().split())
        if not line:
            continue
        if errors_only and not _TRAJECTORY_ERROR.search(line):
            continue
        if not errors_only and not (_TRAJECTORY_ERROR.search(line) or _TRAJECTORY_COMMAND.search(line)):
            continue
        if len(line) > 300:
            line = line[:300]
        if line not in lines:
            lines.append(line)


def trajectory_excerpt(result: dict, folder: Path | None = None, *, limit: int = 1800) -> str:
    """Condensed commands and error lines from one failed rollout. No analysis report."""
    lines: list[str] = []
    for msg in result.get('messages') or []:
        content = msg.get('content') or msg.get('command') or '' if isinstance(msg, dict) else msg
        _remember_line(lines, str(content or ''))
    for cmd in result.get('commands') or []:
        if isinstance(cmd, dict):
            _remember_line(lines, str(cmd.get('command') or ''), errors_only=False)
            output = cmd.get('output')
            if isinstance(output, dict):
                output = output.get('text') or output.get('content') or ''
            _remember_line(lines, str(output or ''), errors_only=True)
        else:
            _remember_line(lines, str(cmd))
    if not lines and folder is not None and result.get('rollout') is not None:
        cmd_dir = Path(folder) / f"rollout-{result['rollout']}" / 'commands'
        if cmd_dir.is_dir():
            for path in sorted(cmd_dir.glob('*.json'))[:12]:
                try:
                    row = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                _remember_line(lines, str(row.get('command') or ''), errors_only=False)
                output = row.get('output')
                if isinstance(output, dict):
                    output = output.get('text') or output.get('content') or ''
                _remember_line(lines, str(output or ''), errors_only=True)
                if len(lines) >= 24:
                    break
    return '\n'.join(lines)[:limit]


def extract_failure_evidence(task: dict, results: list[dict], scores: dict[int, dict], folder: Path, *,
                             include_analysis_report: bool = True) -> dict | None:
    """Extract verified failure evidence strictly from the current task's already-graded rollouts."""
    failed_ids = [
        r for r, s in sorted(scores.items())
        if s.get('graded', True) is not False and s.get('success') is False
    ]
    if not failed_ids:
        return None
    by_rollout = {int(r['rollout']): r for r in results if 'rollout' in r}
    # Prefer a failed rollout with a non-empty submitted patch.
    chosen_fail = next(
        (rid for rid in failed_ids if (by_rollout.get(rid, {}).get('artifact') or '').strip()),
        failed_ids[0],
    )
    passed_ids = [
        r for r, s in sorted(scores.items())
        if s.get('graded', True) is not False and s.get('success') is True
    ]
    wrong_patch = (by_rollout.get(chosen_fail, {}).get('artifact') or '')
    passing_patch = (by_rollout.get(passed_ids[0], {}).get('artifact') or '') if passed_ids else ''

    # Legacy expansion may read the archived Trace2Skill report. Asymmetric runs do not.
    report_text = ''
    if include_analysis_report:
        report_path = Path(folder) / 'trace2skill' / f'rollout-{chosen_fail}' / 'analysis_report.md'
        if report_path.is_file():
            report_text = report_path.read_text(encoding='utf-8', errors='replace')[:8000]

    fail_output = ''
    score_report = scores[chosen_fail].get('report') or scores[chosen_fail].get('report_path')
    if score_report:
        t_out = Path(score_report).with_name('test_output.txt')
        if t_out.is_file():
            fail_output = t_out.read_text(encoding='utf-8', errors='replace')[-4000:]

    changed_files = sorted(set(_diff_source_files(wrong_patch) + _diff_source_files(passing_patch)))
    inst = task.get('instance') or {}
    evidence = {
        'task_id': task['id'],
        'repo': inst.get('repo') or task.get('repo') or '',
        'base_commit': inst.get('base_commit') or '',
        'image': inst.get('image') or '',
        'failed_rollout': chosen_fail,
        'passed_rollout': passed_ids[0] if passed_ids else None,
        'wrong_patch': wrong_patch[:12000],
        'passing_patch': passing_patch[:12000],
        'changed_files': changed_files,
        'failure_output': fail_output,
        'analysis_report': report_text,
        'task_prompt': (task.get('prompt') or '')[:3000],
    }
    if not wrong_patch.strip():
        evidence['trajectory_excerpt'] = trajectory_excerpt(by_rollout.get(chosen_fail, {}), folder)
    return evidence


def _report_failed_tests(score: dict) -> tuple[list[str], list[str]]:
    """Return (f2p_failures, p2p_failures) from a rollout's formal SWE-bench report.json if present."""
    report_path = score.get('report') or score.get('report_path')
    if not report_path:
        return [], []
    path = Path(report_path)
    if not path.is_file():
        return [], []
    try:
        data = json.loads(path.read_text(encoding='utf-8', errors='replace'))
    except (OSError, json.JSONDecodeError):
        return [], []
    if not isinstance(data, dict) or not data:
        return [], []
    inst = next(iter(data.values()))
    if not isinstance(inst, dict):
        return [], []
    ts = inst.get('tests_status') or {}
    f2p = [str(x) for x in ((ts.get('FAIL_TO_PASS') or {}).get('failure') or []) if x]
    p2p = [str(x) for x in ((ts.get('PASS_TO_PASS') or {}).get('failure') or []) if x]
    return f2p, p2p


def _rollout_failure_tail(score: dict, result: dict, folder: Path | None) -> str:
    report_path = score.get('report') or score.get('report_path')
    if report_path:
        t_out = Path(report_path).with_name('test_output.txt')
        if t_out.is_file():
            text = t_out.read_text(encoding='utf-8', errors='replace').strip()
            if text:
                return text[-350:]
    reason = str(score.get('reason') or score.get('error') or '').strip()
    if reason:
        return reason[:350]
    return trajectory_excerpt(result, folder, limit=350)


def summarize_cross_rollout_failures(
    failure_results: list[dict],
    failure_scores: dict[int, dict],
    folder: Path | None = None,
    *,
    pass_records: list[dict] | None = None,
    diagnostic_patches: dict[int, str] | None = None,
) -> dict:
    """Aggregate recurring/shared failure signals across all failed rollouts for M0 induction."""
    by_rollout = {int(r['rollout']): r for r in (failure_results or []) if 'rollout' in r}
    failed_ids = sorted(
        int(rid) for rid, score in (failure_scores or {}).items()
        if score.get('graded', True) is not False and score.get('success') is False
    )
    file_counts: dict[str, int] = {}
    f2p_counts: dict[str, int] = {}
    p2p_counts: dict[str, int] = {}
    attempts = []
    for rid in failed_ids:
        result = by_rollout.get(rid, {})
        score = failure_scores.get(rid, {})
        patch = str(result.get('artifact') or '')
        files = _diff_source_files(patch)
        for p in files:
            file_counts[p] = file_counts.get(p, 0) + 1
        f2p_fail, p2p_fail = _report_failed_tests(score)
        for name in f2p_fail:
            f2p_counts[name] = f2p_counts.get(name, 0) + 1
        for name in p2p_fail:
            p2p_counts[name] = p2p_counts.get(name, 0) + 1
        role = (result.get('progressive_tree') or {}).get('role')
        attempts.append({
            'rollout': rid,
            'role': role,
            'status': result.get('status'),
            'changed_files': files[:6],
            'f2p_failures': len(f2p_fail),
            'p2p_failures': len(p2p_fail),
            'patch_preview': patch[:450] if patch.strip() else '',
            'failure_tail': _rollout_failure_tail(score, result, folder),
        })

    shared_files = [
        {'path': p, 'rollout_count': cnt}
        for p, cnt in sorted(file_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    ]
    recurring_tests = []
    for bucket, counts in (('FAIL_TO_PASS', f2p_counts), ('PASS_TO_PASS', p2p_counts)):
        for name, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]:
            recurring_tests.append({'bucket': bucket, 'test': name, 'failed_in_rollouts': cnt})
    recurring_tests.sort(key=lambda item: (-item['failed_in_rollouts'], item['bucket'], item['test']))

    summary = {
        'failed_rollout_count': len(failed_ids),
        'nonempty_patch_count': sum(1 for item in attempts if item['patch_preview']),
        'shared_changed_files': shared_files,
        'recurring_failed_tests': recurring_tests[:12],
        'per_rollout_attempts': attempts,
    }
    if diagnostic_patches:
        diag_counts: dict[str, int] = {}
        for patch_text in diagnostic_patches.values():
            for p in _diff_source_files(patch_text):
                diag_counts[p] = diag_counts.get(p, 0) + 1
        summary['verified_fix_files'] = [
            {'path': p, 'pass_rollout_count': cnt}
            for p, cnt in sorted(diag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        ]
    if pass_records:
        lessons = []
        for rec in pass_records:
            inst = str(rec.get('instance_id') or '')
            src = str(rec.get('source_file') or '')
            m = re.search(r'rollout-(\d+)', src) or re.search(r'rollout-(\d+)', inst)
            rid = int(m.group(1)) if m else None
            for item in (rec.get('items') or []):
                if not isinstance(item, dict):
                    continue
                title = str(item.get('title') or '').strip()
                content = str(item.get('content') or '').strip()
                if title and content:
                    lessons.append({
                        'rollout': rid,
                        'type': str(item.get('type') or 'lesson'),
                        'title': title[:120],
                        'content': content[:360],
                    })
                    if len(lessons) >= 20:
                        break
            if len(lessons) >= 20:
                break
        if lessons:
            summary['verified_pass_lessons'] = lessons
    return summary


def induce_mechanism(
    evidence: dict,
    model_call: Callable[[str, str], str],
    *,
    max_retries: int = 2,
) -> Mechanism:
    """Invoke Optimizer LLM to abstract a validated M0 from current-task failure evidence."""
    user_msg = json.dumps(evidence, ensure_ascii=False, indent=2)
    last_error = ''
    for attempt in range(max_retries + 1):
        prompt = user_msg if attempt == 0 else (
            f'{user_msg}\n\nPrevious output failed validation: {last_error}\n'
            'Fix the error and return ONLY the valid JSON object.'
        )
        raw = model_call(INDUCE_SYSTEM_PROMPT, prompt)
        try:
            obj = parse_json_reply(raw)
            missing = [k for k in REQUIRED_MECH_FIELDS if not isinstance(obj.get(k), str) or not obj[k].strip()]
            if missing:
                raise ValueError(f'Missing or empty fields: {missing}')
            issues = validate_skill_bullet(obj['candidate_skill_bullet'])
            if issues:
                raise ValueError('; '.join(issues))
            bullet = obj['candidate_skill_bullet'].strip()
            mech_id = 'mech-' + sha256_text(f"{evidence['task_id']}:{bullet}")[:12]
            from rsi.skills.progressive_tree import normalize_facet
            facet = normalize_facet(obj.get('facet'))
            secondary_facet = normalize_facet(obj.get('secondary_facet'))
            if secondary_facet == facet:
                secondary_facet = ''
            return Mechanism(
                mechanism_id=mech_id,
                source_task_id=evidence['task_id'],
                repo=evidence['repo'],
                category=obj['category'].strip(),
                trigger_conditions=obj['trigger_conditions'].strip(),
                anti_pattern=obj['anti_pattern'].strip(),
                invariant_behavior=obj['invariant_behavior'].strip(),
                check=obj['check'].strip(),
                applicability_boundary=obj['applicability_boundary'].strip(),
                candidate_skill_bullet=bullet,
                search_hints=[str(x).strip() for x in (obj.get('search_hints') or []) if str(x).strip()],
                excluded_files=list(evidence.get('changed_files') or []),
                excluded_symbols=[str(x).strip() for x in (obj.get('excluded_symbols') or []) if str(x).strip()],
                facet=facet,
                secondary_facet=secondary_facet,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
    raise ValueError(f'Failed to induce valid mechanism after {max_retries + 1} attempts: {last_error}')


def revise_mechanism_rule(
    mechanism: Mechanism,
    mode: str,
    evidence: dict,
    model_call: Callable[[str, str], str],
    *,
    max_retries: int = 2,
) -> dict:
    """Revise M0 -> M1 in either 'trigger' or 'residual' mode with leakage checks."""
    sys_prompt = REVISE_TRIGGER_PROMPT if mode == 'trigger' else REVISE_RESIDUAL_PROMPT
    user_msg = json.dumps({'mechanism': mechanism.to_dict(), 'evidence': evidence}, ensure_ascii=False, indent=2)
    last_error = ''
    for attempt in range(max_retries + 1):
        prompt = user_msg if attempt == 0 else (
            f'{user_msg}\n\nPrevious revision failed validation: {last_error}\nReturn ONLY valid JSON.'
        )
        raw = model_call(sys_prompt, prompt)
        try:
            obj = parse_json_reply(raw)
            bullet = str(obj.get('candidate_skill_bullet') or '').strip()
            issues = validate_skill_bullet(bullet)
            if issues:
                raise ValueError('; '.join(issues))
            reason = str(obj.get('revision_reason') or '').strip()
            if not reason:
                raise ValueError('Missing revision_reason')
            return {
                'mode': mode,
                'candidate_skill_bullet': bullet,
                'trigger_conditions': str(obj.get('trigger_conditions') or mechanism.trigger_conditions).strip(),
                'applicability_boundary': str(
                    obj.get('applicability_boundary') or mechanism.applicability_boundary
                ).strip(),
                'revision_reason': reason,
            }
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
    raise ValueError(f'Revision ({mode}) failed after {max_retries + 1} attempts: {last_error}')


def unit_is_selected(receipt: dict | None, unit_id: str | None) -> bool:
    """True only when the route receipt actually selected this experience unit."""
    if not isinstance(receipt, dict) or not unit_id:
        return False
    for block in receipt.get('selected') or []:
        if unit_id in (block.get('source_unit_ids') or []):
            return True
    for row in receipt.get('candidates') or []:
        if row.get('unit_id') == unit_id and row.get('status') == 'selected':
            return True
    return False


def check_block_accepted(bullet: str, context_text: str, receipt: dict | None, unit_id: str | None) -> dict:
    """Acceptance requires the route to select `unit_id` and the solver context to contain the whole block.

    A bold-title hit is not acceptance.
    """
    inj = check_rule_injected(bullet, context_text)
    selected = unit_is_selected(receipt, unit_id)
    if inj.get('match') == 'exact' and selected:
        return {'injected': True, 'match': 'exact', 'unit_selected': True}
    if inj.get('match') == 'title':
        return {'injected': False, 'match': 'title_only', 'unit_selected': selected}
    if inj.get('match') == 'exact':
        return {'injected': False, 'match': 'not_selected', 'unit_selected': False}
    return {'injected': False, 'match': 'none', 'unit_selected': selected}


def _add_search_path(found: list[str], value) -> None:
    norm = str(value or '').strip().replace('\\', '/')
    if not norm or norm in {'.', './', '*'}:
        return
    if norm not in found:
        found.append(norm)


def _search_paths(history: list, gates: list[str], reason: str) -> list[str]:
    found: list[str] = []
    texts = [reason, *gates]
    for step in history:
        if not isinstance(step, dict):
            continue
        if str(step.get('action') or '') in _SEARCH_ACTIONS:
            for key in ('path', 'file', 'targets'):
                val = step.get(key)
                if isinstance(val, list):
                    for item in val:
                        _add_search_path(found, item)
                else:
                    _add_search_path(found, val)
        texts.append(str(step.get('reason') or ''))
    for text in texts:
        for match in _PATH_TOKEN.findall(text or ''):
            _add_search_path(found, match)
    return found


def classify_diverge(div_res: dict | None) -> dict:
    """Classify a cross-path search using its own record.

    `path_or_coverage` means concrete candidate paths were checked and rejected for a path
    constraint or missing native tests. Budget exhaustion and runtime errors are separate
    and are not eligible for the traditional-analysis fallback. This does not claim the
    repository has no other path.
    """
    div_res = div_res or {}
    history = div_res.get('history') if isinstance(div_res.get('history'), list) else []
    reason = str(div_res.get('reason') or '').strip()
    gates = [str(item) for item in (div_res.get('gates') or [])]
    variant = div_res.get('variant') if isinstance(div_res.get('variant'), dict) else {}
    if not gates:
        gates = [str(item) for item in (variant.get('gates') or [])]
    paths = _search_paths(history, gates, reason)
    if div_res.get('accepted') and variant:
        return {'class': 'variant_found', 'eligible': False, 'inspected_paths': paths}
    if reason in {'turn_budget_exhausted', 'budget_exhausted'}:
        return {'class': 'budget_exhausted', 'eligible': False, 'inspected_paths': paths}
    blob_parts = [reason, *gates]
    for step in history:
        if isinstance(step, dict):
            blob_parts.append(str(step.get('reason') or ''))
            blob_parts.append(str(step.get('output') or '')[:500])
    signal = bool(_PATH_SIGNAL.search('\n'.join(blob_parts)) or _COVERAGE_SIGNAL.search('\n'.join(blob_parts)))
    runtime = bool(div_res.get('error')) or reason == 'missing_image_or_base_commit' or bool(_RUNTIME_REASON.search(reason))
    if runtime:
        return {'class': 'runtime_error', 'eligible': False, 'inspected_paths': paths}
    if paths and signal:
        return {'class': 'path_or_coverage', 'eligible': True, 'inspected_paths': paths}
    return {'class': 'other', 'eligible': False, 'inspected_paths': paths}


def check_rule_injected(bullet: str, context_text: str) -> dict:
    """Verify whether `bullet` (or its bold title) entered the routed Solver skill-context."""
    norm_ctx = _norm(context_text)
    norm_bullet = _norm(bullet)
    if norm_bullet and norm_bullet in norm_ctx:
        return {'injected': True, 'match': 'exact'}
    title_match = re.match(r'-\s*\*\*([^*]+?)(?::)?\*\*', bullet.strip())
    if title_match:
        title = _norm(title_match.group(1))
        if len(title) >= 8 and title in norm_ctx:
            return {'injected': True, 'match': 'title'}
    return {'injected': False, 'match': 'none'}


def diagnose_non_injection(
    reference_path: str | None,
    receipt: dict | None,
    *,
    unit_id: str | None = None,
) -> dict:
    """Distinguish recall_miss vs curator_excluded vs budget_skipped at exact block (`unit_id`) level."""
    if not isinstance(receipt, dict):
        return {'reason': 'recall_miss', 'matched_units': [], 'detail': 'no_route_receipt'}
    rows = receipt.get('candidates') or []
    if unit_id:
        matched = [r for r in rows if r.get('unit_id') == unit_id]
    else:
        matched = [r for r in rows if reference_path and r.get('source_path') == reference_path]
    unit_ids = [r.get('unit_id') for r in matched if r.get('unit_id')]
    if unit_id and unit_id not in unit_ids:
        unit_ids = [unit_id]
    curator_excluded = set(receipt.get('curator_excluded_ids') or [])
    budget_skipped = set(receipt.get('budget_skipped_ids') or [])
    skipped_map: dict[str, str] = {}
    for item in receipt.get('skipped') or []:
        for uid in item.get('source_unit_ids') or []:
            skipped_map.setdefault(uid, str(item.get('reason') or ''))

    if any(uid in curator_excluded for uid in unit_ids):
        reason = 'curator_excluded'
    elif any(
        uid in budget_skipped
        or skipped_map.get(uid) in ('max_blocks', 'block_over_budget')
        or str(r.get('status') or '') in ('skipped:max_blocks', 'skipped:block_over_budget')
        for r, uid in zip(matched, unit_ids)
    ):
        reason = 'budget_skipped'
    elif any(
        skipped_map.get(uid) and skipped_map.get(uid) not in ('max_blocks', 'block_over_budget', 'duplicate_core')
        for uid in unit_ids
    ):
        reason = 'curator_excluded'
    else:
        reason = 'recall_miss'

    floor = (receipt.get('retrieval') or {}).get('min_score_floor')
    scores = [r.get('bm25_score') for r in matched]
    return {
        'reason': reason,
        'unit_id': unit_id,
        'matched_units': unit_ids,
        'statuses': [r.get('status') for r in matched],
        'bm25_scores': scores,
        'min_score_floor': floor,
    }


def harness_infra_reason(test_output: str) -> str:
    m = HARNESS_INFRA_RE.search(test_output or '')
    return m.group(0) if m else ''


def stage_temp_pool(
    source_pool_root: Path,
    repo: str,
    seed_files: dict[str, str],
    candidate_changes: dict[str, str],
    out_pool_dir: Path,
    *,
    maintenance: dict | None = None,
    training_run_id: str = 'expansion-candidate',
) -> tuple[RepositoryPool, Path]:
    """Clone `source_pool_root` into `out_pool_dir` and advance ONLY the temporary pool's repo pointer."""
    dst = Path(out_pool_dir).resolve()
    if dst.exists():
        shutil.rmtree(dst)
    if Path(source_pool_root).is_dir():
        shutil.copytree(Path(source_pool_root).resolve(), dst)
    else:
        dst.mkdir(parents=True, exist_ok=True)
    seed_copy = dict(seed_files)
    if INDEX_PATH not in seed_copy:
        seed_copy[INDEX_PATH] = build_index(seed_copy)
    temp_pool = RepositoryPool(dst, seed_copy, maintenance=maintenance)
    store = temp_pool.store(repo)
    before = store.current()
    candidate, _ = store.propose(candidate_changes, expected_base_version=before.name)
    if candidate.name != before.name:
        temp_pool.record(repo, store, candidate, True, training_run_id,
                         {'stage': 'expansion_candidate'})
    return temp_pool, candidate
