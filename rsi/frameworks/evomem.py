"""EvoArena EvoMem (SWE-Chain-Evo) online unsupervised patch-memory framework.

Aligned with "EvoArena: Tracking Memory Evolution for Robust LLM Agents in
Dynamic Environments" (arXiv:2606.13681v2, Appendix F.2 Algorithm 7 & G.2) and
the upstream PatchMemorySummarizer in Aiden0526/EvoArena:

- Non-invasive wrapper around the base solver: SKILL.md and solver tools are
  never mutated.
- Before task x_t: extract query q_t = Q(x_t) (file hints, path segments,
  symbols, natural-language terms), score committed prior patch records with
  s(q_t, rho_i) = alpha * s_text + beta * s_path + gamma * s_exact, render
  top-ranked records under char_budget (default 2200 chars), and prepend as
  contextual evidence while declaring the current task authoritative.
- After task x_t: strictly unsupervised (never reads hidden SWE-bench formal
  grades). Segments the produced git diff + solver trajectory into feature
  groups (episode-based with path fallback), summarizes each group via LLM
  (temperature=0.0) into a structured 7-tuple patch record rho =
  (f, s, b-, b+, c, r, Delta), and appends to an immutable versioned store
  committed atomically with checkpoint.json.
"""
from __future__ import annotations

import copy
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.core.common import digest, parse_object, read_json, write_json

MEMORY_BLOCK_OPEN = '<!-- BEGIN EVOMEM (injected by rsi.frameworks.evomem) -->'
MEMORY_BLOCK_CLOSE = '<!-- END EVOMEM -->'

EVOMEM_DEFAULTS: dict[str, Any] = {
    'char_budget': 2200,
    'timeout': 1800,
    'max_records': 5,
    'max_diff_excerpt_chars': 5000,
    'max_code_evidence_chars': 600,
    'alpha': 0.4,
    'beta': 0.3,
    'gamma': 0.3,
    'min_score': 0.05,
    'scope': 'chain',
    'fallback_on_invalid_json': True,
}

SUMMARY_SYSTEM_PROMPT = 'Return strict JSON only.'

_STOPWORDS = {
    'the', 'and', 'for', 'with', 'from', 'this', 'that', 'into', 'under', 'over',
    'have', 'has', 'had', 'are', 'was', 'were', 'been', 'will', 'would', 'should',
    'could', 'can', 'may', 'might', 'must', 'not', 'only', 'also', 'when', 'where',
    'what', 'which', 'while', 'then', 'than', 'they', 'them', 'their', 'there',
    'here', 'some', 'more', 'most', 'other', 'such', 'same', 'each', 'both',
    'after', 'before', 'about', 'above', 'below', 'between', 'through', 'during',
    'without', 'within', 'using', 'used', 'uses', 'make', 'made', 'does', 'did',
    'done', 'file', 'files', 'code', 'line', 'lines', 'test', 'tests',
    # EvoArena SWE-Chain-Evo milestone prompt boilerplate
    'implement', 'project', 'evolution', 'milestone', 'coherent', 'step',
    'preserve', 'existing', 'public', 'behavior', 'except', 'intentionally',
    'changes', 'keep', 'implementation', 'focused', 'add', 'regression',
    'coverage', 'changed', 'goal',
}

_GENERIC_PATH_SEGMENTS = {'src', 'lib', 'pkg', 'packages', 'test', 'tests', 'py', 'go', 'js', 'ts', 'md'}

_FILE_PATH_RE = re.compile(
    r'(?<![A-Za-z0-9_./-])'
    r'(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|pyi|go|js|ts|tsx|jsx|c|cc|cpp|h|hpp|rs|java|rb|sh|yaml|yml|toml|json|ini|cfg|sql|md|txt)'
    r'(?![A-Za-z0-9_./-])'
)
_BACKTICK_RE = re.compile(r'`([^`\n]{2,120})`')
_SYMBOL_RE = re.compile(
    r'\b(?:'
    r'[A-Z][a-zA-Z0-9]+(?:[A-Z][a-zA-Z0-9]*)+'  # CamelCase
    r'|[A-Z][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*'  # Qualified symbol e.g. Sentinel.UNSET
    r'|[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*'  # module.func e.g. shlex.split
    r'|[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+'  # snake_case
    r'|[a-zA-Z_][a-zA-Z0-9_]*\(\)'  # call()
    r')\b'
)
_WORD_RE = re.compile(r'[A-Za-z0-9_]{3,}')
_BASH_FENCE_RE = re.compile(r'```(?:bash|sh|shell)?\s*\n(.*?)```', re.DOTALL | re.IGNORECASE)
_TEST_CMD_RE = re.compile(r'\b(?:pytest|py\.test|unittest|tox|nox|go\s+test|cargo\s+test|npm\s+test)\b', re.IGNORECASE)
_EDIT_CMD_RE = re.compile(
    r'(?:>>?|<<|sed\s+-i|python3?\s+-c|cat\s+>|tee\b|patch\b|git\s+apply|mv\b|cp\b|rm\b|perl\s+-pi)',
    re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r'\b(add|fix|update|implement|change|modify|remove|replace|refactor|ensure|support|handle)\b',
    re.IGNORECASE,
)
_RETURNCODE_RE = re.compile(r'<returncode>\s*(-?\d+)\s*</returncode>', re.IGNORECASE)
_HEX16_RE = re.compile(r'^[0-9a-f]{16}$')


@dataclass
class TrajectoryEvent:
    kind: str = ''
    summary: str = ''
    files: list[str] = field(default_factory=list)
    reasoning: str = ''


@dataclass
class TrajectorySlice:
    events: list[TrajectoryEvent] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)


@dataclass
class TestRun:
    command: str
    status: str


@dataclass
class ValidationEpisode:
    files_changed: list[str] = field(default_factory=list)
    reasoning_excerpts: list[str] = field(default_factory=list)
    status: str = 'unknown'
    tests_before: list[TestRun] = field(default_factory=list)
    tests: list[TestRun] = field(default_factory=list)


def evomem_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and return normalized EvoMem settings."""
    raw = config.get('evomem')
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('evomem configuration must be a mapping')
    unknown = raw.keys() - EVOMEM_DEFAULTS.keys()
    if unknown:
        raise ValueError('Unknown evomem settings: ' + ', '.join(sorted(map(str, unknown))))
    merged = EVOMEM_DEFAULTS | raw
    for key in ('char_budget', 'timeout', 'max_records', 'max_diff_excerpt_chars', 'max_code_evidence_chars'):
        val = merged[key]
        if type(val) is not int or val <= 0:
            raise ValueError(f'evomem.{key} must be a positive integer')
    for key in ('alpha', 'beta', 'gamma', 'min_score'):
        val = merged[key]
        if type(val) not in (int, float) or val < 0 or not math.isfinite(val):
            raise ValueError(f'evomem.{key} must be a finite nonnegative number')
    if merged['alpha'] + merged['beta'] + merged['gamma'] <= 0:
        raise ValueError('evomem weights alpha + beta + gamma must be positive')
    if merged['scope'] not in ('chain', 'global'):
        raise ValueError("evomem.scope must be 'chain' or 'global'")
    if type(merged['fallback_on_invalid_json']) is not bool:
        raise ValueError('evomem.fallback_on_invalid_json must be a boolean')
    return merged


def initialize(config: dict[str, Any]) -> None:
    evomem_settings(config)


# ---------------------------------------------------------------------------
# Immutable versioned EvoMem store (crash-safe, atomic with checkpoint.json)
# ---------------------------------------------------------------------------

def _versions_dir(output: Path | str) -> Path:
    return Path(output) / 'evomem' / 'versions'


def _version_path(output: Path | str, version: str) -> Path:
    if not isinstance(version, str) or not _HEX16_RE.fullmatch(version):
        raise ValueError(f'Invalid EvoMem version identifier: {version!r}')
    return _versions_dir(output) / f'{version}.json'


def records_digest(records: list[dict[str, Any]]) -> str:
    return digest(records)


def materialize_evomem(output: Path | str, records: list[dict[str, Any]]) -> str:
    """Persist an immutable snapshot of patch records and return its 16-hex hash."""
    if not isinstance(records, list):
        raise ValueError('EvoMem records must be a list')
    version = records_digest(records)
    path = _version_path(output, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 1, 'version': version, 'count': len(records), 'records': records}
    if path.is_file():
        existing = read_json(path)
        if existing.get('records') != records or records_digest(existing.get('records', [])) != version:
            raise ValueError(f'EvoMem snapshot hash mismatch for {version}')
        return version
    write_json(path, payload)
    return version


def load_evomem_records(output: Path | str, version: str) -> list[dict[str, Any]]:
    """Read and verify an immutable EvoMem snapshot."""
    path = _version_path(output, version)
    if not path.is_file():
        raise ValueError(f'Missing EvoMem snapshot: {path}')
    payload = read_json(path)
    records = payload.get('records')
    if payload.get('schema') != 1 or not isinstance(records, list):
        raise ValueError(f'Invalid EvoMem snapshot format: {path}')
    if records_digest(records) != version or payload.get('version') != version:
        raise ValueError(f'EvoMem snapshot content hash mismatch: {path}')
    return records


def ensure_evomem_store(output: Path | str, state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Initialize empty EvoMem store on fresh run or verify committed version on resume."""
    current = state.get('current_evomem_version')
    if current is None:
        version = materialize_evomem(output, [])
        next_state = {**state, 'current_evomem_version': version}
        publish_evomem(output, next_state)
        return next_state, version
    load_evomem_records(output, current)
    return state, current


def publish_evomem(output: Path | str, state: dict[str, Any]) -> None:
    """Rebuild human-readable current.json and records.jsonl from committed checkpoint."""
    version = state.get('current_evomem_version')
    if version is None:
        return
    records = load_evomem_records(output, version)
    root = Path(output) / 'evomem'
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'current.json', {'schema': 1, 'version': version, 'count': len(records)})
    jsonl_path = root / 'records.jsonl'
    tmp = jsonl_path.with_suffix('.jsonl.tmp')
    tmp.write_text(
        ''.join(json.dumps(rec, ensure_ascii=False) + '\n' for rec in records),
        encoding='utf-8',
        newline='\n',
    )
    tmp.replace(jsonl_path)


def verify_evomem_chain(
    output: Path | str,
    tasks: list[dict[str, Any]],
    completed: list[dict[str, Any]],
    state: dict[str, Any],
) -> None:
    """Verify monotonic, hash-verified EvoMem state transitions across checkpoint entries."""
    empty_version = records_digest([])
    version = empty_version
    if not completed:
        current = state.get('current_evomem_version')
        if current is not None:
            if current != empty_version:
                raise ValueError('Empty EvoMem checkpoint must point to empty snapshot')
            load_evomem_records(output, current)
        return
    load_evomem_records(output, version)
    for task, entry in zip(tasks, completed):
        update = entry['update']
        before = update.get('before_evomem_version')
        after = update.get('after_evomem_version')
        if before != version:
            raise ValueError(f"EvoMem version chain broken before task {task['id']}")
        before_records = load_evomem_records(output, before)
        after_records = load_evomem_records(output, after)
        if len(after_records) < len(before_records) or after_records[:len(before_records)] != before_records:
            raise ValueError(f"EvoMem store must be append-only at task {task['id']}")
        if update.get('evomem_added') != len(after_records) - len(before_records):
            raise ValueError(f"EvoMem added count mismatch at task {task['id']}")
        version = after
    if state.get('current_evomem_version') != version:
        raise ValueError('Checkpoint EvoMem pointer mismatch')


# ---------------------------------------------------------------------------
# Scope, Query Construction, Semantic-Structural Scoring & Rendering (F.2)
# ---------------------------------------------------------------------------

def _task_scope_key(task: dict[str, Any]) -> str:
    chain = task.get('chain')
    if isinstance(chain, dict) and chain.get('id'):
        return str(chain['id'])
    instance = task.get('instance')
    if isinstance(instance, dict) and instance.get('repo'):
        return str(instance['repo'])
    return 'default'


def _task_repo(task: dict[str, Any]) -> str:
    instance = task.get('instance')
    if isinstance(instance, dict) and instance.get('repo'):
        return str(instance['repo'])
    return ''


def _task_milestone_index(task: dict[str, Any]) -> int:
    chain = task.get('chain')
    if isinstance(chain, dict) and isinstance(chain.get('index'), int):
        return chain['index']
    return -1


def _normalize_repo_path(path: str) -> str:
    clean = str(path or '').strip().strip("`'\"(),:;")
    for prefix in ('a/', 'b/', './', '/testbed/', '/app/'):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    return clean.strip('/')


def _path_segments(paths: list[str] | set[str]) -> set[str]:
    segments: set[str] = set()
    for raw in paths:
        norm = _normalize_repo_path(raw).lower()
        if not norm:
            continue
        for part in re.split(r'[/._-]+', norm):
            if len(part) >= 2 and part not in _GENERIC_PATH_SEGMENTS:
                segments.add(part)
    return segments


def _tokenize_text(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall((text or '').lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        if '_' in raw:
            for sub in raw.split('_'):
                if len(sub) >= 3 and sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


def extract_query(prompt: str) -> dict[str, Any]:
    """Build query q_t = Q(x_t) from visible file hints, symbols, and terms."""
    text = str(prompt or '')
    file_hints = sorted({_normalize_repo_path(m) for m in _FILE_PATH_RE.findall(text) if _normalize_repo_path(m)})

    symbols_set: set[str] = set()
    for span in _BACKTICK_RE.findall(text):
        cleaned = span.strip().rstrip('()')
        if not cleaned or ' ' in cleaned:
            # Extract identifiers inside multi-word backtick spans too
            for match in _SYMBOL_RE.findall(span):
                symbols_set.add(match.rstrip('()'))
            continue
        if '/' in cleaned and '.' in cleaned.rsplit('/', 1)[-1]:
            norm = _normalize_repo_path(cleaned)
            if norm and norm not in file_hints:
                file_hints.append(norm)
        else:
            symbols_set.add(cleaned)
    for match in _SYMBOL_RE.findall(text):
        symbols_set.add(match.rstrip('()'))

    file_hints = sorted(set(file_hints))
    symbols = sorted(s for s in symbols_set if len(s) >= 2)
    symbol_tokens: set[str] = set()
    for sym in symbols:
        lower = sym.lower()
        symbol_tokens.add(lower)
        for part in re.split(r'[._]+', lower):
            if len(part) >= 2 and part not in _STOPWORDS:
                symbol_tokens.add(part)

    path_segs = _path_segments(file_hints)
    for sym in symbols:
        if '.' in sym:
            for part in sym.lower().split('.'):
                if len(part) >= 2 and part not in _GENERIC_PATH_SEGMENTS and part not in _STOPWORDS:
                    path_segs.add(part)

    terms = sorted(set(_tokenize_text(text)) | symbol_tokens)
    return {
        'file_hints': file_hints,
        'path_segments': sorted(path_segs),
        'symbols': symbols,
        'symbol_tokens': sorted(symbol_tokens),
        'terms': terms,
    }


def _record_text_tokens(record: dict[str, Any]) -> tuple[list[str], set[str]]:
    fields = [
        str(record.get('feature_title') or ''),
        ' '.join(str(x) for x in (record.get('feature_tags') or [])),
        ' '.join(str(x) for x in (record.get('symbols_changed') or [])),
        str(record.get('what_changed') or ''),
        str(record.get('why_changed') or ''),
        str(record.get('before_behavior') or ''),
        str(record.get('after_behavior') or ''),
        ' '.join(str(x) for x in (record.get('constraints_to_preserve') or [])),
        ' '.join(str(x) for x in (record.get('known_risks') or [])),
        str(record.get('diff_excerpt') or '')[:1500],
    ]
    tokens = _tokenize_text('\n'.join(fields))
    sym_tags: set[str] = set()
    for item in [*(record.get('symbols_changed') or []), *(record.get('feature_tags') or [])]:
        low = str(item or '').strip().rstrip('()').lower()
        if not low:
            continue
        sym_tags.add(low)
        for part in re.split(r'[._/-]+', low):
            if len(part) >= 2 and part not in _STOPWORDS:
                sym_tags.add(part)
    return tokens, sym_tags


def _exact_file_overlap(query_files: list[str], record_files: list[str]) -> float:
    if not query_files or not record_files:
        return 0.0
    norm_rec = [_normalize_repo_path(f).lower() for f in record_files if _normalize_repo_path(f)]
    if not norm_rec:
        return 0.0
    hits = 0
    for qf in query_files:
        q = _normalize_repo_path(qf).lower()
        if not q:
            continue
        if any(rf == q or rf.endswith('/' + q) or q.endswith('/' + rf) for rf in norm_rec):
            hits += 1
    return hits / len(query_files)


def _path_segment_overlap(query: dict[str, Any], record_files: list[str]) -> float:
    rec_segs = _path_segments(record_files)
    if not rec_segs:
        return 0.0
    query_segs = set(query.get('path_segments') or []) | {
        t for t in (query.get('symbol_tokens') or []) if t not in _GENERIC_PATH_SEGMENTS
    }
    if not query_segs:
        return 0.0
    inter = query_segs & rec_segs
    if not inter:
        return 0.0
    # Blend query-side and record-side overlap (Dice/F1 on path segments)
    return (2.0 * len(inter)) / (len(query_segs) + len(rec_segs))


def retrieve_records(
    query: dict[str, Any],
    records: list[dict[str, Any]],
    settings: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank records via s(q_t, rho_i) = alpha*s_text + beta*s_path + gamma*s_exact."""
    if not records:
        return [], []
    doc_tokens_list: list[list[str]] = []
    doc_sym_list: list[set[str]] = []
    df: dict[str, int] = {}
    for rec in records:
        toks, syms = _record_text_tokens(rec)
        doc_tokens_list.append(toks)
        doc_sym_list.append(syms)
        for tok in set(toks):
            df[tok] = df.get(tok, 0) + 1

    n_docs = len(records)
    avgdl = sum(len(t) for t in doc_tokens_list) / max(1, n_docs)
    q_terms = list(query.get('terms') or [])
    q_sym_tokens = set(query.get('symbol_tokens') or [])
    q_files = list(query.get('file_hints') or [])

    alpha = float(settings['alpha'])
    beta = float(settings['beta'])
    gamma = float(settings['gamma'])
    weight_sum = alpha + beta + gamma
    min_score = float(settings['min_score'])
    max_records = int(settings['max_records'])

    # Precompute max theoretical BM25 weight per query term for clean [0, 1] scaling.
    k1, b = 1.2, 0.75
    scored: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        toks = doc_tokens_list[idx]
        syms = doc_sym_list[idx]
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        dl = len(toks)

        bm25_raw = 0.0
        max_bm25 = 0.0
        for term in q_terms:
            idf = math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            boost = 2.0 if term in q_sym_tokens else 1.0
            max_bm25 += boost * idf * (k1 + 1.0)
            freq = tf.get(term, 0)
            if freq > 0:
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                bm25_raw += boost * idf * (freq * (k1 + 1.0) / denom)
        s_bm25 = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0
        s_sym = (len(q_sym_tokens & syms) / len(q_sym_tokens)) if q_sym_tokens else 0.0
        s_text = min(1.0, 0.65 * s_bm25 + 0.35 * s_sym) if q_sym_tokens else min(1.0, s_bm25)

        rec_files = list(rec.get('files_changed') or [])
        s_path = _path_segment_overlap(query, rec_files)
        s_exact = _exact_file_overlap(q_files, rec_files)

        total = (alpha * s_text + beta * s_path + gamma * s_exact) / weight_sum
        scored.append({
            'record': rec,
            'record_id': rec.get('record_id'),
            'milestone_id': rec.get('milestone_id'),
            'feature_id': rec.get('feature_id'),
            'feature_title': rec.get('feature_title'),
            'score': round(total, 6),
            's_text': round(s_text, 6),
            's_path': round(s_path, 6),
            's_exact': round(s_exact, 6),
            'milestone_index': int(rec.get('milestone_index', -1)),
            'created_ts': float(rec.get('created_ts', 0.0)),
        })

    scored.sort(
        key=lambda item: (item['score'], item['milestone_index'], item['created_ts']),
        reverse=True,
    )
    selected = [item['record'] for item in scored if item['score'] >= min_score][:max_records]
    diagnostics = [
        {k: v for k, v in item.items() if k != 'record'}
        for item in scored
    ]
    return selected, diagnostics


def _trim_lines(text: str, limit: int) -> str:
    text = (text or '').strip()
    if limit <= 0 or not text:
        return ''
    if len(text) <= limit:
        return text
    if limit <= 20:
        return text[:limit].rstrip()
    clipped = text[: limit - 16].rsplit('\n', 1)[0].rstrip()
    if not clipped:
        clipped = text[: limit - 16].rstrip()
    return clipped + '\n... [truncated]'


def _render_single_record(
    rec: dict[str, Any],
    rank: int,
    remaining_budget: int,
    max_code_evidence_chars: int,
) -> str:
    title = str(rec.get('feature_title') or rec.get('feature_id') or 'feature').strip()
    milestone = str(rec.get('milestone_id') or 'prior').strip()
    files = ', '.join(str(f) for f in (rec.get('files_changed') or [])[:8]) or '(none)'
    why = ' '.join(str(rec.get('why_changed') or '').split()).strip()
    what = ' '.join(str(rec.get('what_changed') or '').split()).strip()
    before = ' '.join(str(rec.get('before_behavior') or '').split()).strip()
    after = ' '.join(str(rec.get('after_behavior') or '').split()).strip()
    constraints = [
        ' '.join(str(c).split()).strip()
        for c in (rec.get('constraints_to_preserve') or [])
        if str(c).strip()
    ][:4]
    risks = [
        ' '.join(str(r).split()).strip()
        for r in (rec.get('known_risks') or [])
        if str(r).strip()
    ][:2]

    lines = [f'### [{rank}] {title} (milestone: `{milestone}`)']
    lines.append(f'- Affected files: `{files}`')
    if what:
        lines.append(f'- What changed: {what[:260]}')
    if why:
        lines.append(f'- Revision intent: {why[:320]}')
    if before or after:
        lines.append(f'- Behavior transition: {before[:180]} -> {after[:180]}')
    if constraints:
        lines.append('- Constraints to preserve: ' + '; '.join(c[:180] for c in constraints))
    if risks:
        lines.append('- Known risks: ' + '; '.join(r[:160] for r in risks))

    base_block = '\n'.join(lines)
    if len(base_block) > remaining_budget:
        if rank == 1 and remaining_budget >= 120:
            return _trim_lines(base_block, remaining_budget)
        return ''

    diff_excerpt = str(rec.get('diff_excerpt') or '').strip()
    if diff_excerpt:
        overhead = len('\n- Code evidence:\n```diff\n\n```')
        avail = min(max_code_evidence_chars, remaining_budget - len(base_block) - overhead)
        if avail >= 80:
            snippet = _trim_lines(diff_excerpt, avail)
            if snippet:
                candidate = f'{base_block}\n- Code evidence:\n```diff\n{snippet}\n```'
                if len(candidate) <= remaining_budget:
                    return candidate
    return base_block


def render_memory_block(
    selected_records: list[dict[str, Any]],
    *,
    char_budget: int = 2200,
    max_code_evidence_chars: int = 600,
) -> tuple[str, list[str]]:
    """Render retrieved patch records strictly within char_budget (Appendix F.2/G.2)."""
    if not selected_records:
        return '', []
    header = (
        '## Prior Repository Patch Memory (EvoMem)\n'
        'The current task specification below remains authoritative. '
        'Use the prior feature patch records strictly as contextual evidence '
        'about earlier repository revisions and constraints to preserve.'
    )
    wrapper_overhead = len(MEMORY_BLOCK_OPEN) + len(MEMORY_BLOCK_CLOSE) + 2  # newlines
    inner_budget = max(0, char_budget - wrapper_overhead)
    if inner_budget <= len(header) + 40:
        return '', []

    parts = [header]
    used = len(header)
    included_ids: list[str] = []
    for idx, rec in enumerate(selected_records, start=1):
        sep = 2  # '\n\n'
        remaining = inner_budget - used - sep
        if remaining < 120:
            break
        block = _render_single_record(rec, idx, remaining, max_code_evidence_chars)
        if not block:
            break
        parts.append(block)
        used += sep + len(block)
        included_ids.append(str(rec.get('record_id') or ''))

    if not included_ids:
        return '', []
    inner = '\n\n'.join(parts)
    rendered = f'{MEMORY_BLOCK_OPEN}\n{inner}\n{MEMORY_BLOCK_CLOSE}'
    if len(rendered) > char_budget:
        inner = _trim_lines(inner, inner_budget)
        rendered = f'{MEMORY_BLOCK_OPEN}\n{inner}\n{MEMORY_BLOCK_CLOSE}'
    return rendered, included_ids


def prepare_task(task: dict[str, Any], skill: Path, config: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Before task x_t: retrieve prior EvoMem patches and prepend within char_budget."""
    _ = skill
    settings = evomem_settings(config)
    original_prompt = task['prompt']
    run_dir = config.get('_evomem_run_dir')
    version = config.get('_evomem_version')
    evomem_dir = Path(folder) / 'evomem'
    evomem_dir.mkdir(parents=True, exist_ok=True)

    prior_records: list[dict[str, Any]] = []
    if run_dir and version:
        all_records = load_evomem_records(run_dir, version)
        if settings['scope'] == 'chain':
            scope_key = _task_scope_key(task)
            prior_records = [rec for rec in all_records if rec.get('scope_key') == scope_key]
        else:
            prior_records = list(all_records)

    query = extract_query(original_prompt)
    selected, diagnostics = retrieve_records(query, prior_records, settings)
    rendered, included_ids = render_memory_block(
        selected,
        char_budget=settings['char_budget'],
        max_code_evidence_chars=settings['max_code_evidence_chars'],
    )

    injected = bool(rendered)
    write_json(evomem_dir / 'retrieval.json', {
        'task_id': task['id'],
        'scope': settings['scope'],
        'scope_key': _task_scope_key(task),
        'evomem_version': version,
        'candidate_count': len(prior_records),
        'query': query,
        'ranked_candidates': diagnostics[:20],
        'selected_record_ids': [str(r.get('record_id') or '') for r in selected],
        'rendered_record_ids': included_ids,
        'injected': injected,
        'rendered_chars': len(rendered),
        'char_budget': settings['char_budget'],
        'rendered_memory': rendered,
    })

    prepared = copy.copy(task)
    prepared['_evomem_original_prompt'] = original_prompt
    if injected:
        prepared['prompt'] = f'{rendered}\n\n{original_prompt}'
    return prepared


# ---------------------------------------------------------------------------
# Feature Segmentation & Unsupervised Summarization (Official PatchMemorySummarizer)
# ---------------------------------------------------------------------------

def parse_diff_files(diff_text: str) -> list[str]:
    """Extract ordered, deduplicated repository file paths from a unified git diff."""
    files: list[str] = []
    seen: set[str] = set()
    for line in (diff_text or '').splitlines():
        if not line.startswith('diff --git '):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        candidate = _normalize_repo_path(parts[3])
        if candidate == '/dev/null' or not candidate:
            candidate = _normalize_repo_path(parts[2])
        if candidate and candidate != '/dev/null' and candidate not in seen:
            seen.add(candidate)
            files.append(candidate)
    return files


_LIVE_BUDGET_RE = re.compile(r'\n\n\[Live budget\][^\n]*')


def _extract_command_and_reasoning(assistant_text: str) -> tuple[str, str]:
    from rsi.agent.action_protocol import (
        dsml_bash_action,
        strip_inner_trailing_xml,
        strip_leaked_tool_tail,
        xml_tool_bash_action,
    )

    text = str(assistant_text or '')
    match = _BASH_FENCE_RE.search(text)
    if match:
        command, _ = strip_inner_trailing_xml(match.group(1).strip())
        reasoning = text[: match.start()].strip()
        return command, reasoning
    tail_cmd = strip_leaked_tool_tail(text, [], [])
    if tail_cmd is not None:
        fence_start = re.search(r'```(?:bash|sh|shell)\r?\n', text)
        reasoning = text[: fence_start.start()].strip() if fence_start else ''
        return tail_cmd.strip(), reasoning
    xml_cmd = xml_tool_bash_action(text)
    if xml_cmd is not None:
        tag_start = re.search(r'<(?:tool_call|function|invoke|parameter)(?:[\s=>]|$)', text)
        reasoning = text[: tag_start.start()].strip() if tag_start else ''
        return xml_cmd.strip(), reasoning
    dsml = dsml_bash_action(text)
    if dsml and dsml[0] == 'command':
        tag_start = text.find('<\uff5cDSML\uff5c')
        reasoning = text[:tag_start].strip() if tag_start >= 0 else ''
        return dsml[1].strip(), reasoning
    return '', text.strip()


def _infer_test_status(output: str) -> str:
    text = _LIVE_BUDGET_RE.sub('', str(output or ''))
    rc_match = _RETURNCODE_RE.search(text)
    if rc_match:
        return 'passed' if int(rc_match.group(1)) == 0 else 'failed'
    low = text.lower()
    if any(marker in low for marker in ('failed', 'error', 'traceback', 'assertionerror')):
        return 'failed'
    if 'passed' in low or 'ok' in low:
        return 'passed'
    return 'unknown'


def _mentioned_changed_files(text: str, changed_files: list[str]) -> list[str]:
    if not text or not changed_files:
        return []
    hits: list[str] = []
    for path in changed_files:
        base = path.rsplit('/', 1)[-1]
        if path in text or (len(base) >= 4 and base in text):
            hits.append(path)
    return hits


def parse_trajectory_evidence(
    messages: list[dict[str, Any]],
    changed_files: list[str],
) -> tuple[TrajectorySlice, list[ValidationEpisode]]:
    """Build TrajectorySlice and self-observed ValidationEpisodes from solver messages."""
    events: list[TrajectoryEvent] = []
    commands: list[str] = []
    episodes: list[ValidationEpisode] = []

    pending_files: list[str] = []
    pending_reasoning: list[str] = []
    recent_tests: list[TestRun] = []

    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get('role') != 'assistant':
            i += 1
            continue
        command, reasoning = _extract_command_and_reasoning(msg.get('content', ''))
        observation = ''
        if i + 1 < len(messages) and messages[i + 1].get('role') == 'user':
            observation = str(messages[i + 1].get('content') or '')

        if not command:
            i += 1
            continue
        commands.append(command)
        touched = _mentioned_changed_files(command + '\n' + reasoning, changed_files)
        is_test = bool(_TEST_CMD_RE.search(command))
        is_edit = bool(touched and _EDIT_CMD_RE.search(command))

        if is_test:
            status = _infer_test_status(observation)
            run = TestRun(command=' '.join(command.split())[:220], status=status)
            events.append(TrajectoryEvent(
                kind='test',
                summary=f'{run.command} -> {status}',
                files=touched,
                reasoning=reasoning[:300],
            ))
            if pending_files:
                episodes.append(ValidationEpisode(
                    files_changed=sorted(set(pending_files)),
                    reasoning_excerpts=list(pending_reasoning),
                    status=status,
                    tests_before=list(recent_tests[-2:]),
                    tests=[run],
                ))
                pending_files = []
                pending_reasoning = []
            recent_tests.append(run)
        elif is_edit:
            events.append(TrajectoryEvent(
                kind='edit',
                summary=' '.join(command.split())[:220],
                files=touched,
                reasoning=reasoning[:300],
            ))
            pending_files.extend(touched)
            if reasoning:
                pending_reasoning.append(reasoning[:400])
        else:
            events.append(TrajectoryEvent(
                kind='inspect',
                summary=' '.join(command.split())[:220],
                files=touched,
                reasoning=reasoning[:300],
            ))
            if touched and reasoning:
                pending_reasoning.append(reasoning[:300])
        i += 1

    if pending_files:
        episodes.append(ValidationEpisode(
            files_changed=sorted(set(pending_files)),
            reasoning_excerpts=list(pending_reasoning),
            status='unknown',
            tests_before=list(recent_tests[-2:]),
            tests=[],
        ))

    return TrajectorySlice(events=events, commands=commands), episodes


def _distill_reasoning(excerpts: list[str], max_len: int = 300) -> str:
    if not excerpts:
        return ''
    candidates = [e.strip() for e in excerpts[:3] if e.strip()]
    if not candidates:
        return ''
    action_excerpts = [e for e in candidates if _ACTION_RE.search(e)]
    raw = action_excerpts[0] if action_excerpts else candidates[0]
    stripped = re.sub(
        r"^(I'?ll|I will|I need to|I should|I'?m going to|I?'m|I?)?\s*",
        '',
        raw,
        flags=re.IGNORECASE,
    )
    sentence = re.split(r'(?<=[.!?])\s+', stripped)[0]
    sentence = re.sub(r'\s+(and|then|so|to)\s*$', '', sentence, flags=re.IGNORECASE).strip()
    if len(sentence) > max_len:
        sentence = sentence[:max_len].rsplit(' ', 1)[0] + '...'
    return sentence


def _title_from_paths(paths: list[str]) -> str:
    if not paths:
        return 'unknown'
    parts = [p for p in paths[0].split('/') if p]
    if len(parts) >= 2:
        return parts[1].replace('_', '-')
    return parts[-1].replace('_', '-') if parts else 'unknown'


def _excerpt_diff(diff_text: str, files: list[str], max_chars: int = 5000) -> str:
    if not diff_text:
        return ''
    if not files:
        return diff_text[:max_chars]
    lines = diff_text.splitlines()
    collected: list[str] = []
    keep = False
    for line in lines:
        if line.startswith('diff --git '):
            keep = any(path in line for path in files)
        if keep:
            collected.append(line)
    return '\n'.join(collected)[:max_chars]


def _excerpt_trajectory(trajectory_slice: TrajectorySlice | None, files: list[str]) -> str:
    if not trajectory_slice:
        return ''
    rendered: list[str] = []
    file_set = set(files)
    for event in trajectory_slice.events:
        if file_set and not file_set.intersection(event.files):
            continue
        line = f'[{event.kind}] {event.summary}'
        if event.reasoning:
            line += f' | reasoning: {event.reasoning[:200]}'
        rendered.append(line)
    if not rendered:
        for event in trajectory_slice.events[-10:]:
            line = f'[{event.kind}] {event.summary}'
            if event.reasoning:
                line += f' | reasoning: {event.reasoning[:200]}'
            rendered.append(line)
    return '\n'.join(rendered)


def _segment_by_path(
    milestone_id: str,
    changed_files: list[str],
    diff_text: str,
    trajectory_slice: TrajectorySlice | None,
    max_diff_excerpt_chars: int = 5000,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[str]] = {}
    for path in changed_files:
        parts = [part for part in path.split('/') if part]
        group_key = '/'.join(parts[:2]) if len(parts) >= 2 else path
        grouped.setdefault(group_key, []).append(path)

    output: list[dict[str, Any]] = []
    for index, (group_key, files) in enumerate(sorted(grouped.items()), start=1):
        title = group_key.split('/')[-1].replace('_', '-')
        output.append({
            'feature_id': f'{milestone_id.lower()}-feature-{index:02d}',
            'feature_title': title,
            'files_changed': sorted(files),
            'diff_excerpt': _excerpt_diff(diff_text, files, max_chars=max_diff_excerpt_chars),
            'trajectory_excerpt': _excerpt_trajectory(trajectory_slice, files),
            'reasoning_excerpt': '',
            'episode_status': 'unknown',
            'tests_before': [],
            'tests_after': [],
        })
    return output


def segment_feature_groups(
    milestone_id: str,
    changed_files: list[str],
    diff_text: str,
    trajectory_slice: TrajectorySlice | None,
    episodes: list[ValidationEpisode] | None = None,
    *,
    max_diff_excerpt_chars: int = 5000,
) -> list[dict[str, Any]]:
    """Exact feature segmentation from upstream PatchMemorySummarizer."""
    if not changed_files:
        return []
    if not episodes:
        return _segment_by_path(
            milestone_id, changed_files, diff_text, trajectory_slice,
            max_diff_excerpt_chars=max_diff_excerpt_chars,
        )

    changed_set = set(changed_files)
    output: list[dict[str, Any]] = []
    covered: set[str] = set()

    seen_filesets: dict[frozenset[str], int] = {}
    for idx, ep in enumerate(episodes):
        seen_filesets[frozenset(ep.files_changed)] = idx
    deduped = [episodes[i] for i in sorted(set(seen_filesets.values()))]

    for idx, episode in enumerate(deduped, start=1):
        ep_files = [f for f in episode.files_changed if f in changed_set]
        if not ep_files:
            continue
        covered.update(ep_files)
        title = _title_from_paths(ep_files)
        reasoning = _distill_reasoning(episode.reasoning_excerpts) if episode.reasoning_excerpts else ''
        output.append({
            'feature_id': f'{milestone_id.lower()}-feature-{idx:02d}',
            'feature_title': title,
            'files_changed': sorted(ep_files),
            'diff_excerpt': _excerpt_diff(diff_text, ep_files, max_chars=max_diff_excerpt_chars),
            'trajectory_excerpt': _excerpt_trajectory(trajectory_slice, ep_files),
            'reasoning_excerpt': reasoning[:800],
            'episode_status': episode.status,
            'tests_before': [{'command': t.command, 'status': t.status} for t in episode.tests_before],
            'tests_after': [{'command': t.command, 'status': t.status} for t in episode.tests],
        })

    uncovered = [f for f in changed_files if f not in covered]
    if uncovered:
        idx = len(output) + 1
        output.append({
            'feature_id': f'{milestone_id.lower()}-feature-{idx:02d}',
            'feature_title': _title_from_paths(uncovered),
            'files_changed': sorted(uncovered),
            'diff_excerpt': _excerpt_diff(diff_text, uncovered, max_chars=max_diff_excerpt_chars),
            'trajectory_excerpt': _excerpt_trajectory(trajectory_slice, uncovered),
            'reasoning_excerpt': '',
            'episode_status': 'unknown',
            'tests_before': [],
            'tests_after': [],
        })

    if not output:
        return _segment_by_path(
            milestone_id, changed_files, diff_text, trajectory_slice,
            max_diff_excerpt_chars=max_diff_excerpt_chars,
        )
    return output


def find_related_prior_records(
    prior_records: list[dict[str, Any]],
    files_changed: list[str],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Find compact related prior records overlapping on changed files or path segments."""
    if not prior_records or not files_changed:
        return []
    target_files = {_normalize_repo_path(f).lower() for f in files_changed}
    target_segs = _path_segments(files_changed)
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for idx, rec in enumerate(prior_records):
        rec_files = {_normalize_repo_path(f).lower() for f in (rec.get('files_changed') or [])}
        exact = len(target_files & rec_files)
        seg = len(target_segs & _path_segments(list(rec_files)))
        score = exact * 5 + seg
        if score > 0:
            ranked.append((score, idx, rec))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    compact: list[dict[str, Any]] = []
    for _, _, rec in ranked[:limit]:
        compact.append({
            'milestone_id': rec.get('milestone_id'),
            'feature_title': rec.get('feature_title'),
            'files_changed': rec.get('files_changed', []),
            'what_changed': rec.get('what_changed', ''),
            'why_changed': rec.get('why_changed', ''),
            'constraints_to_preserve': rec.get('constraints_to_preserve', []),
        })
    return compact


def build_summary_prompt(
    milestone_id: str,
    srs_text: str | None,
    feature_group: dict[str, Any],
    trajectory_slice: TrajectorySlice | None,
    related_prior_records: list[dict[str, Any]],
) -> str:
    """Exact feature-patch summarization prompt from upstream PatchMemorySummarizer."""
    srs_excerpt = (srs_text or '')[:3000]
    trajectory_excerpt = feature_group.get('trajectory_excerpt') or _excerpt_trajectory(
        trajectory_slice, feature_group.get('files_changed', [])
    )
    reasoning_excerpt = feature_group.get('reasoning_excerpt', '')
    related_excerpt = json.dumps(related_prior_records[:3], indent=2, ensure_ascii=False)

    tests_before = feature_group.get('tests_before', [])
    tests_after = feature_group.get('tests_after', [])
    validation_block = ''
    if tests_before or tests_after:
        validation_block = f'\nTests before this change: {json.dumps(tests_before, ensure_ascii=False)}'
        validation_block += f'\nTests after this change: {json.dumps(tests_after, ensure_ascii=False)}'

    return f"""
You are summarizing one feature-level code change for an evolving software benchmark memory.
Use the agent reasoning and trajectory as the primary source of intent. Use the diff and SRS as supporting evidence.

The "why_changed" field must explain the specific technical reason for the change — what was broken/missing
and how the change addresses it. Do NOT say "to satisfy milestone requirements" — instead describe
the concrete behavior gap this change closes (e.g. "RFE lacked set_params_routing because
_parameter_constraints did not include the metadata routing mixin").

Return JSON only with keys:
feature_title, what_changed, why_changed, before_behavior, after_behavior,
constraints_to_preserve, known_risks, feature_tags, symbols_changed.

Milestone: {milestone_id}

SRS excerpt:
{srs_excerpt}

Files changed:
{json.dumps(feature_group.get('files_changed', []), indent=2, ensure_ascii=False)}

Diff excerpt:
{feature_group.get('diff_excerpt', '')[:5000]}

Agent reasoning (why the agent made this change):
{reasoning_excerpt[:3000]}

Trajectory excerpt:
{trajectory_excerpt[:3000]}
{validation_block}

Related prior records:
{related_excerpt[:2000]}
""".strip()


def _srs_summary(srs_text: str | None) -> str:
    if not srs_text:
        return ''
    for line in srs_text.splitlines():
        stripped = line.strip()
        if stripped.startswith('#'):
            return stripped.lstrip('# ').strip()
        if stripped.startswith('- '):
            return stripped[2:].strip()[:200]
    for line in srs_text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:200]
    return ''


def _feature_tags(feature_title: str, files_changed: list[str], srs_summary: str) -> list[str]:
    tags: list[str] = []
    for value in [feature_title, srs_summary, *files_changed]:
        normalized = value.replace('/', ' ').replace('_', ' ').replace('-', ' ')
        for token in normalized.split():
            token = token.lower().strip('`.,:;()')
            if len(token) >= 3 and token not in _STOPWORDS and token not in tags:
                tags.append(token)
    return tags[:12]


def fallback_summary(
    milestone_id: str,
    srs_text: str | None,
    feature_group: dict[str, Any],
    trajectory_slice: TrajectorySlice | None,
) -> dict[str, Any]:
    """Deterministic fallback summary matching upstream PatchMemorySummarizer."""
    files_changed = feature_group.get('files_changed', [])
    feature_title = (
        feature_group.get('feature_title') or feature_group.get('feature_id') or milestone_id
    )
    srs_summary = _srs_summary(srs_text)
    reasoning_excerpt = feature_group.get('reasoning_excerpt', '')
    tests_before = feature_group.get('tests_before', [])
    tests_after = feature_group.get('tests_after', [])

    why_parts: list[str] = []
    if reasoning_excerpt:
        distilled = _distill_reasoning([reasoning_excerpt])
        if distilled:
            why_parts.append(distilled)
    if tests_before and not reasoning_excerpt:
        failing_before = [t for t in tests_before if t.get('status') == 'failed']
        if failing_before:
            cmd = failing_before[0].get('command', '')
            why_parts.append(f'Fixing failing test: {cmd}')
    if not why_parts and srs_summary:
        why_parts.append(srs_summary)
    if not why_parts:
        why_parts.append(f'Code change to implement {feature_title} for {milestone_id}')

    if tests_before:
        before_status = tests_before[-1].get('status', 'unknown')
        before_behavior = f'Tests were {before_status} before this change.'
    else:
        before_behavior = f'Baseline state before implementing {feature_title}.'

    if tests_after:
        after_status = tests_after[-1].get('status', 'unknown')
        after_cmd = tests_after[-1].get('command', '')
        after_behavior = f'After change: {after_cmd} {after_status}.'
    else:
        after_behavior = f"After change: {feature_title} updated in {', '.join(files_changed[:3])}."

    known_risks: list[str] = []
    traj_commands = trajectory_slice.commands[-3:] if trajectory_slice else []
    if traj_commands:
        known_risks.append(f'Recent command: {traj_commands[-1][:160]}')

    symbols_changed = [path.split('/')[-1] for path in files_changed[:5]]
    return {
        'feature_title': feature_title,
        'what_changed': (
            f"Updated {', '.join(files_changed[:5])}"
            if files_changed
            else f'Updated code for {milestone_id}'
        ),
        'why_changed': ' '.join(why_parts),
        'before_behavior': before_behavior,
        'after_behavior': after_behavior,
        'constraints_to_preserve': [
            'Do not regress previously passing behavior in overlapping files.'
        ],
        'known_risks': known_risks,
        'feature_tags': _feature_tags(feature_title, files_changed, srs_summary),
        'symbols_changed': symbols_changed,
    }


def _coerce_str_list(value: Any, *, limit: int = 12) -> list[str]:
    if isinstance(value, str):
        items = [value] if value.strip() else []
    elif isinstance(value, list):
        items = [str(v).strip() for v in value if str(v).strip()]
    else:
        items = []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) >= limit:
            break
    return out


def _normalize_summary(raw: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError('Feature patch summary must be a JSON object')
    title = str(raw.get('feature_title') or '').strip() or fallback['feature_title']
    what = str(raw.get('what_changed') or '').strip() or fallback['what_changed']
    why = str(raw.get('why_changed') or '').strip() or fallback['why_changed']
    before = str(raw.get('before_behavior') or '').strip() or fallback['before_behavior']
    after = str(raw.get('after_behavior') or '').strip() or fallback['after_behavior']
    constraints = _coerce_str_list(raw.get('constraints_to_preserve'), limit=8) or fallback['constraints_to_preserve']
    risks = _coerce_str_list(raw.get('known_risks'), limit=6)
    tags = _coerce_str_list(raw.get('feature_tags'), limit=16) or fallback['feature_tags']
    symbols = _coerce_str_list(raw.get('symbols_changed'), limit=16) or fallback['symbols_changed']
    return {
        'feature_title': title,
        'what_changed': what,
        'why_changed': why,
        'before_behavior': before,
        'after_behavior': after,
        'constraints_to_preserve': constraints,
        'known_risks': risks,
        'feature_tags': tags,
        'symbols_changed': symbols,
    }


def _query_summary_json(client: Any, prompt: str, folder: Path, name: str) -> dict[str, Any]:
    """Send exact upstream system/user prompt messages and archive request/response/usage."""
    folder = Path(folder)
    messages = [
        {'role': 'system', 'content': SUMMARY_SYSTEM_PROMPT},
        {'role': 'user', 'content': prompt},
    ]
    write_json(folder / f'{name}.request.json', {'messages': messages})
    previous_log = getattr(client, 'stream_log', None)
    client.stream_log = folder / f'{name}.stream.jsonl'
    try:
        response = client.query(messages)
        write_json(folder / f'{name}.response.json', response)
        return parse_object(response['content'])
    except Exception as exc:
        write_json(folder / f'{name}.error.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        client.stream_log = previous_log
        write_json(folder / f'{name}-usage.json', client.stats())


def _summarize_group(
    client: Any,
    root: Path,
    name: str,
    prompt: str,
    fallback: dict[str, Any],
    *,
    fallback_on_invalid_json: bool,
) -> tuple[dict[str, Any], str]:
    try:
        answer = _query_summary_json(client, prompt, root, name)
        return _normalize_summary(answer, fallback), 'llm'
    except ValueError:
        response_path = root / f'{name}.response.json'
        if not response_path.exists():
            # Transport / API failure must propagate so the task stays uncommitted for resume.
            raise
        if not fallback_on_invalid_json:
            raise
        return fallback, 'fallback'


def evolve_skill(
    task: dict[str, Any],
    results: list[dict[str, Any]],
    skill: Path,
    config: dict[str, Any],
    model_factory: Any,
    *,
    folder: Path,
    supervision: Any = None,
    prepared_evidence: Any = None,
) -> dict[str, Any]:
    """After task x_t: unsupervised feature-patch extraction and append-only store update."""
    _ = (skill, prepared_evidence)
    if supervision is not None:
        raise ValueError('EvoMem online mode must not receive hidden formal supervision')
    if len(results) != 1:
        raise ValueError('EvoMem SWE-Chain-Evo requires exactly 1 rollout per milestone')

    settings = evomem_settings(config)
    run_dir = config.get('_evomem_run_dir')
    before_version = config.get('_evomem_version')
    if not run_dir or not before_version:
        raise ValueError('EvoMem requires initialized run store metadata')

    root = Path(folder) / 'evomem'
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    all_prior = load_evomem_records(run_dir, before_version)
    scope_key = _task_scope_key(task)
    scoped_prior = (
        [r for r in all_prior if r.get('scope_key') == scope_key]
        if settings['scope'] == 'chain'
        else list(all_prior)
    )

    rollout = results[0]
    diff_text = str(rollout.get('artifact') or '')
    changed_files = parse_diff_files(diff_text)
    original_prompt = str(task.get('_evomem_original_prompt') or task.get('prompt') or '')

    if not changed_files:
        usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0}
        write_json(root / 'usage.json', {'total': usage})
        write_json(root / 'summary.json', {
            'method': 'evomem',
            'status': 'no_changes',
            'reason': 'empty_diff',
            'supervision_used': False,
            'before_evomem_version': before_version,
            'after_evomem_version': before_version,
            'added_records': 0,
            'total_records': len(all_prior),
            'seconds': time.monotonic() - started,
            'usage': usage,
        })
        proposal = {
            'changes': {},
            'reason': 'No repository code changes produced; no EvoMem patch recorded.',
            'evidence_rollouts': [rollout['rollout']],
            'method': 'evomem',
            'evomem_before_version': before_version,
            'evomem_after_version': before_version,
            'evomem_added': 0,
            'evomem_total': len(all_prior),
            'evomem_supervision_used': False,
        }
        write_json(Path(folder) / 'proposal.json', proposal)
        return proposal

    trajectory_slice, episodes = parse_trajectory_evidence(
        rollout.get('messages') or [],
        changed_files,
    )
    groups = segment_feature_groups(
        milestone_id=task['id'],
        changed_files=changed_files,
        diff_text=diff_text,
        trajectory_slice=trajectory_slice,
        episodes=episodes,
        max_diff_excerpt_chars=settings['max_diff_excerpt_chars'],
    )
    write_json(root / 'segments.json', {
        'milestone_id': task['id'],
        'changed_files': changed_files,
        'episode_count': len(episodes),
        'group_count': len(groups),
        'groups': groups,
    })

    # Appendix G.2: patch summarization temperature = 0.0
    summarizer_config = {
        **config['skill_editor_model'],
        'temperature': 0.0,
        'response_format': {'type': 'json_object'},
    }
    client = model_factory(summarizer_config)
    client.deadline = started + settings['timeout']

    status = 'failed'
    new_records: list[dict[str, Any]] = []
    modes: list[str] = []
    try:
        for idx, group in enumerate(groups, start=1):
            related = find_related_prior_records(scoped_prior + new_records, group['files_changed'], limit=3)
            prompt = build_summary_prompt(
                milestone_id=task['id'],
                srs_text=original_prompt,
                feature_group=group,
                trajectory_slice=trajectory_slice,
                related_prior_records=related,
            )
            fb = fallback_summary(task['id'], original_prompt, group, trajectory_slice)
            summary, mode = _summarize_group(
                client,
                root,
                f'summarize-{idx:02d}',
                prompt,
                fb,
                fallback_on_invalid_json=settings['fallback_on_invalid_json'],
            )
            modes.append(mode)
            record = {
                'record_id': f"{task['id']}-{group['feature_id']}-{uuid.uuid4().hex[:8]}",
                'milestone_id': task['id'],
                'chain_id': (task.get('chain') or {}).get('id'),
                'milestone_index': _task_milestone_index(task),
                'repo': _task_repo(task),
                'scope_key': scope_key,
                'created_ts': time.time(),
                'feature_id': group['feature_id'],
                'feature_title': summary['feature_title'],
                'files_changed': list(group['files_changed']),
                'symbols_changed': summary['symbols_changed'],
                'feature_tags': summary['feature_tags'],
                'what_changed': summary['what_changed'],
                'why_changed': summary['why_changed'],
                'before_behavior': summary['before_behavior'],
                'after_behavior': summary['after_behavior'],
                'constraints_to_preserve': summary['constraints_to_preserve'],
                'known_risks': summary['known_risks'],
                'diff_excerpt': group['diff_excerpt'],
                'episode_status': group['episode_status'],
                'tests_before': group['tests_before'],
                'tests_after': group['tests_after'],
                'summarizer_mode': mode,
                'supervision_used': False,
            }
            new_records.append(record)

        after_records = [*all_prior, *new_records]
        after_version = materialize_evomem(run_dir, after_records)
        write_json(root / 'patches.json', {
            'before_evomem_version': before_version,
            'after_evomem_version': after_version,
            'records': new_records,
        })
        proposal = {
            'changes': {},
            'reason': f"Appended {len(new_records)} unsupervised EvoMem feature patch(es) for {task['id']}.",
            'evidence_rollouts': [rollout['rollout']],
            'method': 'evomem',
            'evomem_before_version': before_version,
            'evomem_after_version': after_version,
            'evomem_added': len(new_records),
            'evomem_total': len(after_records),
            'evomem_supervision_used': False,
        }
        write_json(Path(folder) / 'proposal.json', proposal)
        status = 'completed'
        return proposal
    finally:
        usage = client.stats()
        write_json(root / 'usage.json', {'total': usage})
        write_json(root / 'summary.json', {
            'method': 'evomem',
            'status': status,
            'supervision_used': False,
            'before_evomem_version': before_version,
            'after_evomem_version': after_version if status == 'completed' else before_version,
            'added_records': len(new_records) if status == 'completed' else 0,
            'total_records': len(all_prior) + (len(new_records) if status == 'completed' else 0),
            'summarizer_modes': modes,
            'seconds': time.monotonic() - started,
            'usage': usage,
        })
