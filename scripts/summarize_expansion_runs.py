"""Summarize and compare online Test-Then-Train runs (Orig-Only vs A/B/C) from all-route-scores.json."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _read_json(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    cfg = _read_json(run_dir / "config.json") or {}
    state = _read_json(run_dir / "repository-state.json") or {}
    completed = state.get("completed") or []

    mode = (cfg.get("expansion") or {}).get("mode", "off")
    per_task = []
    exp_decisions: Counter[str] = Counter()
    total_tokens = 0
    total_rollouts = 0
    total_passed_rollouts = 0
    pass_at_k_hits = 0
    rollout0_hits = 0

    for entry in completed:
        rep = entry.get("report") or {}
        tid = rep.get("task_id") or ""
        tdir = run_dir / tid
        ars = _read_json(tdir / "all-route-scores.json") or {}
        scores = ars.get("scores") or []
        passed = [bool(s.get("success")) for s in scores]
        n = len(passed)
        p_cnt = sum(passed)
        pass1 = (p_cnt / n) if n else None
        r0 = next((bool(s.get("success")) for s in scores if s.get("rollout") == 0), None)
        if n:
            total_rollouts += n
            total_passed_rollouts += p_cnt
            if p_cnt > 0:
                pass_at_k_hits += 1
        if r0 is True:
            rollout0_hits += 1

        tok = int(rep.get("tokens") or 0)
        total_tokens += tok

        upd = entry.get("update") or _read_json(tdir / "update.json") or {}
        exp = upd.get("expansion") or {}
        if exp.get("decision"):
            exp_decisions[str(exp["decision"])] += 1

        per_task.append({
            "task_id": tid,
            "repo": entry.get("repo"),
            "n_rollouts": n,
            "passed_rollouts": p_cnt,
            "pass_at_1": pass1,
            "pass_at_k": p_cnt > 0 if n else None,
            "rollout0": r0,
            "tokens": tok,
            "accepted": bool(upd.get("accepted")),
            "update_decision": upd.get("decision"),
            "expansion_decision": exp.get("decision"),
            "after_version": entry.get("after_version"),
        })

    # Count final SKILL.md bullet blocks across repositories in RepositoryPool
    final_blocks = {}
    pool_root = run_dir / "repository-skills"
    if pool_root.is_dir():
        for cur_file in sorted(pool_root.glob("*/store/current.json")):
            ver = (_read_json(cur_file) or {}).get("version")
            repo_meta = _read_json(cur_file.parent.parent / "repository.json") or {}
            repo_name = repo_meta.get("source_repo") or cur_file.parent.parent.name
            if ver:
                md_path = cur_file.parent / "versions" / ver / "SKILL.md"
                if md_path.is_file():
                    bullets = [ln for ln in md_path.read_text(encoding="utf-8").splitlines() if ln.lstrip().startswith("- ")]
                    final_blocks[repo_name] = {"version": ver, "bullet_blocks": len(bullets), "chars": md_path.stat().st_size}

    n_tasks = len(per_task)
    half = n_tasks // 2
    first_half = [t["pass_at_1"] for t in per_task[:half] if t["pass_at_1"] is not None]
    second_half = [t["pass_at_1"] for t in per_task[half:] if t["pass_at_1"] is not None]

    return {
        "run_dir": str(run_dir),
        "name": run_dir.name,
        "expansion_mode": mode,
        "completed_tasks": n_tasks,
        "online_pass_at_1": (total_passed_rollouts / total_rollouts) if total_rollouts else None,
        "online_pass_at_k": (pass_at_k_hits / n_tasks) if n_tasks else None,
        "rollout0_acc": (rollout0_hits / n_tasks) if n_tasks else None,
        "first_half_pass1": (sum(first_half) / len(first_half)) if first_half else None,
        "second_half_pass1": (sum(second_half) / len(second_half)) if second_half else None,
        "total_tokens": total_tokens,
        "expansion_decisions": dict(exp_decisions),
        "final_skills": final_blocks,
        "per_task": per_task,
    }


def _pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def format_markdown(summaries: list[dict]) -> str:
    lines = ["# Online Test-Then-Train Comparison Report", ""]
    lines.append("| Run | Mode | Tasks | Online Pass@1 (5-route avg) | Pass@5 | Rollout-0 | 1st Half → 2nd Half | Total Tokens | Final Skill Blocks |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---|")
    for s in summaries:
        blocks_str = ", ".join(f"{r}:{v['bullet_blocks']}" for r, v in s["final_skills"].items()) or "-"
        trend = f"{_pct(s['first_half_pass1'])} → {_pct(s['second_half_pass1'])}"
        lines.append(
            f"| `{s['name']}` | `{s['expansion_mode']}` | {s['completed_tasks']} | "
            f"**{_pct(s['online_pass_at_1'])}** | {_pct(s['online_pass_at_k'])} | {_pct(s['rollout0_acc'])} | "
            f"{trend} | {s['total_tokens']:,} | {blocks_str} |"
        )
    lines.append("")
    for s in summaries:
        if s["expansion_decisions"]:
            lines.append(f"- **`{s['name']}` expansion decisions**: `{json.dumps(s['expansion_decisions'], ensure_ascii=False)}`")
    lines.append("")

    # Per-task side-by-side table
    all_tids = []
    for s in summaries:
        for t in s["per_task"]:
            if t["task_id"] not in all_tids:
                all_tids.append(t["task_id"])
    if all_tids:
        lines.append("## Per-Task Online Pass@1 Breakdown")
        lines.append("")
        header = "| Task | " + " | ".join(f"{s['expansion_mode']} (`{s['name'][:28]}`)" for s in summaries) + " |"
        sep = "|---|" + "|".join("---" for _ in summaries) + "|"
        lines.extend([header, sep])
        by_run = [{t["task_id"]: t for t in s["per_task"]} for s in summaries]
        for tid in all_tids:
            cells = []
            for m in by_run:
                t = m.get(tid)
                if not t:
                    cells.append("-")
                else:
                    exp_tag = f" [{t['expansion_decision']}]" if t.get("expansion_decision") else ""
                    cells.append(f"{t['passed_rollouts']}/{t['n_rollouts']} ({_pct(t['pass_at_1'])}){exp_tag}")
            lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and compare online expansion runs.")
    parser.add_argument("run_dirs", nargs="+", help="One or more run output directories")
    parser.add_argument("--out", help="Optional path to write Markdown report")
    args = parser.parse_args()

    summaries = [summarize_run(Path(p)) for p in args.run_dirs]
    md = format_markdown(summaries)
    print(md)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
