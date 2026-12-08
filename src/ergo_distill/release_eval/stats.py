"""Pure-stdlib statistics, trajectory funnel analytics, and stratified sampler for release evals."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


def mcnemar_exact_p(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value using binomial tail via math.comb."""
    if gained < 0 or lost < 0:
        raise ValueError("Discordant counts must be non-negative")
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def bootstrap_delta_ci(
    base_passes: list[int],
    cand_passes: list[int],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Paired bootstrap confidence interval on (cand_rate - base_rate) in percentage points."""
    if len(base_passes) != len(cand_passes) or not base_passes:
        raise ValueError("Expected equal non-empty pass vectors")
    n = len(base_passes)
    diffs = [c - b for b, c in zip(base_passes, cand_passes, strict=True)]
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(100.0 * total / n)
    samples.sort()
    lo_idx = max(0, math.floor((alpha / 2.0) * len(samples)))
    hi_idx = min(len(samples) - 1, math.ceil((1.0 - alpha / 2.0) * len(samples)) - 1)
    return (round(samples[lo_idx], 2), round(samples[hi_idx], 2))


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _load_jsonl_by_task(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = str(row.get("task_id") or "")
            if tid:
                rows[tid] = row
    return rows


def _repo_label(task_id: str, manifest_map: dict[str, str] | None = None) -> str:
    if manifest_map and task_id in manifest_map:
        return manifest_map[task_id]
    return task_id.split("--", 1)[0][:12]


def load_manifest_repo_map(manifest_path: Path | None) -> dict[str, str]:
    if manifest_path is None or not manifest_path.exists():
        return {}
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    mapping: dict[str, str] = {}
    for entry in data.get("entries") or ():
        tid = str(entry.get("task_id") or "")
        ws = str((entry.get("task") or {}).get("workspace") or "")
        if tid:
            # Prefer a readable repo hint if present in prompt or workspace path.
            parts = [p for p in Path(ws).parts if p not in ("/", "workspace", "public-with-tests", "tasks")]
            label = tid.split("--", 1)[0][:10]
            if len(parts) >= 2:
                label = f"{parts[-2]}/{tid.split('--', 1)[0][:8]}"
            mapping[tid] = label
    return mapping


def summarize_eval_run(
    run_dir: Path,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Extract full pass@1, breakdown, and agent execution funnel metrics from an eval directory."""
    outcomes = _load_jsonl_by_task(run_dir / "outcomes.jsonl")
    trajs = _load_jsonl_by_task(run_dir / "trajectories.jsonl")
    if not outcomes:
        raise FileNotFoundError(f"No outcomes found in {run_dir / 'outcomes.jsonl'}")

    repo_map = load_manifest_repo_map(manifest_path)
    task_ids = sorted(outcomes)
    n = len(task_ids)

    passed_ids: list[str] = []
    patched_count = 0
    patched_passed = 0
    stops: Counter[str] = Counter()
    total_turns = 0
    total_errors = 0
    durations: list[float] = []
    decode_rates: list[float] = []
    think_per_turn: list[float] = []
    zero_think_turns = 0
    assistant_turns = 0

    by_lang: dict[str, list[bool]] = defaultdict(list)
    by_diff: dict[str, list[bool]] = defaultdict(list)
    by_repo: dict[str, list[bool]] = defaultdict(list)

    for tid in task_ids:
        out = outcomes[tid]
        tr = trajs.get(tid, {})
        ok = bool((out.get("verification") or {}).get("passed"))
        if ok:
            passed_ids.append(tid)
        by_lang[str(out.get("language") or "unknown")].append(ok)
        by_diff[str(out.get("difficulty") or "unknown")].append(ok)
        by_repo[_repo_label(tid, repo_map)].append(ok)

        has_patch = bool((tr.get("final_patch") or "").strip())
        if has_patch:
            patched_count += 1
            if ok:
                patched_passed += 1

        if tr:
            stops[str(tr.get("stop_reason") or "unknown")] += 1
            total_turns += int(tr.get("turns") or 0)
            total_errors += int(tr.get("tool_errors") or 0)
            for msg in tr.get("messages") or ():
                if msg.get("role") == "assistant":
                    assistant_turns += 1
                    rc_len = 0
                    for blk in msg.get("content") or ():
                        if isinstance(blk, dict) and "reasoningContent" in blk:
                            rc_len += len(blk["reasoningContent"].get("reasoningText", {}).get("text", ""))
                    think_per_turn.append(float(rc_len))
                    if rc_len == 0:
                        zero_think_turns += 1

        if out.get("duration_seconds") is not None:
            durations.append(float(out["duration_seconds"]))
        if out.get("decode_tok_s") is not None and float(out["decode_tok_s"]) > 0:
            decode_rates.append(float(out["decode_tok_s"]))

    durations.sort()
    think_per_turn.sort()

    def _bucket_stats(groups: dict[str, list[bool]]) -> dict[str, dict[str, Any]]:
        res = {}
        for k in sorted(groups):
            vals = groups[k]
            p = sum(vals)
            res[k] = {"passed": p, "total": len(vals), "pct": round(100.0 * p / max(1, len(vals)), 1)}
        return res

    return {
        "run_dir": str(run_dir),
        "total_tasks": n,
        "passed": len(passed_ids),
        "pass_pct": round(100.0 * len(passed_ids) / max(1, n), 1),
        "passed_ids": passed_ids,
        "by_language": _bucket_stats(by_lang),
        "by_difficulty": _bucket_stats(by_diff),
        "by_repo": _bucket_stats(by_repo),
        "funnel": {
            "patched": patched_count,
            "patch_attempt_pct": round(100.0 * patched_count / max(1, n), 1),
            "pass_when_patched_pct": round(100.0 * patched_passed / max(1, patched_count), 1)
            if patched_count
            else 0.0,
            "stop_reasons": dict(stops),
            "clean_finish_pct": round(100.0 * stops.get("finish", 0) / max(1, n), 1),
            "tool_errors": total_errors,
            "tool_errors_per_turn": round(total_errors / max(1, total_turns), 4),
            "mean_turns": round(total_turns / max(1, n), 2),
        },
        "latency_seconds": {
            "median": round(_quantile(durations, 0.5), 2),
            "p90": round(_quantile(durations, 0.9), 2),
            "mean": round(sum(durations) / max(1, len(durations)), 2),
        },
        "decode_tok_s": round(sum(decode_rates) / max(1, len(decode_rates)), 2) if decode_rates else 0.0,
        "thinking_chars_per_turn": {
            "p25": round(_quantile(think_per_turn, 0.25), 1),
            "p50": round(_quantile(think_per_turn, 0.5), 1),
            "p90": round(_quantile(think_per_turn, 0.9), 1),
            "max": round(think_per_turn[-1], 1) if think_per_turn else 0.0,
            "zero_think_pct": round(100.0 * zero_think_turns / max(1, assistant_turns), 1),
        },
    }


def compare_runs(
    base_dir: Path,
    cand_dir: Path,
    *,
    manifest_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired statistical A/B comparison between two eval run directories."""
    base_out = _load_jsonl_by_task(base_dir / "outcomes.jsonl")
    cand_out = _load_jsonl_by_task(cand_dir / "outcomes.jsonl")
    shared = sorted(set(base_out) & set(cand_out))
    if not shared:
        raise ValueError(f"No shared task_ids between {base_dir} and {cand_dir}")

    base_vec = [int(bool((base_out[t].get("verification") or {}).get("passed"))) for t in shared]
    cand_vec = [int(bool((cand_out[t].get("verification") or {}).get("passed"))) for t in shared]

    gained = [t for t, b, c in zip(shared, base_vec, cand_vec, strict=True) if b == 0 and c == 1]
    lost = [t for t, b, c in zip(shared, base_vec, cand_vec, strict=True) if b == 1 and c == 0]
    both = [t for t, b, c in zip(shared, base_vec, cand_vec, strict=True) if b == 1 and c == 1]

    base_pct = 100.0 * sum(base_vec) / len(shared)
    cand_pct = 100.0 * sum(cand_vec) / len(shared)
    ci_lo, ci_hi = bootstrap_delta_ci(base_vec, cand_vec, seed=seed)

    return {
        "shared_tasks": len(shared),
        "base_passed": sum(base_vec),
        "base_pct": round(base_pct, 1),
        "cand_passed": sum(cand_vec),
        "cand_pct": round(cand_pct, 1),
        "delta_pp": round(cand_pct - base_pct, 1),
        "relative_lift_pct": round(100.0 * (cand_pct - base_pct) / base_pct, 1) if base_pct > 0 else None,
        "gained_count": len(gained),
        "lost_count": len(lost),
        "both_passed_count": len(both),
        "mcnemar_p": round(mcnemar_exact_p(len(gained), len(lost)), 6),
        "bootstrap_ci95_pp": [ci_lo, ci_hi],
        "gained_ids": gained,
        "lost_ids": lost,
        "base_summary": summarize_eval_run(base_dir, manifest_path=manifest_path),
        "cand_summary": summarize_eval_run(cand_dir, manifest_path=manifest_path),
    }


def build_stratified_manifest(
    full_manifest_path: Path,
    baseline_dir: Path,
    output_path: Path,
    *,
    per_language: dict[str, int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically build a stratified 30-task ablation manifest (12 Py / 10 Rs / 8 Sw)."""
    targets = per_language or {"python": 12, "rust": 10, "swift": 8}
    data = yaml.safe_load(full_manifest_path.read_text(encoding="utf-8"))
    entries = list(data.get("entries") or ())
    base_out = _load_jsonl_by_task(baseline_dir / "outcomes.jsonl")

    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_lang[str(e["task"]["language"])].append(e)

    selected: list[dict[str, Any]] = []
    for lang, quota in targets.items():
        pool = list(by_lang.get(lang, ()))
        # Split into baseline passes (canary) and baseline failures (paralysis targets), stratified by difficulty.
        passes = [e for e in pool if bool((base_out.get(e["task_id"], {}).get("verification") or {}).get("passed"))]
        fails = [e for e in pool if e not in passes]
        rng.shuffle(passes)
        rng.shuffle(fails)
        # Keep up to ~1/3 baseline passes as regression canaries, remainder from failures across Easy/Med/Hard.
        n_pass = min(len(passes), max(1, quota // 4)) if passes else 0
        chosen = passes[:n_pass]
        rem = quota - len(chosen)
        # Interleave difficulties among fails for balanced Easy/Medium/Hard representation.
        diff_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in fails:
            diff_buckets[str(e.get("difficulty") or "medium")].append(e)
        order = ["easy", "medium", "hard"]
        while len(chosen) < quota and any(diff_buckets.values()):
            for d in order:
                if len(chosen) >= quota:
                    break
                if diff_buckets[d]:
                    chosen.append(diff_buckets[d].pop(0))
            if not any(diff_buckets[d] for d in order):
                for d, bucket in list(diff_buckets.items()):
                    if bucket and len(chosen) < quota:
                        chosen.append(bucket.pop(0))
        _ = rem
        selected.extend(chosen)

    out_doc = {"name": "held_out_stratified_30", "entries": selected}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(out_doc, sort_keys=False), encoding="utf-8")
    return {
        "output": str(output_path),
        "total": len(selected),
        "by_language": dict(Counter(e["task"]["language"] for e in selected)),
        "by_difficulty": dict(Counter(e.get("difficulty", "unknown") for e in selected)),
    }
