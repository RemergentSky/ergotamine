"""Deterministic trajectory compression for verified coding-agent traces.

Prunes wasted malformed calls, redundant read-only calls, and dead-end reads while
preserving causal validity (never creating psychic edits or psychic parallel reads)
and exact toolUse/toolResult pairing.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

READ_ONLY_TOOLS = frozenset({"list_files", "read_file", "search_files", "search_code"})
MUTATING_TOOLS = frozenset({"edit_file", "write_file"})


@dataclass(frozen=True)
class CompressionStats:
    original_turns: int
    compressed_turns: int
    original_tool_calls: int
    compressed_tool_calls: int
    dropped_error_calls: int
    dropped_duplicate_calls: int
    dropped_dead_end_reads: int
    coalesced_turns: int


def _canonical_call(tool_use: dict[str, Any]) -> tuple[str, str]:
    name = tool_use.get("name", "")
    inp = tool_use.get("input", {})
    return (name, json.dumps(inp, sort_keys=True, ensure_ascii=False))


def _extract_path(tool_use: dict[str, Any]) -> str | None:
    inp = tool_use.get("input")
    if isinstance(inp, dict):
        path = inp.get("path")
        if isinstance(path, str) and path.strip():
            return path.strip().lstrip("./")
    return None


def _is_tool_result_msg(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "user" and any("toolResult" in b for b in msg.get("content", []))


def _result_map(user_msg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for block in user_msg.get("content", []):
        if "toolResult" in block:
            res = block["toolResult"]
            tid = res.get("toolUseId")
            if isinstance(tid, str):
                mapping[tid] = block
    return mapping


def _collect_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        for block in msg.get("content", []):
            if "text" in block and isinstance(block["text"], str):
                parts.append(block["text"])
            elif "toolResult" in block:
                for sub in block["toolResult"].get("content", []):
                    if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                        parts.append(sub["text"])
    return "\n".join(parts)


def _path_known_in(path: str | None, prior_text: str) -> bool:
    if not path or path == ".":
        return True
    if path in prior_text:
        return True
    name = Path(path).name
    return bool(name and name in prior_text)


def compress_trajectory(
    record: dict[str, Any],
    *,
    max_parallel: int = 4,
    prune_dead_end_reads: bool = True,
    coalesce_reads: bool = True,
) -> tuple[dict[str, Any], CompressionStats]:
    """Compress a TrajectoryRecord dict while preserving causal and tool-pairing invariants."""
    out = copy.deepcopy(record)
    messages = out.get("messages", [])
    if not messages:
        empty = CompressionStats(0, 0, 0, 0, 0, 0, 0, 0)
        return out, empty

    # Collect edited files and test/error paths so we never prune reads of relevant files.
    edited_files: set[str] = set()
    edited_dirs: set[str] = set()
    original_turns = 0
    original_tool_calls = 0
    for msg in messages:
        if msg.get("role") == "assistant":
            original_turns += 1
            for block in msg.get("content", []):
                if "toolUse" in block:
                    original_tool_calls += 1
                    tu = block["toolUse"]
                    if tu.get("name") in MUTATING_TOOLS:
                        p = _extract_path(tu)
                        if p:
                            edited_files.add(p)
                            parent = str(Path(p).parent)
                            if parent != ".":
                                edited_dirs.add(parent)

    dropped_error_calls = 0
    dropped_duplicate_calls = 0
    dropped_dead_end_reads = 0
    coalesced_turns = 0

    # Pass 1: Walk (assistant, optional toolResult user) pairs to drop error-only calls,
    # duplicate read-only calls, duplicate run_tests without edits, and dead-end read_file calls.
    cleaned: list[dict[str, Any]] = []
    seen_reads: set[tuple[str, str]] = set()
    edited_since_last_test = True
    has_edited_yet = False

    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") != "assistant":
            cleaned.append(msg)
            i += 1
            continue

        next_msg = messages[i + 1] if i + 1 < len(messages) else None
        has_results = next_msg is not None and _is_tool_result_msg(next_msg)
        rmap = _result_map(next_msg) if has_results else {}

        new_blocks: list[dict[str, Any]] = []
        kept_tool_ids: list[str] = []
        had_tool_uses = any("toolUse" in b for b in msg.get("content", []))

        for block in msg.get("content", []):
            if "toolUse" not in block:
                new_blocks.append(block)
                continue

            tu = block["toolUse"]
            name = tu.get("name", "")
            tid = tu.get("toolUseId", "")
            res_block = rmap.get(tid)
            res_status = (
                res_block["toolResult"].get("status") if res_block is not None else "success"
            )

            # 1) Drop failed read-only or malformed non-mutating/non-test calls.
            if res_status == "error" and name not in MUTATING_TOOLS and name != "run_tests":
                dropped_error_calls += 1
                continue

            # 2) Drop exact duplicate read-only calls (reset when file is edited).
            if name in READ_ONLY_TOOLS:
                key = _canonical_call(tu)
                if key in seen_reads:
                    dropped_duplicate_calls += 1
                    continue

                # 3) Optionally prune pure read_file calls on files never edited (only when we know edited_files).
                if prune_dead_end_reads and name == "read_file" and edited_files and not has_edited_yet:
                    path = _extract_path(tu)
                    if path and path not in edited_files:
                        stem = Path(path).stem.lower()
                        is_test_or_config = (
                            "test" in path.lower()
                            or path.endswith(("Cargo.toml", "pyproject.toml", "Package.swift"))
                            or any(Path(ef).stem.lower() in stem for ef in edited_files)
                        )
                        if not is_test_or_config:
                            dropped_dead_end_reads += 1
                            continue
                seen_reads.add(key)

            # 4) Drop duplicate consecutive run_tests with no intervening edit.
            if name == "run_tests":
                if not edited_since_last_test:
                    dropped_duplicate_calls += 1
                    continue
                edited_since_last_test = False

            if name in MUTATING_TOOLS:
                has_edited_yet = True
                edited_since_last_test = True
                p = _extract_path(tu)
                if p:
                    # Invalidate cached reads of the edited file so later re-reads are preserved.
                    seen_reads = {k for k in seen_reads if p not in k[1]}

            new_blocks.append(block)
            kept_tool_ids.append(tid)

        # If every tool call in a tool-calling assistant turn was dropped, drop the empty turn pair.
        if had_tool_uses and not kept_tool_ids:
            i += 2 if has_results else 1
            continue

        new_assistant = {**msg, "content": new_blocks}
        if "tool_calls" in new_assistant:
            kept_set = set(kept_tool_ids)
            new_assistant["tool_calls"] = [
                tc for tc in new_assistant["tool_calls"] if tc.get("toolUseId") in kept_set
            ]
        cleaned.append(new_assistant)

        if has_results:
            kept_results = [rmap[tid] for tid in kept_tool_ids if tid in rmap]
            if kept_results:
                cleaned.append({"role": "user", "content": kept_results})
            i += 2
        else:
            i += 1

    # Pass 2: Causally safe coalescing of adjacent pure read-only turns into parallel batches.
    final_msgs: list[dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        msg = cleaned[idx]
        if (
            coalesce_reads
            and msg.get("role") == "assistant"
            and idx + 1 < len(cleaned)
            and _is_tool_result_msg(cleaned[idx + 1])
            and final_msgs
            and len(final_msgs) >= 2
            and final_msgs[-1].get("role") == "user"
            and _is_tool_result_msg(final_msgs[-1])
            and final_msgs[-2].get("role") == "assistant"
        ):
            prev_asst = final_msgs[-2]
            prev_blocks = prev_asst.get("content", [])
            cur_blocks = msg.get("content", [])
            prev_tools = [b["toolUse"] for b in prev_blocks if "toolUse" in b]
            cur_tools = [b["toolUse"] for b in cur_blocks if "toolUse" in b]
            prev_pure_read = bool(prev_tools) and all(
                "toolUse" in b and b["toolUse"].get("name") in READ_ONLY_TOOLS for b in prev_blocks
            )
            cur_pure_read = bool(cur_tools) and all(
                "toolUse" in b and b["toolUse"].get("name") in READ_ONLY_TOOLS for b in cur_blocks
            )
            if (
                prev_pure_read
                and cur_pure_read
                and len(prev_tools) + len(cur_tools) <= max_parallel
            ):
                prior_text = _collect_text(final_msgs[:-2])
                if all(_path_known_in(_extract_path(tu), prior_text) for tu in cur_tools):
                    merged_blocks = list(prev_blocks) + list(cur_blocks)
                    final_msgs[-2] = {**prev_asst, "content": merged_blocks}
                    if "tool_calls" in prev_asst or "tool_calls" in msg:
                        final_msgs[-2]["tool_calls"] = list(prev_asst.get("tool_calls", [])) + list(
                            msg.get("tool_calls", [])
                        )
                    final_msgs[-1] = {
                        "role": "user",
                        "content": list(final_msgs[-1]["content"]) + list(cleaned[idx + 1]["content"]),
                    }
                    coalesced_turns += 1
                    idx += 2
                    continue

        final_msgs.append(msg)
        idx += 1

    compressed_turns = sum(1 for m in final_msgs if m.get("role") == "assistant")
    compressed_tool_calls = sum(
        1
        for m in final_msgs
        if m.get("role") == "assistant"
        for b in m.get("content", [])
        if "toolUse" in b
    )

    out["messages"] = final_msgs
    out["turns"] = compressed_turns
    out["tool_errors"] = max(0, int(out.get("tool_errors", 0)) - dropped_error_calls)

    stats = CompressionStats(
        original_turns=original_turns,
        compressed_turns=compressed_turns,
        original_tool_calls=original_tool_calls,
        compressed_tool_calls=compressed_tool_calls,
        dropped_error_calls=dropped_error_calls,
        dropped_duplicate_calls=dropped_duplicate_calls,
        dropped_dead_end_reads=dropped_dead_end_reads,
        coalesced_turns=coalesced_turns,
    )
    return out, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--keep-dead-end-reads", action="store_true")
    parser.add_argument("--no-coalesce", action="store_true")
    args = parser.parse_args(argv)

    totals = {
        "records": 0,
        "original_turns": 0,
        "compressed_turns": 0,
        "original_tool_calls": 0,
        "compressed_tool_calls": 0,
        "dropped_error_calls": 0,
        "dropped_duplicate_calls": 0,
        "dropped_dead_end_reads": 0,
        "coalesced_turns": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for path in args.input:
            with path.open(encoding="utf-8") as inp:
                for line in inp:
                    rec = json.loads(line)
                    comp, st = compress_trajectory(
                        rec,
                        max_parallel=args.max_parallel,
                        prune_dead_end_reads=not args.keep_dead_end_reads,
                        coalesce_reads=not args.no_coalesce,
                    )
                    totals["records"] += 1
                    totals["original_turns"] += st.original_turns
                    totals["compressed_turns"] += st.compressed_turns
                    totals["original_tool_calls"] += st.original_tool_calls
                    totals["compressed_tool_calls"] += st.compressed_tool_calls
                    totals["dropped_error_calls"] += st.dropped_error_calls
                    totals["dropped_duplicate_calls"] += st.dropped_duplicate_calls
                    totals["dropped_dead_end_reads"] += st.dropped_dead_end_reads
                    totals["coalesced_turns"] += st.coalesced_turns
                    stream.write(json.dumps(comp, ensure_ascii=False) + "\n")
    print(json.dumps(totals, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
