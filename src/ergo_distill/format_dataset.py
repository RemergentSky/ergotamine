"""Build sanitized SFT splits and conversational DPO pairs from trajectory JSONL."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .agent_loop import agent_tool_specs
from .compress_trajectory import compress_trajectory
from .local_client import _chat_messages
from .sanitizer import SanitizeConfig, assert_clean

_DEFAULT_SANITIZE = SanitizeConfig()
_CODE_ARTIFACT_SANITIZE = SanitizeConfig(include_entropy=False, include_emails=False)


def _scrub_container_ubuntu(value):
    """Replace only the swift:latest container's /home/ubuntu path in tool stderr."""
    if isinstance(value, str):
        return value.replace("/home/ubuntu/", "<USER_HOME>/").replace("/home/ubuntu", "<USER_HOME>")
    if isinstance(value, dict):
        return {k: _scrub_container_ubuntu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_container_ubuntu(v) for v in value]
    return value


def check_text(value, config: SanitizeConfig = _DEFAULT_SANITIZE):
    """Scan JSON keys and scalar strings, including text embedded in serialized JSON."""
    if isinstance(value, str):
        assert_clean(value, config)
        if value.lstrip().startswith(("{", "[")):
            try:
                nested = json.loads(value)
            except ValueError:
                return
            check_text(nested, config)
    elif isinstance(value, dict):
        for key, item in value.items():
            assert_clean(key, config)
            check_text(item, config)
    elif isinstance(value, list):
        for item in value:
            check_text(item, config)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                obj = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid JSON at line {number}") from None
            if not isinstance(obj, dict):
                raise TypeError(f"Expected object at line {number}")
            yield obj


def _records(paths, held_out, stats):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for path in paths:
        for record in read_jsonl(path):
            stats["read"] += 1
            task = record["task_id"]
            if not isinstance(task, str) or not task.strip():
                raise ValueError("Invalid task_id")
            if task in held_out:
                raise ValueError("Held-out task in training inputs")
            for key in ("turns", "tool_errors"):
                if type(record[key]) is not int or record[key] < 0:
                    raise ValueError(f"Invalid {key}")
            verification = record["final_verification"]
            if verification is not None and type(verification["passed"]) is not bool:
                raise ValueError("Invalid verification status")
            yield record


def _messages(record, *, allow_code_artifacts=False):
    cfg = _CODE_ARTIFACT_SANITIZE if allow_code_artifacts else SanitizeConfig()
    assert_clean(record["final_patch"], cfg)
    for message in record["messages"]:
        for block in message["content"]:
            if len(block) != 1 or next(iter(block)) not in {
                "text",
                "reasoningContent",
                "toolUse",
                "toolResult",
            }:
                raise ValueError("Unsupported trajectory content block")
            if message["role"] not in {"assistant", "user"}:
                raise ValueError("Unexpected trajectory role")
            if "toolResult" in block and message["role"] != "user":
                raise ValueError("Tool result outside user turn")
            if ("toolUse" in block or "reasoningContent" in block) and message[
                "role"
            ] != "assistant":
                raise ValueError("Assistant block outside assistant turn")
            if "toolUse" in block:
                check_text(block["toolUse"]["input"], cfg)
    messages = _chat_messages(record["messages"], [{"text": record["system_prompt"]}])
    for msg in messages:
        if msg["content"] is None:
            msg["content"] = ""
    if allow_code_artifacts:
        messages = _scrub_container_ubuntu(messages)
    validate_messages(messages)
    check_text(messages, cfg)
    return messages


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected conversation")
    for msg in messages:
        if msg["role"] not in {"system", "assistant", "user", "tool"}:
            raise ValueError("Invalid message role")
        if not isinstance(msg["content"], str):
            raise TypeError("Invalid message content")
        if "reasoning_content" in msg and (
            msg["role"] != "assistant" or not isinstance(msg["reasoning_content"], str)
        ):
            raise ValueError("Invalid reasoning content")
        if msg["role"] == "tool" and not isinstance(msg.get("tool_call_id"), str):
            raise ValueError("Missing tool call ID")
        if "tool_calls" in msg:
            if msg["role"] != "assistant" or not isinstance(msg["tool_calls"], list):
                raise ValueError("Invalid tool calls")
            for call in msg["tool_calls"]:
                if (
                    call["type"] != "function"
                    or not isinstance(call["id"], str)
                    or not isinstance(call["function"]["name"], str)
                    or not isinstance(call["function"]["arguments"], str)
                ):
                    raise ValueError("Invalid function call")


def compute_assistant_loss_mask(input_ids, assistant_spans):
    """Return causal LM labels for ordered, nonoverlapping half-open token intervals."""
    labels = [-100] * len(input_ids)
    previous = 0
    for start, end in assistant_spans:
        if (
            type(start) is not int
            or type(end) is not int
            or not previous <= start < end <= len(labels)
        ):
            raise ValueError("Invalid assistant token span")
        labels[start:end] = input_ids[start:end]
        previous = end
    return labels


def _rank(record):
    return (
        record["turns"],
        record["tool_errors"],
        record["system_prompt"],
        json.dumps(record["messages"], sort_keys=True),
    )


def _passed(record):
    return (
        record["final_verification"] is not None and record["final_verification"]["passed"] is True
    )


def _extra_sft_rows(paths, held_out, existing_task_ids, cfg):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    seen = set(existing_task_ids)
    rows = []
    for path in paths:
        for raw in read_jsonl(path):
            task = raw.get("task_id")
            if not isinstance(task, str) or not task.strip():
                raise ValueError("Invalid task_id")
            if task in held_out:
                raise ValueError("Held-out task in training inputs")
            if task in seen:
                raise ValueError(f"Duplicate extra SFT task_id: {task!r}")
            messages = raw.get("messages")
            validate_messages(messages)
            expected_mask = [m["role"] == "assistant" for m in messages]
            mask = raw.get("assistant_turn_mask")
            if mask is not None and (
                mask != expected_mask or not all(type(v) is bool for v in mask)
            ):
                raise ValueError("Incorrect assistant turn mask")
            if not any(expected_mask):
                raise ValueError("Extra SFT row has no assistant turns")
            tools = raw.get("tools", [])
            if not isinstance(tools, list):
                raise TypeError("Invalid tools list in extra SFT row")
            row = {
                "task_id": task,
                "tools": tools,
                "messages": messages,
                "assistant_turn_mask": expected_mask,
            }
            if isinstance(raw.get("reasoning_effort"), str):
                row["reasoning_effort"] = raw["reasoning_effort"]
            check_text(row, cfg)
            seen.add(task)
            rows.append(row)
    return rows


def build_sft_dataset(
    paths,
    *,
    held_out_task_ids=(),
    max_tool_errors=3,
    max_turns=16,
    val_fraction=0.1,
    seed=42,
    allow_code_artifacts=False,
    extra_sft_paths=(),
    compress=False,
    reasoning_effort=None,
):
    if not 0 <= val_fraction < 1 or max_tool_errors < 0 or max_turns < 1:
        raise ValueError("Invalid SFT limits")
    cfg = _CODE_ARTIFACT_SANITIZE if allow_code_artifacts else SanitizeConfig()
    tools = agent_tool_specs()
    stats = Counter()
    held_out = set(held_out_task_ids)
    best = {}
    for record in _records(paths, held_out, stats):
        if (
            not _passed(record)
            or not record["final_patch"].strip()
            or record["tool_errors"] > max_tool_errors
            or record["turns"] > max_turns
        ):
            stats["filtered"] += 1
            continue
        key = (record["task_id"], record["final_patch"])
        if key in best:
            stats["duplicates"] += 1
            if _rank(best[key]) <= _rank(record):
                continue
        best[key] = record
    tasks = sorted(
        {key[0] for key in best},
        key=lambda task: hashlib.sha256(f"{seed}:{task}".encode()).digest(),
    )
    nval = min(len(tasks) - 1, math.ceil(len(tasks) * val_fraction)) if tasks else 0
    val_tasks = set(tasks[:nval])
    splits = {"train": [], "val": []}
    for (task, _), record in sorted(best.items()):
        if compress:
            record, _ = compress_trajectory(record)
        messages = _messages(record, allow_code_artifacts=allow_code_artifacts)
        turns = [m["role"] == "assistant" for m in messages]
        if not any(turns):
            raise ValueError("Verified trace has no assistant turns")
        row = {"task_id": task, "tools": tools, "messages": messages, "assistant_turn_mask": turns}
        if reasoning_effort is not None:
            row["reasoning_effort"] = reasoning_effort
        check_text(row, cfg)
        splits["val" if task in val_tasks else "train"].append(row)
    if extra_sft_paths:
        existing_ids = {row["task_id"] for rows in splits.values() for row in rows}
        extra = _extra_sft_rows(extra_sft_paths, held_out, existing_ids, cfg)
        splits["train"].extend(extra)
        stats["extra_train"] = len(extra)
    stats.update({name: len(rows) for name, rows in splits.items()})
    return splits, dict(stats)


def build_dpo_dataset(
    teacher_paths, student_paths, *, held_out_task_ids=(), allow_code_artifacts=False
):
    cfg = _CODE_ARTIFACT_SANITIZE if allow_code_artifacts else SanitizeConfig()
    tools = agent_tool_specs()
    stats = Counter()
    held_out = set(held_out_task_ids)
    sides = []
    for teacher, paths in ((True, teacher_paths), (False, student_paths)):
        groups = defaultdict(list)
        for rec in _records(paths, held_out, stats):
            if rec["backend"] != ("remote" if teacher else "local_mlx"):
                raise ValueError("Unexpected backend in preference input")
            verified = rec["final_verification"]
            if teacher:
                eligible = _passed(rec)
            else:
                eligible = (
                    verified is not None
                    and verified["passed"] is False
                    and verified.get("category") != "infra_error"
                ) or (verified is None and rec["stop_reason"] == "malformed_tool_calls")
            if eligible:
                groups[rec["task_id"]].append(rec)
        sides.append(groups)
    chosen, rejected = sides
    rows = []
    for task in sorted(chosen.keys() & rejected.keys()):
        branches = []
        for group in (chosen, rejected):
            by_prompt = {}
            for rec in sorted(group[task], key=_rank):
                messages = _messages(rec, allow_code_artifacts=allow_code_artifacts)
                first = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), None)
                if first is None or first == 0:
                    continue
                prompt = json.dumps(messages[:first], sort_keys=True)
                by_prompt.setdefault(prompt, messages[first:])
            branches.append(by_prompt)
        for prompt in sorted(branches[0].keys() & branches[1].keys()):
            good, bad = (branch[prompt] for branch in branches)
            if good == bad:
                continue
            row = {
                "task_id": task,
                "tools": tools,
                "prompt": json.loads(prompt),
                "chosen": good,
                "rejected": bad,
            }
            check_text(row, cfg)
            rows.append(row)
    stats["pairs"] = len(rows)
    return rows, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sft = commands.add_parser("sft")
    sft.add_argument("--input", nargs="+", required=True)
    sft.add_argument(
        "--extra-sft",
        nargs="+",
        type=Path,
        default=(),
        help="Additional pre-formatted SFT JSONL files appended to the train split",
    )
    sft.add_argument("--max-tool-errors", type=int, default=3)
    sft.add_argument("--max-turns", type=int, default=16)
    sft.add_argument("--val-fraction", type=float, default=0.1)
    sft.add_argument("--seed", type=int, default=42)
    sft.add_argument(
        "--compress",
        action="store_true",
        help="Apply deterministic trajectory compression before SFT formatting",
    )
    sft.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        default=None,
        help="Optional Inkling reasoning_effort header tag attached to formatted SFT rows",
    )
    dpo = commands.add_parser("dpo")
    dpo.add_argument("--teacher", nargs="+", required=True)
    dpo.add_argument("--student", nargs="+", required=True)
    for command in (sft, dpo):
        command.add_argument("--output-dir", type=Path, required=True, help="New dataset directory")
        command.add_argument("--held-out-manifest", type=Path, help="Eval manifest or list of IDs")
        command.add_argument(
            "--allow-code-artifacts",
            action="store_true",
            help="Skip entropy/email false positives in verified code trajectories while keeping all high-confidence secret and home-path checks fail-closed",
        )
    args = parser.parse_args()
    held_out = []
    if args.held_out_manifest:
        manifest = yaml.safe_load(args.held_out_manifest.read_text())
        held_out = (
            [e["task_id"] for e in manifest["entries"]] if isinstance(manifest, dict) else manifest
        )
        if not isinstance(held_out, list) or not all(isinstance(i, str) and i for i in held_out):
            parser.error("Invalid held-out task IDs")
    if args.command == "sft":
        files, stats = build_sft_dataset(
            args.input,
            max_tool_errors=args.max_tool_errors,
            max_turns=args.max_turns,
            val_fraction=args.val_fraction,
            seed=args.seed,
            held_out_task_ids=held_out,
            allow_code_artifacts=args.allow_code_artifacts,
            extra_sft_paths=args.extra_sft,
            compress=args.compress,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        rows, stats = build_dpo_dataset(
            args.teacher,
            args.student,
            held_out_task_ids=held_out,
            allow_code_artifacts=args.allow_code_artifacts,
        )
        files = {"dpo_pairs": rows}
    cfg = _CODE_ARTIFACT_SANITIZE if args.allow_code_artifacts else SanitizeConfig()
    dest = args.output_dir
    if dest.exists():
        parser.error("Output directory already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for name, rows in files.items():
            with (stage / f"{name}.jsonl").open("w", encoding="utf-8") as out:
                for row in rows:
                    check_text(row, cfg)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        (stage / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        os.rename(stage, dest)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
