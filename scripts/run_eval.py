#!/usr/bin/env python3
"""Run a local coding evaluation suite and save outcomes and full trajectories."""

import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from fcntl import LOCK_EX, flock
from functools import partial
from pathlib import Path
from typing import get_args

import httpx
import yaml
from pydantic import ValidationError
from rich.console import Console

from ergo_distill import sanitizer
from ergo_distill.agent_loop import TrajectoryRecord, run_agent_loop, save_trajectory_jsonl
from ergo_distill.eval_runner import (
    EvalSuiteManifest,
    SolverOutput,
    run_eval_suite,
)
from ergo_distill.local_client import LocalMLXClient
from ergo_distill.verifier import Language, verify_docker, verify_macos

SANITIZE = sanitizer.SanitizeConfig(fail_closed=True)
CLI_ERRORS = (httpx.HTTPError, OSError, ValueError, yaml.YAMLError)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


@contextmanager
def lock_output(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".pipeline.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        yield


def iter_trajectories(path, *, reset=False):
    """Load the archive, recovering only a truncated final JSON write."""
    with path.open("a+b") as stream:
        if reset:
            stream.truncate(0)
            return
        stream.seek(0)
        while line := stream.readline():
            try:
                record = TrajectoryRecord.model_validate_json(line)
            except ValidationError:
                if line.endswith(b"\n"):
                    raise
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    stream.truncate(stream.tell() - len(line))
                    return
                raise
            yield record


def prompt_for(entry, *, sanitize=False):
    try:
        prompt = entry.prompt
        if sanitize:
            prompt, _ = sanitizer.sanitize_text(prompt, SANITIZE)
        return prompt
    except (OSError, sanitizer.SensitiveContentError):
        raise sanitizer.SensitiveContentError(
            f"Sanitization rejected task {entry.task_id!r}"
        ) from None


def collect_trajectory(
    entry,
    client,
    *,
    prompt,
    max_turns,
    path,
    max_malformed_calls=3,
    show_turn_budget=False,
    aci_mode=False,
    commit_fork_turn=None,
    commit_fork_k=3,
):
    verifier = verify_macos if entry.task.backend == "macos_local" else verify_docker
    record = run_agent_loop(
        entry.task,
        client,
        task_id=entry.task_id,
        prompt=prompt,
        max_turns=max_turns,
        max_malformed_calls=max_malformed_calls,
        verifier=verifier,
        show_turn_budget=show_turn_budget,
        aci_mode=aci_mode,
        commit_fork_turn=commit_fork_turn,
        commit_fork_k=commit_fork_k,
    )
    try:
        if record.final_verification is None:
            verification = verifier(entry.task, record.final_patch)
            record = record.model_copy(
                update={
                    "final_verification": verification,
                    "duration_seconds": record.duration_seconds + verification.duration_seconds,
                }
            )
    finally:
        save_trajectory_jsonl(record, path)
    return record


def _decode_rate(record):
    tokens = seconds = 0
    rates = []
    for message in record.messages:
        if (rate := message.get("tokens_per_second")) is None:
            continue
        rates.append(rate)
        if rate > 0:
            output = message["usage"]["output_tokens"]
            tokens += output
            seconds += output / rate
    return tokens / seconds if seconds else (0.0 if rates else None)


def _run(args, manifest):
    with lock_output(args.output_dir), ExitStack() as stack:
        path = args.output_dir / "trajectories.jsonl"
        for trace in iter_trajectories(path, reset=not args.resume):
            if trace.backend != "local_mlx" or trace.model_id != args.model:
                raise ValueError(
                    "Evaluation output contains traces from a different model or backend"
                )
        if not args.resume:
            (args.output_dir / "summary.json").unlink(missing_ok=True)
        client = None

        def solve(entry):
            nonlocal client
            prompt = prompt_for(entry, sanitize=args.sanitize_prompts)
            if client is None:
                local_kwargs = {"base_url": args.base_url}
                if args.request_timeout is not None:
                    local_kwargs["timeout"] = args.request_timeout
                if args.reasoning_effort is not None:
                    local_kwargs["reasoning_effort"] = args.reasoning_effort
                client = stack.enter_context(LocalMLXClient(args.model, **local_kwargs))
            record = collect_trajectory(
                entry,
                client,
                prompt=prompt,
                max_turns=args.max_turns,
                path=path,
                show_turn_budget=args.show_turn_budget,
                aci_mode=args.aci,
                commit_fork_turn=args.commit_fork_turn,
                commit_fork_k=args.commit_fork_k,
            )
            return SolverOutput(
                patch=record.final_patch,
                verification=record.final_verification,
                turns=record.turns,
                tool_errors=record.tool_errors,
                cost_usd=record.total_cost_usd,
                decode_tok_s=_decode_rate(record),
                duration_seconds=record.duration_seconds,
                trajectory_path=path,
            )

        evaluate = partial(run_eval_suite, solver=solve, output_dir=args.output_dir)
        evaluate(manifest, resume=args.resume)
    return 0


def _languages(value):
    languages = {language.strip() for language in value.split(",")}
    if languages - set(get_args(Language)):
        raise argparse.ArgumentTypeError("Choose a comma-separated list of python, rust, swift")
    return languages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local_mlx",), default="local_mlx")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-turns", type=positive_int, default=16)
    parser.add_argument(
        "--show-turn-budget",
        action="store_true",
        help="Append compact turn-remaining and edit-count footer to tool outputs (opt-in).",
    )
    parser.add_argument(
        "--aci",
        action="store_true",
        help="Enable ACI Harness v1 (line-numbered read_file, diagnostic edit_file, dup-call breaker, turn footer).",
    )
    parser.add_argument(
        "--commit-fork-turn",
        type=positive_int,
        default=None,
        help="Optional turn to trigger Speculative Edit-Commit Forking if 0 edits have been made.",
    )
    parser.add_argument(
        "--commit-fork-k",
        type=positive_int,
        default=3,
        help="Number of 1-turn edit proposals when --commit-fork-turn is enabled (default: 3).",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--languages", type=_languages)
    parser.add_argument("--sanitize-prompts", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="Ergotamine-Coder-26B-A3B")
    parser.add_argument("--request-timeout", type=float)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        default=None,
        help="Optional reasoning_effort forwarded to local Splash server.",
    )
    args = parser.parse_args(argv)
    try:
        manifest = EvalSuiteManifest.load(args.manifest)
        entries = tuple(
            entry
            for entry in manifest.entries
            if args.languages is None or entry.task.language in args.languages
        )[: args.limit]
        if not entries:
            raise ValueError("No manifest tasks match the requested filters")
        return _run(args, manifest.model_copy(update={"entries": entries}))
    except CLI_ERRORS as error:
        Console(stderr=True).print(str(error), style="red", markup=False)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
