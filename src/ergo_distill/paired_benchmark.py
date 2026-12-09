"""Paired frontier-alone vs. frontier+ergotamine (and optional frontier-subagent control) benchmark."""

from __future__ import annotations

import inspect
import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from fcntl import LOCK_EX, flock
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .agent_loop import OUTPUT_LIMIT, _Workspace
from .eval_runner import EvalSuiteEntry, EvalSuiteManifest
from .local_client import LocalMLXClient
from .openai_client import (
    OpenAIResponsesClient,
    OpenAITokenUsage,
    ReasoningEffort,
    strip_encrypted_reasoning,
)
from .release_eval.stats import bootstrap_delta_ci, mcnemar_exact_p
from .types import BudgetExceededError
from .verifier import (
    EvalTask,
    Language,
    PatchApplyError,
    VerificationResult,
    patched_workspace,
    verify_docker,
    verify_macos,
)

ArmName = Literal["arm_a", "arm_b", "arm_c"]
SubagentMode = Literal["read_only", "propose_patch"]
SubagentBackend = Literal["local_ergotamine", "frontier_openai"]
OutcomeCategory = Literal[
    "passed", "test_failed", "patch_failed", "timeout", "infra_error", "budget_exceeded"
]
Verifier = Callable[[EvalTask, str], VerificationResult]

ARM_LABELS: dict[ArmName, str] = {
    "arm_a": "Frontier alone",
    "arm_b": "Frontier + ergotamine v5.7b",
    "arm_c": "Frontier + frontier subagent (control)",
}

COORDINATOR_ALONE_SYSTEM_PROMPT = (
    "Solve the user's coding task in the disposable workspace. Inspect the relevant files, "
    "make the smallest correct edit, run the tests, and finish with a summary."
)

COORDINATOR_DELEGATING_SYSTEM_PROMPT = (
    "Solve the user's coding task in the disposable workspace. Make the smallest correct edit, "
    "verify with `run_tests`, and finish with a concise summary.\n\n"
    "You are coordinating a fast, low-cost scoped coding subagent via `delegate_subagent` and "
    "`apply_subagent_patch`. To keep your own context compact and minimize coordinator token usage:\n"
    "- Prefer delegating bounded codebase exploration (`mode='read_only'`) rather than reading "
    "large source/test files yourself.\n"
    "- Prefer delegating well-scoped code, typing stub, test, or doc changes "
    "(`mode='propose_patch'`) to the subagent; it works on an isolated snapshot of your workspace "
    "and returns a `delegation_id`, summary, test status, and unified diff without mutating your "
    "files.\n"
    "- When a task touches multiple independent areas (e.g. implementation vs. tests/docs), you "
    "may emit multiple `delegate_subagent` calls in the same turn to run them in parallel.\n"
    "- Review each delegated result, call `apply_subagent_patch(delegation_id)` to adopt good "
    "patches (or make targeted follow-up edits yourself), run `run_tests`, and call `finish`."
)

SUBAGENT_READ_ONLY_SYSTEM_PROMPT = (
    "You are a scoped coding subagent running in read-only mode on a snapshot of a repository. "
    "Use `list_files`, `read_file`, and `search_code` to answer the coordinator's goal accurately "
    "with exact file paths, line numbers, symbols, and a concise fix plan, then call `finish`."
)

SUBAGENT_PATCH_SYSTEM_PROMPT = (
    "You are a scoped coding subagent working on an isolated copy of a repository. "
    "Inspect the scoped files, make the minimal correct edit for the coordinator's goal, "
    "optionally run `run_tests` to verify, and call `finish` with a concise summary of your change."
)


class TokenCounters(BaseModel):
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_input_tokens: int = 0
    api_calls: int = 0
    retries: int = 0
    cost_usd: Decimal = Decimal(0)
    api_time_seconds: float = 0.0

    def add_openai(self, usage: OpenAITokenUsage, *, cost_usd: Decimal, latency_ms: int, retries: int) -> None:
        self.input_tokens += usage.input_tokens
        self.cache_read_input_tokens += usage.cache_read_input_tokens
        self.cache_write_input_tokens += usage.cache_write_input_tokens
        self.output_tokens += usage.output_tokens
        self.reasoning_tokens += usage.reasoning_tokens
        self.total_input_tokens += usage.total_input_tokens
        self.api_calls += 1
        self.retries += retries
        self.cost_usd += cost_usd
        self.api_time_seconds += latency_ms / 1000.0


class LocalUsageCounters(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0
    retries: int = 0
    runtime_seconds: float = 0.0
    decode_tokens_for_tps: int = 0
    decode_seconds_for_tps: float = 0.0

    @property
    def mean_decode_tok_s(self) -> float | None:
        if self.decode_seconds_for_tps <= 0:
            return None
        return self.decode_tokens_for_tps / self.decode_seconds_for_tps


class _DelegationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=1)
    scope_paths: list[str] | None = None
    mode: SubagentMode = "read_only"
    max_turns: int = 12


class DelegationRecord(BaseModel):
    delegation_id: str
    mode: SubagentMode
    goal: str
    scope_paths: list[str] = Field(default_factory=list)
    subagent_backend: SubagentBackend
    subagent_model: str
    turns: int = 0
    api_calls: int = 0
    retries: int = 0
    tool_errors: int = 0
    stop_reason: str = ""
    error: str | None = None
    input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_input_tokens: int = 0
    cost_usd: Decimal = Decimal(0)
    duration_seconds: float = 0.0
    decode_tok_s: float | None = None
    files_changed: list[str] = Field(default_factory=list)
    patch: str = ""
    patch_chars: int = 0
    subagent_test_passed: bool | None = None
    summary: str = ""
    applied_by_coordinator: bool = False
    reworked_by_coordinator: bool = False


class ArmRunOutcome(BaseModel):
    task_id: str
    language: Language
    difficulty: str
    context_bucket: str
    arm: ArmName
    arm_order_index: int
    coordinator_model: str
    coordinator_reasoning_effort: str
    subagent_model: str | None = None
    passed: bool
    category: OutcomeCategory
    stop_reason: str
    infra_error: str | None = None
    timed_out: bool = False
    wall_time_seconds: float
    coordinator_turns: int
    coordinator_tool_errors: int
    coordinator_usage: TokenCounters
    frontier_subagent_usage: TokenCounters
    local_ergotamine_usage: LocalUsageCounters
    delegated: bool
    delegations: list[DelegationRecord] = Field(default_factory=list)
    final_patch_chars: int = 0
    verification: VerificationResult | None = None
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def total_frontier_cost_usd(self) -> Decimal:
        return self.coordinator_usage.cost_usd + self.frontier_subagent_usage.cost_usd


class ArmTrajectoryRecord(BaseModel):
    task_id: str
    arm: ArmName
    coordinator_model: str
    subagent_model: str | None = None
    system_prompt: str
    prompt: str
    events: list[dict[str, Any]]
    delegations: list[DelegationRecord]
    final_patch: str
    verification: VerificationResult | None
    stop_reason: str
    wall_time_seconds: float


class PairedBenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arms: tuple[ArmName, ...] = ("arm_a", "arm_b")
    seed: int = 42
    max_turns: int = Field(default=20, ge=1)
    subagent_max_turns_cap: int = Field(default=14, ge=1)
    max_malformed_calls: int = Field(default=4, ge=1)
    wall_time_limit_seconds: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    max_frontier_output_tokens: int = Field(default=60_000, ge=1024)
    coordinator_max_output_tokens: int = Field(default=16_384, ge=256)
    subagent_max_output_tokens: int = Field(default=8_192, ge=256)
    coordinator_reasoning_effort: ReasoningEffort = "medium"
    control_subagent_reasoning_effort: ReasoningEffort = "low"
    local_subagent_reasoning_effort: ReasoningEffort | None = "low"
    local_max_retries: int = Field(default=3, ge=1)
    max_parallel_delegations: int = Field(default=3, ge=1, le=8)
    cache_policy: str = "developer_prefix_append_only_with_session_key"


def balanced_arm_order(arms: Sequence[ArmName], task_index: int, *, seed: int = 42) -> list[ArmName]:
    """Deterministic balanced arm ordering per task so every arm gets equal first-slot share."""
    unique_arms = list(arms)
    if len(unique_arms) <= 1:
        return unique_arms
    rng = random.Random(seed)
    base_perm = list(unique_arms)
    rng.shuffle(base_perm)
    shift = task_index % len(base_perm)
    return base_perm[shift:] + base_perm[:shift]


def _tool_specs_for_functions(functions: Sequence[Callable[..., Any]]) -> tuple[
    dict[str, TypeAdapter[Any]],
    dict[str, list[str]],
    list[dict[str, Any]],
]:
    adapters = {fn.__name__: TypeAdapter(fn) for fn in functions}
    param_names = {fn.__name__: list(inspect.signature(fn).parameters) for fn in functions}
    specs = [
        {
            "type": "function",
            "name": fn.__name__,
            "description": (fn.__doc__ or "").strip(),
            "parameters": adapters[fn.__name__].json_schema(),
            "strict": False,
        }
        for fn in functions
    ]
    return adapters, param_names, specs


def _subagent_turn_footer(*, turns: int, max_turns: int, edited: int, mode: SubagentMode) -> str:
    rem = max_turns - turns
    if mode == "propose_patch":
        if edited == 0 and turns >= max(1, max_turns // 2):
            hint = "; no files edited yet — apply your targeted edit_file or write_file now."
        elif rem <= 2:
            hint = "; turn limit approaching — verify or call finish now."
        else:
            hint = ""
        return f"\n[Subagent turn {turns}/{max_turns} ({rem} left) | {edited} file(s) edited{hint}]"
    hint = "; call finish with your concise findings now." if rem <= 2 else ""
    return f"\n[Subagent turn {turns}/{max_turns} ({rem} left){hint}]"


def _local_converse_with_retry(
    client: LocalMLXClient,
    *,
    messages: Sequence[dict[str, Any]],
    system: Sequence[dict[str, Any]],
    tool_config: dict[str, Any],
    max_retries: int,
    reasoning_effort: ReasoningEffort | None = None,
) -> tuple[Any, int]:
    delay = 1.0
    for retries, attempt in enumerate(range(1, max_retries + 1)):
        try:
            res = client.converse(
                messages,
                system=system,
                tool_config=tool_config,
                reasoning_effort=reasoning_effort,
            )
            return res, retries
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
            if attempt == max_retries:
                raise
        except httpx.HTTPStatusError as exc:
            if attempt == max_retries or exc.response.status_code < 500:
                raise
        time.sleep(random.uniform(0, delay))
        delay = min(delay * 2, 10.0)
    raise AssertionError("Local retry loop exhausted")


def _run_local_subagent(
    *,
    delegation_id: str,
    task: EvalTask,
    coordinator_root: Path,
    verifier: Verifier,
    local_client: LocalMLXClient,
    goal: str,
    scope_paths: list[str],
    mode: SubagentMode,
    max_turns: int,
    deadline: float,
    local_max_retries: int,
    reasoning_effort: ReasoningEffort | None,
) -> DelegationRecord:
    started = time.monotonic()
    system_prompt = (
        SUBAGENT_READ_ONLY_SYSTEM_PROMPT if mode == "read_only" else SUBAGENT_PATCH_SYSTEM_PROMPT
    )
    scope_text = (
        "\nScoped paths:\n" + "\n".join(f"- {p}" for p in scope_paths) if scope_paths else ""
    )
    prompt = f"Goal:\n{goal}{scope_text}"

    turns = calls_count = retries_total = errors = 0
    in_toks = out_toks = 0
    decode_tokens = 0
    decode_seconds = 0.0
    summary = ""
    stop_reason = "max_turns"
    error_msg: str | None = None
    files_changed: list[str] = []
    patch = ""
    subagent_test_passed: bool | None = None

    try:
        with patched_workspace(coordinator_root, "") as baseline, patched_workspace(
            baseline, ""
        ) as sub_root:
            sub_task = task.model_copy(update={"workspace": baseline})
            work = _Workspace(sub_root, sub_task, verifier, aci_mode=True)
            if mode == "read_only":
                functions = [work.list_files, work.read_file, work.search_code, work.finish]
            else:
                functions = [
                    work.list_files,
                    work.read_file,
                    work.search_code,
                    work.write_file,
                    work.edit_file,
                    work.run_tests,
                    work.finish,
                ]
            adapters = {fn.__name__: TypeAdapter(fn) for fn in functions}
            param_names = {fn.__name__: list(inspect.signature(fn).parameters) for fn in functions}
            tools = [
                {
                    "toolSpec": {
                        "name": fn.__name__,
                        "description": fn.__doc__,
                        "inputSchema": {"json": adapters[fn.__name__].json_schema()},
                    }
                }
                for fn in functions
            ]
            messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": prompt}]}]
            seen_reads: set[tuple[str, str]] = set()
            malformed = 0

            for _ in range(max_turns):
                if time.monotonic() >= deadline:
                    stop_reason = "wall_time_limit"
                    break
                response, retries = _local_converse_with_retry(
                    local_client,
                    messages=messages,
                    system=[{"text": system_prompt}],
                    tool_config={"tools": tools},
                    max_retries=local_max_retries,
                    reasoning_effort=reasoning_effort,
                )
                turns += 1
                calls_count += 1
                retries_total += retries
                in_toks += response.usage.input_tokens
                out_toks += response.usage.output_tokens
                if response.tokens_per_second > 0 and response.usage.output_tokens > 0:
                    decode_tokens += response.usage.output_tokens
                    decode_seconds += response.usage.output_tokens / response.tokens_per_second

                msg = response.message
                messages.append(msg)
                text_parts = [b["text"] for b in msg["content"] if "text" in b]
                if text_parts:
                    summary = "\n".join(text_parts)
                tool_calls = [b["toolUse"] for b in msg["content"] if "toolUse" in b]
                if not tool_calls:
                    stop_reason = response.stop_reason
                    break

                results = []
                for call in tool_calls:
                    status = "success"
                    try:
                        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                            raise TypeError("Malformed tool call")
                        if call["name"] not in adapters or not isinstance(call.get("input"), dict):
                            raise TypeError("Unknown tool or malformed arguments")
                        sig = (call["name"], json.dumps(call["input"], sort_keys=True))
                        if call["name"] in {"read_file", "search_code", "list_files"} and sig in seen_reads:
                            output = "Duplicate read skipped (already in context)."
                        else:
                            output = adapters[call["name"]].validate_python(call["input"], strict=True)
                        if call["name"] in {"read_file", "search_code", "list_files"}:
                            seen_reads.add(sig)
                        elif call["name"] in {"write_file", "edit_file"}:
                            seen_reads.clear()
                        elif call["name"] == "finish":
                            summary = output
                    except (ValidationError, TypeError) as exc:
                        if isinstance(exc, ValidationError):
                            allowed = ", ".join(param_names.get(call["name"], ()))
                            output = f"Invalid tool arguments for {call['name']}; allowed: {allowed}"
                        else:
                            output = str(exc)
                        malformed += 1
                        status = "error"
                    except (ValueError, OSError) as exc:
                        output = exc.strerror if isinstance(exc, OSError) else str(exc)
                        status = "error"
                    errors += status == "error"
                    results.append(
                        {
                            "toolResult": {
                                "toolUseId": call.get("toolUseId", "") if isinstance(call, dict) else "",
                                "status": status,
                                "content": [{"text": output or "(empty)"}],
                            }
                        }
                    )
                    if work.finished or malformed >= 3:
                        break
                if results and not work.finished:
                    footer = _subagent_turn_footer(
                        turns=turns, max_turns=max_turns, edited=len(work.changed), mode=mode
                    )
                    last_content = results[-1]["toolResult"]["content"]
                    if last_content and "text" in last_content[-1]:
                        last_content[-1]["text"] += footer
                messages.append({"role": "user", "content": results})
                if work.finished:
                    stop_reason = "finish"
                    break
                if malformed >= 3:
                    stop_reason = "malformed_tool_calls"
                    break

            if mode == "propose_patch":
                files_changed = sorted(str(p) for p in work.changed)
                patch = work.patch()
                if work.verification is not None:
                    subagent_test_passed = work.verification.passed
    except (httpx.HTTPError, OSError, ValueError) as exc:
        stop_reason = "infra_error"
        error_msg = str(exc)[:500]

    elapsed = time.monotonic() - started
    decode_tps = (decode_tokens / decode_seconds) if decode_seconds > 0 else None
    return DelegationRecord(
        delegation_id=delegation_id,
        mode=mode,
        goal=goal,
        scope_paths=list(scope_paths),
        subagent_backend="local_ergotamine",
        subagent_model=local_client.model_id,
        turns=turns,
        api_calls=calls_count,
        retries=retries_total,
        tool_errors=errors,
        stop_reason=stop_reason,
        error=error_msg,
        input_tokens=in_toks,
        output_tokens=out_toks,
        total_input_tokens=in_toks,
        cost_usd=Decimal(0),
        duration_seconds=elapsed,
        decode_tok_s=decode_tps,
        files_changed=files_changed,
        patch=patch,
        patch_chars=len(patch),
        subagent_test_passed=subagent_test_passed,
        summary=summary[:OUTPUT_LIMIT],
    )


def _run_frontier_subagent(
    *,
    delegation_id: str,
    task_id: str,
    arm: ArmName,
    task: EvalTask,
    coordinator_root: Path,
    verifier: Verifier,
    openai_client: OpenAIResponsesClient,
    goal: str,
    scope_paths: list[str],
    mode: SubagentMode,
    max_turns: int,
    deadline: float,
    max_output_tokens: int,
    reasoning_effort: ReasoningEffort,
) -> DelegationRecord:
    started = time.monotonic()
    system_prompt = (
        SUBAGENT_READ_ONLY_SYSTEM_PROMPT if mode == "read_only" else SUBAGENT_PATCH_SYSTEM_PROMPT
    )
    scope_text = (
        "\nScoped paths:\n" + "\n".join(f"- {p}" for p in scope_paths) if scope_paths else ""
    )
    prompt = f"Goal:\n{goal}{scope_text}"

    turns = errors = 0
    counters = TokenCounters()
    summary = ""
    stop_reason = "max_turns"
    error_msg: str | None = None
    files_changed: list[str] = []
    patch = ""
    subagent_test_passed: bool | None = None

    try:
        with patched_workspace(coordinator_root, "") as baseline, patched_workspace(
            baseline, ""
        ) as sub_root:
            sub_task = task.model_copy(update={"workspace": baseline})
            work = _Workspace(sub_root, sub_task, verifier, aci_mode=True)
            if mode == "read_only":
                functions = [work.list_files, work.read_file, work.search_code, work.finish]
            else:
                functions = [
                    work.list_files,
                    work.read_file,
                    work.search_code,
                    work.write_file,
                    work.edit_file,
                    work.run_tests,
                    work.finish,
                ]
            adapters, param_names, tool_specs = _tool_specs_for_functions(functions)
            input_items: list[dict[str, Any]] = [
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            seen_reads: set[tuple[str, str]] = set()
            malformed = 0
            cache_key = f"ergo-paired:{task_id}:{arm}:sub:{delegation_id}"

            for _ in range(max_turns):
                if time.monotonic() >= deadline:
                    stop_reason = "wall_time_limit"
                    break
                response = openai_client.respond(
                    input_items,
                    tools=tool_specs,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=reasoning_effort,
                    prompt_cache_key=cache_key,
                    ledger_metadata={
                        "task_id": task_id,
                        "arm": arm,
                        "role": "frontier_subagent",
                        "delegation_id": delegation_id,
                    },
                )
                turns += 1
                counters.add_openai(
                    response.usage,
                    cost_usd=response.cost_usd,
                    latency_ms=response.latency_ms,
                    retries=response.retries,
                )
                input_items.extend(response.raw_output_items)
                text_parts = [b["text"] for b in response.message["content"] if "text" in b]
                if text_parts:
                    summary = "\n".join(text_parts)
                tool_calls = [b["toolUse"] for b in response.message["content"] if "toolUse" in b]
                if not tool_calls:
                    stop_reason = response.stop_reason
                    break

                turn_tool_outputs = 0
                for call in tool_calls:
                    status = "success"
                    try:
                        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                            raise TypeError("Malformed tool call")
                        if call["name"] not in adapters or not isinstance(call.get("input"), dict):
                            raise TypeError("Unknown tool or malformed arguments")
                        sig = (call["name"], json.dumps(call["input"], sort_keys=True))
                        if call["name"] in {"read_file", "search_code", "list_files"} and sig in seen_reads:
                            output = "Duplicate read skipped (already in context)."
                        else:
                            output = adapters[call["name"]].validate_python(call["input"], strict=True)
                        if call["name"] in {"read_file", "search_code", "list_files"}:
                            seen_reads.add(sig)
                        elif call["name"] in {"write_file", "edit_file"}:
                            seen_reads.clear()
                        elif call["name"] == "finish":
                            summary = output
                    except (ValidationError, TypeError) as exc:
                        if isinstance(exc, ValidationError):
                            allowed = ", ".join(param_names.get(call["name"], ()))
                            output = f"Invalid tool arguments for {call['name']}; allowed: {allowed}"
                        else:
                            output = str(exc)
                        malformed += 1
                        status = "error"
                    except (ValueError, OSError) as exc:
                        output = exc.strerror if isinstance(exc, OSError) else str(exc)
                        status = "error"
                    errors += status == "error"
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": call.get("toolUseId", "") if isinstance(call, dict) else "",
                            "output": output or "(empty)",
                        }
                    )
                    turn_tool_outputs += 1
                    if work.finished or malformed >= 3:
                        break
                if turn_tool_outputs and not work.finished:
                    footer = _subagent_turn_footer(
                        turns=turns, max_turns=max_turns, edited=len(work.changed), mode=mode
                    )
                    input_items[-1]["output"] = str(input_items[-1]["output"]) + footer
                if work.finished:
                    stop_reason = "finish"
                    break
                if malformed >= 3:
                    stop_reason = "malformed_tool_calls"
                    break

            if mode == "propose_patch":
                files_changed = sorted(str(p) for p in work.changed)
                patch = work.patch()
                if work.verification is not None:
                    subagent_test_passed = work.verification.passed
    except BudgetExceededError:
        raise
    except (httpx.HTTPError, OSError, ValueError) as exc:
        stop_reason = "infra_error"
        error_msg = str(exc)[:500]

    elapsed = time.monotonic() - started
    return DelegationRecord(
        delegation_id=delegation_id,
        mode=mode,
        goal=goal,
        scope_paths=list(scope_paths),
        subagent_backend="frontier_openai",
        subagent_model=openai_client.config.model_id,
        turns=turns,
        api_calls=counters.api_calls,
        retries=counters.retries,
        tool_errors=errors,
        stop_reason=stop_reason,
        error=error_msg,
        input_tokens=counters.input_tokens,
        cache_read_input_tokens=counters.cache_read_input_tokens,
        cache_write_input_tokens=counters.cache_write_input_tokens,
        output_tokens=counters.output_tokens,
        reasoning_tokens=counters.reasoning_tokens,
        total_input_tokens=counters.total_input_tokens,
        cost_usd=counters.cost_usd,
        duration_seconds=elapsed,
        files_changed=files_changed,
        patch=patch,
        patch_chars=len(patch),
        subagent_test_passed=subagent_test_passed,
        summary=summary[:OUTPUT_LIMIT],
    )


def _apply_patch_to_live_workspace(work: _Workspace, delegation: DelegationRecord) -> str:
    if not delegation.patch.strip():
        raise ValueError(f"Delegation {delegation.delegation_id} produced an empty patch")
    # Atomically verify and stage patch onto an isolated copy before copying changed files back.
    with patched_workspace(work.root, delegation.patch) as staged:
        for rel_str in delegation.files_changed:
            rel = Path(rel_str)
            src = staged / rel
            dst = work.path(rel_str)
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
            elif dst.exists():
                dst.unlink()
            work.changed.add(rel)
    work.verification = None
    delegation.applied_by_coordinator = True
    return f"Applied patch from {delegation.delegation_id} to files: {', '.join(delegation.files_changed)}"


def run_single_arm(
    entry: EvalSuiteEntry,
    *,
    arm: ArmName,
    arm_order_index: int,
    config: PairedBenchmarkConfig,
    frontier_client: OpenAIResponsesClient,
    local_client: LocalMLXClient | None = None,
    verifier: Verifier | None = None,
) -> tuple[ArmRunOutcome, ArmTrajectoryRecord]:
    """Execute one task under one arm (arm_a, arm_b, or arm_c) and return outcome + full trace."""
    if arm == "arm_b" and local_client is None:
        raise ValueError("arm_b requires a local_client for ergotamine v5.7b")
    task = entry.task
    verifier = verifier or (verify_docker if task.backend == "docker" else verify_macos)
    allow_delegation = arm in {"arm_b", "arm_c"}
    system_prompt = (
        COORDINATOR_DELEGATING_SYSTEM_PROMPT if allow_delegation else COORDINATOR_ALONE_SYSTEM_PROMPT
    )
    subagent_model = (
        local_client.model_id
        if arm == "arm_b" and local_client is not None
        else (frontier_client.config.model_id if arm == "arm_c" else None)
    )

    started = time.monotonic()
    deadline = started + config.wall_time_limit_seconds
    coord_usage = TokenCounters()
    frontier_sub_usage = TokenCounters()
    local_sub_usage = LocalUsageCounters()
    delegations: list[DelegationRecord] = []
    delegation_by_id: dict[str, DelegationRecord] = {}
    coordinator_edited_after_delegation: set[str] = set()
    events: list[dict[str, Any]] = []
    turns = errors = malformed = 0
    stop_reason = "max_turns"
    infra_error: str | None = None
    timed_out = False
    budget_hit = False
    final_patch = ""
    final_verification: VerificationResult | None = None

    with patched_workspace(task.workspace, "") as baseline, patched_workspace(
        baseline, ""
    ) as root:
        work = _Workspace(
            root, task.model_copy(update={"workspace": baseline}), verifier, aci_mode=True
        )
        seen_reads: set[tuple[str, str]] = set()

        def _execute_delegation_worker(
            *,
            delegation_id: str,
            goal: str,
            scope_paths: list[str],
            mode: SubagentMode,
            clamped_turns: int,
        ) -> DelegationRecord:
            if arm == "arm_b":
                assert local_client is not None
                return _run_local_subagent(
                    delegation_id=delegation_id,
                    task=task,
                    coordinator_root=root,
                    verifier=verifier,
                    local_client=local_client,
                    goal=goal,
                    scope_paths=scope_paths,
                    mode=mode,
                    max_turns=clamped_turns,
                    deadline=deadline,
                    local_max_retries=config.local_max_retries,
                    reasoning_effort=config.local_subagent_reasoning_effort,
                )
            return _run_frontier_subagent(
                delegation_id=delegation_id,
                task_id=entry.task_id,
                arm=arm,
                task=task,
                coordinator_root=root,
                verifier=verifier,
                openai_client=frontier_client,
                goal=goal,
                scope_paths=scope_paths,
                mode=mode,
                max_turns=clamped_turns,
                deadline=deadline,
                max_output_tokens=config.subagent_max_output_tokens,
                reasoning_effort=config.control_subagent_reasoning_effort,
            )

        def _commit_delegation_record(rec: DelegationRecord) -> str:
            if rec.subagent_backend == "local_ergotamine":
                local_sub_usage.input_tokens += rec.input_tokens
                local_sub_usage.output_tokens += rec.output_tokens
                local_sub_usage.api_calls += rec.api_calls
                local_sub_usage.retries += rec.retries
                local_sub_usage.runtime_seconds += rec.duration_seconds
                if rec.decode_tok_s and rec.decode_tok_s > 0 and rec.output_tokens > 0:
                    local_sub_usage.decode_tokens_for_tps += rec.output_tokens
                    local_sub_usage.decode_seconds_for_tps += rec.output_tokens / rec.decode_tok_s
            else:
                frontier_sub_usage.input_tokens += rec.input_tokens
                frontier_sub_usage.cache_read_input_tokens += rec.cache_read_input_tokens
                frontier_sub_usage.cache_write_input_tokens += rec.cache_write_input_tokens
                frontier_sub_usage.output_tokens += rec.output_tokens
                frontier_sub_usage.reasoning_tokens += rec.reasoning_tokens
                frontier_sub_usage.total_input_tokens += rec.total_input_tokens
                frontier_sub_usage.api_calls += rec.api_calls
                frontier_sub_usage.retries += rec.retries
                frontier_sub_usage.cost_usd += rec.cost_usd
                frontier_sub_usage.api_time_seconds += rec.duration_seconds

            delegations.append(rec)
            delegation_by_id[rec.delegation_id] = rec
            payload: dict[str, Any] = {
                "delegation_id": rec.delegation_id,
                "mode": rec.mode,
                "stop_reason": rec.stop_reason,
                "turns": rec.turns,
                "duration_seconds": round(rec.duration_seconds, 2),
                "summary": rec.summary[:3000],
            }
            if rec.error:
                payload["error"] = rec.error
            if rec.mode == "propose_patch":
                payload["files_changed"] = rec.files_changed
                payload["subagent_test_passed"] = rec.subagent_test_passed
                payload["patch"] = rec.patch[:5000]
                if len(rec.patch) > 5000:
                    payload["patch_truncated"] = True
            return json.dumps(payload, ensure_ascii=False)[:OUTPUT_LIMIT]

        def delegate_subagent(
            goal: str,
            scope_paths: list[str] | None = None,
            mode: SubagentMode = "read_only",
            max_turns: int = 12,
        ) -> str:
            """Delegate a scoped read-only investigation or patch draft to the coding subagent."""
            if mode not in {"read_only", "propose_patch"}:
                raise ValueError("mode must be 'read_only' or 'propose_patch'")
            clamped_turns = max(1, min(int(max_turns), config.subagent_max_turns_cap))
            paths = list(scope_paths or ())
            delegation_id = f"d{len(delegations) + 1}"
            rec = _execute_delegation_worker(
                delegation_id=delegation_id,
                goal=goal,
                scope_paths=paths,
                mode=mode,
                clamped_turns=clamped_turns,
            )
            return _commit_delegation_record(rec)

        def apply_subagent_patch(delegation_id: str) -> str:
            """Apply a previously proposed subagent patch cleanly to the live workspace."""
            rec = delegation_by_id.get(delegation_id)
            if rec is None:
                raise ValueError(f"Unknown delegation_id: {delegation_id!r}")
            try:
                msg = _apply_patch_to_live_workspace(work, rec)
            except PatchApplyError as exc:
                raise ValueError(f"Could not apply patch from {delegation_id}: {exc}") from exc
            seen_reads.clear()
            return msg

        functions: list[Callable[..., Any]] = [
            work.list_files,
            work.read_file,
            work.search_code,
            work.write_file,
            work.edit_file,
            work.run_tests,
            work.finish,
        ]
        if allow_delegation:
            functions.extend([delegate_subagent, apply_subagent_patch])
        adapters, param_names, tool_specs = _tool_specs_for_functions(functions)

        # GPT-6.2 prompt caching: place system prompt in initial `developer` message, append-only.
        input_items: list[dict[str, Any]] = [
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": entry.prompt},
        ]
        cache_key = f"ergo-paired:{entry.task_id}:{arm}:coord"

        try:
            for _ in range(config.max_turns):
                if time.monotonic() >= deadline:
                    timed_out = True
                    stop_reason = "wall_time_limit"
                    break
                if coord_usage.output_tokens >= config.max_frontier_output_tokens:
                    stop_reason = "frontier_token_cap"
                    break

                response = frontier_client.respond(
                    input_items,
                    tools=tool_specs,
                    max_output_tokens=config.coordinator_max_output_tokens,
                    reasoning_effort=config.coordinator_reasoning_effort,
                    prompt_cache_key=cache_key,
                    ledger_metadata={
                        "task_id": entry.task_id,
                        "arm": arm,
                        "role": "coordinator",
                    },
                )
                turns += 1
                coord_usage.add_openai(
                    response.usage,
                    cost_usd=response.cost_usd,
                    latency_ms=response.latency_ms,
                    retries=response.retries,
                )
                input_items.extend(response.raw_output_items)
                calls = [b["toolUse"] for b in response.message["content"] if "toolUse" in b]
                events.append(
                    {
                        "type": "coordinator_turn",
                        "turn": turns,
                        "response_id": response.response_id,
                        "stop_reason": response.stop_reason,
                        "usage": response.usage.model_dump(),
                        "raw_usage": response.raw_usage,
                        "cost_usd": format(response.cost_usd, "f"),
                        "latency_ms": response.latency_ms,
                        "retries": response.retries,
                        "output_items": strip_encrypted_reasoning(response.raw_output_items),
                    }
                )
                if not calls:
                    stop_reason = response.stop_reason
                    break

                tool_event_results = []
                all_delegations = (
                    allow_delegation
                    and config.max_parallel_delegations > 1
                    and len(calls) > 1
                    and all(
                        isinstance(c, dict)
                        and c.get("name") == "delegate_subagent"
                        and isinstance(c.get("input"), dict)
                        for c in calls
                    )
                )
                if all_delegations:
                    parsed_slots: list[tuple[dict[str, Any], _DelegationArgs | None, str | None, str | None]] = []
                    next_id = len(delegations) + 1
                    for call in calls:
                        try:
                            args = _DelegationArgs.model_validate(call["input"])
                            did = f"d{next_id}"
                            next_id += 1
                            parsed_slots.append((call, args, did, None))
                        except ValidationError:
                            allowed = ", ".join(param_names.get("delegate_subagent", ()))
                            parsed_slots.append(
                                (
                                    call,
                                    None,
                                    None,
                                    f"Invalid tool arguments for delegate_subagent; allowed: {allowed}",
                                )
                            )
                    workers = min(
                        max(1, sum(1 for _, a, _, _ in parsed_slots if a is not None)),
                        config.max_parallel_delegations,
                    )
                    futures: dict[int, Any] = {}
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for idx, (_, args, did, _) in enumerate(parsed_slots):
                            if args is not None and did is not None:
                                futures[idx] = pool.submit(
                                    _execute_delegation_worker,
                                    delegation_id=did,
                                    goal=args.goal,
                                    scope_paths=list(args.scope_paths or ()),
                                    mode=args.mode,
                                    clamped_turns=max(1, min(args.max_turns, config.subagent_max_turns_cap)),
                                )
                        for idx, (call, _, _, err_text) in enumerate(parsed_slots):
                            status = "success"
                            if err_text is not None:
                                output = err_text
                                status = "error"
                                malformed += 1
                            else:
                                rec = futures[idx].result()
                                output = _commit_delegation_record(rec)
                            errors += status == "error"
                            call_id = call.get("toolUseId", "")
                            input_items.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": output or "(empty)",
                                }
                            )
                            tool_event_results.append(
                                {
                                    "call_id": call_id,
                                    "name": "delegate_subagent",
                                    "status": status,
                                    "output_preview": (output or "")[:1000],
                                }
                            )
                    events.append({"type": "tool_results", "turn": turns, "results": tool_event_results})
                    if malformed >= config.max_malformed_calls:
                        stop_reason = "malformed_tool_calls"
                        break
                    continue

                for call in calls:
                    status = "success"
                    try:
                        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                            raise TypeError("Malformed tool call")
                        if call["name"] not in adapters or not isinstance(call.get("input"), dict):
                            raise TypeError("Unknown tool or malformed arguments")
                        sig = (call["name"], json.dumps(call["input"], sort_keys=True))
                        if call["name"] in {"read_file", "search_code", "list_files"} and sig in seen_reads:
                            output = (
                                "Duplicate read skipped (identical result is already in context). "
                                "Use what you already found to make progress."
                            )
                        else:
                            output = adapters[call["name"]].validate_python(call["input"], strict=True)
                        if call["name"] in {"read_file", "search_code", "list_files"}:
                            seen_reads.add(sig)
                        elif call["name"] in {"write_file", "edit_file"}:
                            seen_reads.clear()
                            edited_path = str(call["input"].get("path") or "")
                            if delegations and edited_path:
                                coordinator_edited_after_delegation.add(edited_path)
                    except BudgetExceededError:
                        raise
                    except (ValidationError, TypeError) as exc:
                        if isinstance(exc, ValidationError):
                            allowed = ", ".join(param_names.get(call["name"], ()))
                            output = f"Invalid tool arguments for {call['name']}; allowed: {allowed}"
                        else:
                            output = str(exc)
                        malformed += 1
                        status = "error"
                    except (ValueError, OSError) as exc:
                        output = exc.strerror if isinstance(exc, OSError) else str(exc)
                        status = "error"

                    errors += status == "error"
                    call_id = call.get("toolUseId", "") if isinstance(call, dict) else ""
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": output or "(empty)",
                        }
                    )
                    tool_event_results.append(
                        {
                            "call_id": call_id,
                            "name": call.get("name") if isinstance(call, dict) else "",
                            "status": status,
                            "output_preview": (output or "")[:1000],
                        }
                    )
                    if work.finished or malformed >= config.max_malformed_calls:
                        break
                events.append({"type": "tool_results", "turn": turns, "results": tool_event_results})
                if work.finished:
                    stop_reason = "finish"
                    break
                if malformed >= config.max_malformed_calls:
                    stop_reason = "malformed_tool_calls"
                    break
        except BudgetExceededError as exc:
            budget_hit = True
            stop_reason = "budget_exceeded"
            infra_error = str(exc)
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            stop_reason = "infra_error"
            infra_error = str(exc)[:500]

        # Rework accounting for delegated patches:
        # Count as reworked if a propose_patch call produced no patch, its patch was rejected,
        # or its applied files were subsequently edited by the coordinator.
        for rec in delegations:
            if rec.mode == "propose_patch" and (
                not rec.patch.strip()
                or not rec.applied_by_coordinator
                or bool(set(rec.files_changed) & coordinator_edited_after_delegation)
            ):
                rec.reworked_by_coordinator = True

        final_patch = work.patch()
        final_verification = work.verification
        if final_verification is None and not budget_hit and infra_error is None:
            final_verification = verifier(task, final_patch)

    wall_time = time.monotonic() - started
    if budget_hit:
        category: OutcomeCategory = "budget_exceeded"
        passed = False
    elif infra_error is not None:
        category = "infra_error"
        passed = False
    elif final_verification is not None and final_verification.passed:
        category = "passed"
        passed = True
    elif timed_out:
        category = "timeout"
        passed = False
    elif final_verification is not None:
        category = final_verification.category
        passed = final_verification.passed
    else:
        category = "infra_error"
        passed = False

    outcome = ArmRunOutcome(
        task_id=entry.task_id,
        language=task.language,
        difficulty=entry.difficulty,
        context_bucket=entry.context_bucket,
        arm=arm,
        arm_order_index=arm_order_index,
        coordinator_model=frontier_client.config.model_id,
        coordinator_reasoning_effort=config.coordinator_reasoning_effort,
        subagent_model=subagent_model,
        passed=passed,
        category=category,
        stop_reason=stop_reason,
        infra_error=infra_error,
        timed_out=timed_out,
        wall_time_seconds=wall_time,
        coordinator_turns=turns,
        coordinator_tool_errors=errors,
        coordinator_usage=coord_usage,
        frontier_subagent_usage=frontier_sub_usage,
        local_ergotamine_usage=local_sub_usage,
        delegated=bool(delegations),
        delegations=delegations,
        final_patch_chars=len(final_patch),
        verification=final_verification,
    )
    trajectory = ArmTrajectoryRecord(
        task_id=entry.task_id,
        arm=arm,
        coordinator_model=frontier_client.config.model_id,
        subagent_model=subagent_model,
        system_prompt=system_prompt,
        prompt=entry.prompt,
        events=events,
        delegations=delegations,
        final_patch=final_patch,
        verification=final_verification,
        stop_reason=stop_reason,
        wall_time_seconds=wall_time,
    )
    return outcome, trajectory


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _summarize_arm(arm: ArmName, rows: Sequence[ArmRunOutcome]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r.passed)
    cats = Counter(r.category for r in rows)
    walls = [r.wall_time_seconds for r in rows]

    coord_in = sum(r.coordinator_usage.input_tokens for r in rows)
    coord_cr = sum(r.coordinator_usage.cache_read_input_tokens for r in rows)
    coord_cw = sum(r.coordinator_usage.cache_write_input_tokens for r in rows)
    coord_out = sum(r.coordinator_usage.output_tokens for r in rows)
    coord_reason = sum(r.coordinator_usage.reasoning_tokens for r in rows)
    coord_calls = sum(r.coordinator_usage.api_calls for r in rows)
    coord_retries = sum(r.coordinator_usage.retries for r in rows)
    coord_cost = sum((r.coordinator_usage.cost_usd for r in rows), Decimal(0))

    fsub_in = sum(r.frontier_subagent_usage.input_tokens for r in rows)
    fsub_cr = sum(r.frontier_subagent_usage.cache_read_input_tokens for r in rows)
    fsub_cw = sum(r.frontier_subagent_usage.cache_write_input_tokens for r in rows)
    fsub_out = sum(r.frontier_subagent_usage.output_tokens for r in rows)
    fsub_reason = sum(r.frontier_subagent_usage.reasoning_tokens for r in rows)
    fsub_calls = sum(r.frontier_subagent_usage.api_calls for r in rows)
    fsub_retries = sum(r.frontier_subagent_usage.retries for r in rows)
    fsub_cost = sum((r.frontier_subagent_usage.cost_usd for r in rows), Decimal(0))

    total_frontier_cost = coord_cost + fsub_cost

    loc_in = sum(r.local_ergotamine_usage.input_tokens for r in rows)
    loc_out = sum(r.local_ergotamine_usage.output_tokens for r in rows)
    loc_calls = sum(r.local_ergotamine_usage.api_calls for r in rows)
    loc_retries = sum(r.local_ergotamine_usage.retries for r in rows)
    loc_runtime = sum(r.local_ergotamine_usage.runtime_seconds for r in rows)
    loc_tps_toks = sum(r.local_ergotamine_usage.decode_tokens_for_tps for r in rows)
    loc_tps_secs = sum(r.local_ergotamine_usage.decode_seconds_for_tps for r in rows)

    all_dels = [d for r in rows for d in r.delegations]
    patch_dels = [d for d in all_dels if d.mode == "propose_patch"]
    nonempty_patch_dels = [d for d in patch_dels if d.patch_chars > 0]
    applied_dels = [d for d in patch_dels if d.applied_by_coordinator]
    reworked_dels = [d for d in patch_dels if d.reworked_by_coordinator]
    clean_applied_dels = [
        d for d in patch_dels if d.applied_by_coordinator and not d.reworked_by_coordinator
    ]
    tasks_delegated = sum(1 for r in rows if r.delegated)

    by_language: dict[str, dict[str, Any]] = {}
    for lang in ("python", "rust", "swift"):
        lrows = [r for r in rows if r.language == lang]
        if not lrows:
            continue
        lpass = sum(1 for r in lrows if r.passed)
        lcost = sum((r.total_frontier_cost_usd for r in lrows), Decimal(0))
        lwalls = [r.wall_time_seconds for r in lrows]
        by_language[lang] = {
            "tasks": len(lrows),
            "passed": lpass,
            "pass_rate_pct": round(100.0 * lpass / len(lrows), 1),
            "frontier_cost_usd": format(lcost, "f"),
            "median_wall_seconds": round(_quantile(lwalls, 0.5), 2),
        }

    return {
        "arm": arm,
        "label": ARM_LABELS[arm],
        "tasks_attempted": n,
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, n), 1),
        "by_language": by_language,
        "categories": {
            c: cats[c]
            for c in ("passed", "test_failed", "patch_failed", "timeout", "infra_error", "budget_exceeded")
        },
        "wall_time_seconds": {
            "median": round(_quantile(walls, 0.5), 2),
            "p90": round(_quantile(walls, 0.9), 2),
            "mean": round(mean(walls), 2) if walls else 0.0,
            "total": round(sum(walls), 2),
        },
        "frontier_usage": {
            "total_input_tokens": coord_in + coord_cr + coord_cw + fsub_in + fsub_cr + fsub_cw,
            "uncached_input_tokens": coord_in + fsub_in,
            "cache_read_input_tokens": coord_cr + fsub_cr,
            "cache_write_input_tokens": coord_cw + fsub_cw,
            "output_tokens": coord_out + fsub_out,
            "reasoning_tokens": coord_reason + fsub_reason,
            "api_calls": coord_calls + fsub_calls,
            "retries": coord_retries + fsub_retries,
            "total_cost_usd": format(total_frontier_cost, "f"),
            "mean_cost_per_task_usd": format(total_frontier_cost / max(1, n), ".6f"),
            "coordinator_cost_usd": format(coord_cost, "f"),
            "frontier_subagent_cost_usd": format(fsub_cost, "f"),
        },
        "local_ergotamine_usage": {
            "input_tokens": loc_in,
            "output_tokens": loc_out,
            "api_calls": loc_calls,
            "retries": loc_retries,
            "runtime_seconds": round(loc_runtime, 2),
            "mean_decode_tok_s": round(loc_tps_toks / loc_tps_secs, 2) if loc_tps_secs > 0 else None,
            "cost_usd": "0",
        },
        "delegation": {
            "tasks_delegated": tasks_delegated,
            "delegation_rate_pct": round(100.0 * tasks_delegated / max(1, n), 1),
            "total_delegations": len(all_dels),
            "read_only_calls": sum(1 for d in all_dels if d.mode == "read_only"),
            "propose_patch_calls": len(patch_dels),
            "nonempty_patches": len(nonempty_patch_dels),
            "empty_patch_delegations": len(patch_dels) - len(nonempty_patch_dels),
            "patch_delivery_rate_pct": (
                round(100.0 * len(nonempty_patch_dels) / len(patch_dels), 1)
                if patch_dels
                else None
            ),
            "patches_applied": len(applied_dels),
            "patch_apply_rate_pct": (
                round(100.0 * len(applied_dels) / len(patch_dels), 1) if patch_dels else None
            ),
            "applied_clean_no_rework": len(clean_applied_dels),
            "clean_apply_rate_pct": (
                round(100.0 * len(clean_applied_dels) / len(patch_dels), 1) if patch_dels else None
            ),
            "reworked_patch_delegations": len(reworked_dels),
            "rework_rate_pct": (
                round(100.0 * len(reworked_dels) / len(patch_dels), 1) if patch_dels else None
            ),
        },
    }


def compare_arm_pair(
    base_arm: ArmName,
    cand_arm: ArmName,
    outcomes_by_arm: dict[ArmName, dict[str, ArmRunOutcome]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired accuracy, cost, token, and wall-time comparison between two arms."""
    base_map = outcomes_by_arm.get(base_arm, {})
    cand_map = outcomes_by_arm.get(cand_arm, {})
    shared = sorted(set(base_map) & set(cand_map))
    if not shared:
        return {"shared_tasks": 0}

    base_vec = [int(base_map[t].passed) for t in shared]
    cand_vec = [int(cand_map[t].passed) for t in shared]

    both = [t for t, a, b in zip(shared, base_vec, cand_vec, strict=True) if a == 1 and b == 1]
    only_a = [t for t, a, b in zip(shared, base_vec, cand_vec, strict=True) if a == 1 and b == 0]
    only_b = [t for t, a, b in zip(shared, base_vec, cand_vec, strict=True) if a == 0 and b == 1]
    neither = [t for t, a, b in zip(shared, base_vec, cand_vec, strict=True) if a == 0 and b == 0]

    base_pct = 100.0 * sum(base_vec) / len(shared)
    cand_pct = 100.0 * sum(cand_vec) / len(shared)
    ci_lo, ci_hi = bootstrap_delta_ci(base_vec, cand_vec, seed=seed)

    base_cost = sum((base_map[t].total_frontier_cost_usd for t in shared), Decimal(0))
    cand_cost = sum((cand_map[t].total_frontier_cost_usd for t in shared), Decimal(0))
    cost_delta = cand_cost - base_cost
    cost_delta_pct = (
        round(float(100 * cost_delta / base_cost), 1) if base_cost > 0 else None
    )

    base_med_s = _quantile([base_map[t].wall_time_seconds for t in shared], 0.5)
    cand_med_s = _quantile([cand_map[t].wall_time_seconds for t in shared], 0.5)
    base_p90_s = _quantile([base_map[t].wall_time_seconds for t in shared], 0.9)
    cand_p90_s = _quantile([cand_map[t].wall_time_seconds for t in shared], 0.9)

    return {
        "base_arm": base_arm,
        "cand_arm": cand_arm,
        "shared_tasks": len(shared),
        "base_passed": sum(base_vec),
        "base_pass_pct": round(base_pct, 1),
        "cand_passed": sum(cand_vec),
        "cand_pass_pct": round(cand_pct, 1),
        "delta_pp": round(cand_pct - base_pct, 1),
        "contingency": {
            "both": len(both),
            "only_a": len(only_a),
            "only_b": len(only_b),
            "neither": len(neither),
        },
        "only_a_ids": only_a,
        "only_b_ids": only_b,
        "mcnemar_exact_p": round(mcnemar_exact_p(len(only_b), len(only_a)), 6),
        "bootstrap_ci95_pp": [ci_lo, ci_hi],
        "frontier_cost_usd": {
            "base_total": format(base_cost, "f"),
            "cand_total": format(cand_cost, "f"),
            "delta": format(cost_delta, "f"),
            "delta_pct": cost_delta_pct,
        },
        "wall_time_seconds": {
            "base_median": round(base_med_s, 2),
            "cand_median": round(cand_med_s, 2),
            "median_delta_s": round(cand_med_s - base_med_s, 2),
            "base_p90": round(base_p90_s, 2),
            "cand_p90": round(cand_p90_s, 2),
            "p90_delta_s": round(cand_p90_s - base_p90_s, 2),
        },
    }


def summarize_paired_outcomes(
    outcomes: Sequence[ArmRunOutcome],
    *,
    suite_name: str,
    config: PairedBenchmarkConfig,
) -> dict[str, Any]:
    by_arm: dict[ArmName, dict[str, ArmRunOutcome]] = {}
    for row in outcomes:
        by_arm.setdefault(row.arm, {})[row.task_id] = row

    arm_summaries = {
        arm: _summarize_arm(arm, list(by_arm[arm].values()))
        for arm in config.arms
        if arm in by_arm
    }
    comparisons: dict[str, Any] = {}
    if "arm_a" in by_arm and "arm_b" in by_arm:
        comparisons["arm_b_vs_arm_a"] = compare_arm_pair("arm_a", "arm_b", by_arm, seed=config.seed)
    if "arm_a" in by_arm and "arm_c" in by_arm:
        comparisons["arm_c_vs_arm_a"] = compare_arm_pair("arm_a", "arm_c", by_arm, seed=config.seed)
    if "arm_c" in by_arm and "arm_b" in by_arm:
        comparisons["arm_b_vs_arm_c"] = compare_arm_pair("arm_c", "arm_b", by_arm, seed=config.seed)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "suite_name": suite_name,
        "config": config.model_dump(mode="json"),
        "arms": arm_summaries,
        "comparisons": comparisons,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# Paired Frontier Subagent Benchmark — {summary['suite_name']}",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "## Arm Summary",
        "",
        "| Arm | Pass Rate | Passed/N | Median / p90 Wall (s) | Frontier USD | Frontier In / CacheRead / Out (Reason) | Frontier Calls (Retries) | Local Ergotamine In / Out (Calls, Time, tok/s) | Delegated Tasks (Delivered / Applied / Rework) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_key, data in summary.get("arms", {}).items():
        fu = data["frontier_usage"]
        lu = data["local_ergotamine_usage"]
        dl = data["delegation"]
        wt = data["wall_time_seconds"]
        tps_str = f"{lu['mean_decode_tok_s']:.1f}" if lu["mean_decode_tok_s"] is not None else "—"
        if dl["propose_patch_calls"]:
            del_str = (
                f"{dl['tasks_delegated']}/{data['tasks_attempted']} "
                f"({dl['nonempty_patches']}/{dl['propose_patch_calls']} deliv, "
                f"{dl['patches_applied']}/{dl['propose_patch_calls']} appl, "
                f"{dl['rework_rate_pct']:.1f}% rework)"
            )
        else:
            del_str = f"{dl['tasks_delegated']}/{data['tasks_attempted']} (—)"
        lines.append(
            f"| **{arm_key}** ({data['label']}) "
            f"| {data['pass_rate_pct']:.1f}% "
            f"| {data['passed']}/{data['tasks_attempted']} "
            f"| {wt['median']:.1f}s / {wt['p90']:.1f}s "
            f"| ${Decimal(fu['total_cost_usd']):.4f} "
            f"| {fu['uncached_input_tokens']:,} / {fu['cache_read_input_tokens']:,} / {fu['output_tokens']:,} ({fu['reasoning_tokens']:,}) "
            f"| {fu['api_calls']} ({fu['retries']}) "
            f"| {lu['input_tokens']:,} / {lu['output_tokens']:,} ({lu['api_calls']}, {lu['runtime_seconds']:.1f}s, {tps_str}) "
            f"| {del_str} |"
        )

    langs_present = sorted(
        {lang for data in summary.get("arms", {}).values() for lang in data.get("by_language", {})}
    )
    if langs_present:
        lines.extend(["", "## By Language", ""])
        lines.append("| Language | Arm | Pass Rate | Passed/N | Frontier USD | Median Wall (s) |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for lang in langs_present:
            for arm_key, data in summary.get("arms", {}).items():
                ld = data.get("by_language", {}).get(lang)
                if not ld:
                    continue
                lines.append(
                    f"| {lang} | {arm_key} | {ld['pass_rate_pct']:.1f}% "
                    f"| {ld['passed']}/{ld['tasks']} | ${Decimal(ld['frontier_cost_usd']):.4f} "
                    f"| {ld['median_wall_seconds']:.1f}s |"
                )

    if summary.get("comparisons"):
        lines.extend(["", "## Paired Comparisons", ""])
        for comp_name, comp in summary["comparisons"].items():
            if not comp.get("shared_tasks"):
                continue
            c = comp["contingency"]
            fc = comp["frontier_cost_usd"]
            wt = comp["wall_time_seconds"]
            lines.extend(
                [
                    f"### `{comp_name}` ({comp['shared_tasks']} paired tasks)",
                    (
                        f"- **Accuracy:** {comp['base_pass_pct']:.1f}% → {comp['cand_pass_pct']:.1f}% "
                        f"(**{comp['delta_pp']:+.1f} pp**), contingency `(both={c['both']}, only_A={c['only_a']}, "
                        f"only_B={c['only_b']}, neither={c['neither']})`, exact two-sided McNemar `p = {comp['mcnemar_exact_p']:.6f}`, "
                        f"95% bootstrap CI `{comp['bootstrap_ci95_pp']}` pp."
                    ),
                    (
                        f"- **Frontier USD:** `${Decimal(fc['base_total']):.4f}` → `${Decimal(fc['cand_total']):.4f}` "
                        f"(`{Decimal(fc['delta']):+.4f}` USD, `{fc['delta_pct']}%`)."
                    ),
                    (
                        f"- **End-to-End Wall Time:** median `{wt['base_median']:.1f}s` → `{wt['cand_median']:.1f}s` "
                        f"(`{wt['median_delta_s']:+.1f}s`), p90 `{wt['base_p90']:.1f}s` → `{wt['cand_p90']:.1f}s` "
                        f"(`{wt['p90_delta_s']:+.1f}s`)."
                    ),
                    "",
                ]
            )

    lines.extend(["## Failure & Infrastructure Breakdown", ""])
    lines.append("| Arm | passed | test_failed | patch_failed | timeout | infra_error | budget_exceeded |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm_key, data in summary.get("arms", {}).items():
        cats = data["categories"]
        lines.append(
            f"| {arm_key} | {cats['passed']} | {cats['test_failed']} | {cats['patch_failed']} "
            f"| {cats['timeout']} | {cats['infra_error']} | {cats['budget_exceeded']} |"
        )
    lines.append("")
    return "\n".join(lines)


@dataclass
class PairedRunOutputs:
    summary: dict[str, Any]
    summary_json_path: Path
    report_md_path: Path
    outcomes_path: Path
    trajectories_path: Path


def _load_existing_outcomes(path: Path, *, resume: bool) -> dict[tuple[str, ArmName], ArmRunOutcome]:
    if not path.exists():
        return {}
    if not resume:
        path.unlink()
        return {}
    loaded: dict[tuple[str, ArmName], ArmRunOutcome] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = ArmRunOutcome.model_validate_json(line)
        loaded[(row.task_id, row.arm)] = row
    return loaded


def run_paired_suite(
    manifest: EvalSuiteManifest,
    *,
    output_dir: Path,
    config: PairedBenchmarkConfig,
    frontier_client: OpenAIResponsesClient,
    local_client: LocalMLXClient | None = None,
    verifier: Verifier | None = None,
    resume: bool = True,
) -> PairedRunOutputs:
    """Run all tasks across the configured arms in balanced order with crash-safe resumption."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".paired.lock"
    outcomes_path = output_dir / "arm_outcomes.jsonl"
    trajectories_path = output_dir / "trajectories.jsonl"
    summary_json_path = output_dir / "summary.json"
    report_md_path = output_dir / "report.md"

    with lock_path.open("a", encoding="utf-8") as lock_file:
        flock(lock_file, LOCK_EX)
        existing = _load_existing_outcomes(outcomes_path, resume=resume)
        if not resume and trajectories_path.exists():
            trajectories_path.unlink()

        total_runs = len(manifest.entries) * len(config.arms)

        def _flush_reports() -> dict[str, Any]:
            ordered_outcomes: list[ArmRunOutcome] = []
            for ent in manifest.entries:
                for a in config.arms:
                    if (ent.task_id, a) in existing:
                        ordered_outcomes.append(existing[(ent.task_id, a)])
            snap = summarize_paired_outcomes(
                ordered_outcomes, suite_name=manifest.name, config=config
            )
            tmp_j = summary_json_path.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(summary_json_path)
            tmp_m = report_md_path.with_suffix(".md.tmp")
            tmp_m.write_text(render_markdown_report(snap), encoding="utf-8")
            tmp_m.replace(report_md_path)
            return snap

        for task_index, entry in enumerate(manifest.entries):
            order = balanced_arm_order(config.arms, task_index, seed=config.seed)
            task_ran_any = False
            for pos, arm in enumerate(order):
                key = (entry.task_id, arm)
                if key in existing:
                    continue
                outcome, trace = run_single_arm(
                    entry,
                    arm=arm,
                    arm_order_index=pos,
                    config=config,
                    frontier_client=frontier_client,
                    local_client=local_client,
                    verifier=verifier,
                )
                with outcomes_path.open("a", encoding="utf-8") as out_stream:
                    out_stream.write(outcome.model_dump_json() + "\n")
                    out_stream.flush()
                with trajectories_path.open("a", encoding="utf-8") as tr_stream:
                    tr_stream.write(trace.model_dump_json() + "\n")
                    tr_stream.flush()
                existing[key] = outcome
                task_ran_any = True
                print(
                    f"[{len(existing)}/{total_runs}] {entry.task.language:6s} ..{entry.task_id[-8:]} "
                    f"| {arm} | {'PASS' if outcome.passed else outcome.category.upper():11s} "
                    f"| {outcome.wall_time_seconds:5.1f}s | ${outcome.total_frontier_cost_usd:.4f} "
                    f"| dels={len(outcome.delegations)} | ledger=${frontier_client.ledger.total_usd():.4f}",
                    flush=True,
                )
                if outcome.category == "budget_exceeded":
                    break
            else:
                if task_ran_any:
                    _flush_reports()
                continue
            # Stop scheduling further tasks once the hard budget cap is reached.
            break

        summary = _flush_reports()

    return PairedRunOutputs(
        summary=summary,
        summary_json_path=summary_json_path,
        report_md_path=report_md_path,
        outcomes_path=outcomes_path,
        trajectories_path=trajectories_path,
    )
