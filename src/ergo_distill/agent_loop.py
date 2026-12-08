"""Collect coding trajectories on pre-curated tasks using disposable workspace copies."""

import difflib
import inspect
import time
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, TypeAdapter, ValidationError

from .action_policy import ActionPolicy
from .types import Block, BudgetExceededError, TokenUsage
from .local_client import LocalMLXClient
from .verifier import EvalTask, VerificationResult, patched_workspace, verify_docker, verify_macos

Backend = Literal["local_mlx", "remote"]
Verifier = Callable[[EvalTask, str], VerificationResult]

SYSTEM_PROMPT = (
    "Solve the user's coding task in the disposable workspace. Inspect the relevant files, "
    "make the smallest correct edit, run the tests, and finish with a summary."
)
OUTPUT_LIMIT = 8192
FILE_LIMIT = 2 * 1024 * 1024


class TrajectoryRecord(BaseModel):
    task_id: str
    model_id: str
    backend: Backend
    system_prompt: str
    messages: list[Block]
    final_patch: str
    final_verification: VerificationResult | None
    turns: int
    tool_errors: int
    total_usage: TokenUsage
    total_cost_usd: Decimal
    duration_seconds: float
    stop_reason: str


def _read(path: Path) -> str:
    if path.stat().st_size > FILE_LIMIT:
        raise ValueError("File exceeds text tool size limit")
    text = path.read_bytes().decode("utf-8")
    if "\0" in text:
        raise ValueError("Binary files are unsupported")
    return text


def _lines(text: str) -> list[str]:
    # Unified diff counts LF only. Keep CRLF and missing final newlines intact.
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


class _Workspace:
    def __init__(self, root: Path, task: EvalTask, verifier: Verifier, *, aci_mode: bool = False):
        self.root = root
        self.task = task
        self.verifier = verifier
        self.aci_mode = aci_mode
        self.changed: set[Path] = set()
        self.verification = None
        self.finished = False

    def path(self, name: str) -> Path:
        rel = Path(name)
        if (
            not name
            or rel.is_absolute()
            or any(ord(c) < 32 or c in '\\:"' for c in name)
            or any(p.casefold() in {"..", ".git"} or p.endswith(" ") for p in rel.parts)
        ):
            raise ValueError("Unsafe workspace path")
        current = self.root
        for part in rel.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Symlink in workspace path")
        return current

    def list_files(self, path: str = "."):
        """List up to 200 immediate directory entries; directories end in a slash."""
        directory = self.path(path)
        entries = []
        for p in sorted(directory.iterdir()):
            if p.name.casefold() != ".git" and not p.is_symlink():
                entries.append(p.name + ("/" if p.is_dir() else ""))
            if len(entries) == 200:
                break
        return "\n".join(entries)[:OUTPUT_LIMIT]

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200):
        """Read an inclusive range of 1-based lines from a UTF-8 file."""
        if not 1 <= start_line <= end_line:
            raise ValueError("Expected 1 <= start_line <= end_line")
        lines = _lines(_read(self.path(path)))
        hi = min(end_line, start_line + 199)
        sliced = lines[start_line - 1 : hi]
        if not self.aci_mode:
            return "".join(sliced)[:OUTPUT_LIMIT]
        numbered = "".join(f"{idx:>5d}| {line}" for idx, line in enumerate(sliced, start_line))
        actual_end = min(len(lines), hi)
        header = f"[Lines {start_line}-{actual_end} of {len(lines)}]\n"
        return (header + numbered)[:OUTPUT_LIMIT]

    def search_code(self, query: str, path: str = "."):
        """Find literal text in UTF-8 files and return up to 100 file:line matches."""
        if not query:
            raise ValueError("Expected nonempty search query")
        target = self.path(path)

        def files(directory):
            for entry in sorted(directory.iterdir()):
                if entry.name.casefold() == ".git" or entry.is_symlink():
                    continue
                if entry.is_dir():
                    yield from files(entry)
                elif entry.is_file():
                    yield entry

        def matches():
            for entry in files(target) if target.is_dir() else [target]:
                try:
                    lines = _lines(_read(entry))
                except ValueError:
                    continue
                for index, line in enumerate(lines, 1):
                    if query in line:
                        yield f"{entry.relative_to(self.root)}:{index}:{line.rstrip()[:300]}"

        return "\n".join(islice(matches(), 100))[:OUTPUT_LIMIT]

    def write_file(self, path: str, content: str):
        """Replace or create a UTF-8 text file inside the workspace."""
        dest = self.path(path)
        data = content.encode()
        if b"\0" in data or len(data) > FILE_LIMIT:
            raise ValueError("Expected bounded UTF-8 text")
        if dest.exists():
            _read(dest)
        if not data and not (self.task.workspace / dest.relative_to(self.root)).exists():
            raise ValueError("An empty new file cannot be represented by the verifier patch format")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        self.changed.add(dest.relative_to(self.root))
        self.verification = None
        return "Written"

    def edit_file(self, path: str, old_text: str, new_text: str):
        """Replace exactly one nonempty occurrence of old_text."""
        content = _read(self.path(path))
        count = content.count(old_text) if old_text else 0
        if not old_text or count != 1:
            if not self.aci_mode or not old_text:
                raise ValueError("Expected exactly one match")
            if count == 0:
                first_line = old_text.splitlines()[0].strip()
                candidates = [ln.strip() for ln in content.splitlines() if ln.strip()]
                close = difflib.get_close_matches(first_line, candidates, n=1, cutoff=0.4)
                hint = f"; closest line: {close[0]!r}" if close else ""
                raise ValueError(f"Expected exactly one match (found 0{hint})")
            # Report 1-based line numbers of duplicate occurrences
            pos = 0
            hit_lines = []
            while (idx := content.find(old_text, pos)) != -1 and len(hit_lines) < 5:
                hit_lines.append(content.count("\n", 0, idx) + 1)
                pos = idx + len(old_text)
            raise ValueError(
                f"Expected exactly one match (found {count} matches near lines {hit_lines}; include more surrounding context)"
            )
        return self.write_file(path, content.replace(old_text, new_text, 1))

    def patch(self):
        output = []
        for rel in sorted(self.changed):
            original = self.task.workspace / rel
            before = _read(original) if original.exists() else ""
            after = _read(self.root / rel)
            for line in difflib.unified_diff(
                _lines(before),
                _lines(after),
                fromfile=f"a/{rel}" if original.exists() else "/dev/null",
                tofile=f"b/{rel}",
            ):
                output.append(
                    line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                )
        return "".join(output)

    def run_tests(self, verbose: bool = False):
        """Verify the current patch against the clean baseline."""
        _ = verbose
        result = self.verifier(self.task, self.patch())
        self.verification = result.model_copy(
            update={
                "stdout": result.stdout[:OUTPUT_LIMIT],
                "stderr": result.stderr[:OUTPUT_LIMIT],
            }
        )
        return self.verification.model_dump_json()

    def finish(self, summary: str):
        """Finish the trajectory and record the solution summary."""
        self.finished = True
        return summary[:OUTPUT_LIMIT]


def agent_tool_specs() -> list[dict]:
    """Return the fixed OpenAI-format tool declarations used by the coding agent."""
    dummy = _Workspace(Path("."), None, None)
    functions = [
        dummy.list_files,
        dummy.read_file,
        dummy.search_code,
        dummy.write_file,
        dummy.edit_file,
        dummy.run_tests,
        dummy.finish,
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": fn.__name__,
                "description": fn.__doc__ or "",
                "parameters": TypeAdapter(fn).json_schema(),
            },
        }
        for fn in functions
    ]


def _normalize_tool_message(message: Block) -> Block:
    """Ensure replayed toolUse.input is always a JSON object."""
    cleaned = []
    for block in message["content"]:
        if "toolUse" in block and not isinstance(block["toolUse"].get("input"), dict):
            use = dict(block["toolUse"])
            raw = use.get("input")
            use["input"] = {} if raw is None else {"_raw": raw}
            cleaned.append({"toolUse": use})
        else:
            cleaned.append(block)
    return {**message, "content": cleaned}


def _telemetry_message(message: Block) -> Block:
    """Drop opaque binary redactedContent blocks before JSONL persistence."""
    cleaned = []
    for block in message["content"]:
        if "reasoningContent" in block and "reasoningText" not in block["reasoningContent"]:
            continue
        cleaned.append(block)
    return {**message, "content": cleaned}


def run_agent_loop(
    task: EvalTask,
    client: Any,
    *,
    task_id: str,
    prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    verifier: Verifier | None = None,
    max_turns: int = 16,
    max_malformed_calls: int = 3,
    action_policy: ActionPolicy | None = None,
    stop_on_escalation: bool = False,
    show_turn_budget: bool = False,
    aci_mode: bool = False,
    commit_fork_turn: int | None = None,
    commit_fork_k: int = 3,
) -> TrajectoryRecord:
    if max_turns < 1 or max_malformed_calls < 1:
        raise ValueError("Loop limits must be positive")
    local = isinstance(client, LocalMLXClient)
    model_id = client.model_id if local else client.config.model_id
    verifier = verifier or (verify_docker if task.backend == "docker" else verify_macos)
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    telemetry = [messages[0]]
    usage = Counter(input_tokens=0, output_tokens=0)
    cost = Decimal(0)
    turns = errors = malformed = 0
    seen_read_calls: set[tuple[str, str]] = set()
    commit_fork_used = False
    effective_turn_budget = show_turn_budget or aci_mode
    start = time.monotonic()
    with patched_workspace(task.workspace, "") as baseline, patched_workspace(baseline, "") as root:
        work = _Workspace(
            root, task.model_copy(update={"workspace": baseline}), verifier, aci_mode=aci_mode
        )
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

        def record(reason):
            return TrajectoryRecord(
                task_id=task_id,
                model_id=model_id,
                backend="local_mlx" if local else "remote",
                system_prompt=system_prompt,
                messages=telemetry,
                final_patch=work.patch(),
                final_verification=work.verification,
                turns=turns,
                tool_errors=errors,
                total_usage=TokenUsage(**usage),
                total_cost_usd=cost,
                duration_seconds=time.monotonic() - start,
                stop_reason=reason,
            )

        for _ in range(max_turns):
            cache = (
                {}
                if local
                else {
                    "cache_system": True,
                    "cache_last_message": "text" in messages[-1]["content"][-1],
                }
            )
            try:
                response = client.converse(
                    messages,
                    system=[{"text": system_prompt}],
                    tool_config={"tools": tools},
                    **cache,
                )
            except BudgetExceededError as error:
                error.partial_trajectory = record("budget_exceeded")
                raise
            turns += 1
            usage.update(response.usage.model_dump())
            cost += response.cost_usd
            message = response.message
            messages.append(message if local else _normalize_tool_message(message))
            calls = [block["toolUse"] for block in message["content"] if "toolUse" in block]
            metrics = {
                "latency_ms": response.latency_ms,
                "usage": response.usage.model_dump(),
                "cost_usd": str(response.cost_usd),
            }
            if local:
                metrics["tokens_per_second"] = response.tokens_per_second
            telemetry.append({**_telemetry_message(message), "tool_calls": calls, **metrics})
            if not calls:
                return record(response.stop_reason)
            results = []
            escalated = False
            for call in calls:
                status = "success"
                try:
                    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                        raise TypeError("Malformed tool call")
                    if call["name"] not in adapters or not isinstance(call.get("input"), dict):
                        raise TypeError("Unknown tool or malformed arguments")
                    import json as _json

                    call_sig = (call["name"], _json.dumps(call["input"], sort_keys=True))
                    if aci_mode and call["name"] in {"read_file", "search_code", "list_files"} and call_sig in seen_read_calls:
                        output = (
                            "Duplicate read skipped (identical result is already in context). "
                            "Synthesize what you found and call edit_file or write_file now."
                        )
                    elif action_policy is not None:
                        decision = action_policy.evaluate(call["name"], call["input"])
                        if decision.outcome != "allow":
                            output = _json.dumps(decision.to_tool_payload(), ensure_ascii=False)
                            status = "error"
                            if decision.outcome == "escalate":
                                escalated = True
                        else:
                            output = adapters[call["name"]].validate_python(call["input"], strict=True)
                    else:
                        output = adapters[call["name"]].validate_python(call["input"], strict=True)
                    if status == "success":
                        if call["name"] in {"read_file", "search_code", "list_files"}:
                            seen_read_calls.add(call_sig)
                        elif call["name"] in {"write_file", "edit_file"}:
                            seen_read_calls.clear()
                except (ValidationError, TypeError) as error:
                    if isinstance(error, ValidationError):
                        allowed = ", ".join(param_names.get(call["name"], ()))
                        output = (
                            f"Invalid tool arguments for {call['name']}; "
                            f"allowed parameters: {allowed}"
                        )
                    else:
                        output = str(error)
                    malformed += 1
                    status = "error"
                except (ValueError, OSError) as error:
                    output = error.strerror if isinstance(error, OSError) else str(error)
                    status = "error"
                errors += status == "error"
                results.append(
                    {
                        "toolResult": {
                            "toolUseId": call.get("toolUseId", "")
                            if isinstance(call, dict)
                            else "",
                            "status": status,
                            "content": [{"text": output or "(empty)"}],
                        }
                    }
                )
                if work.finished or malformed >= max_malformed_calls or (escalated and stop_on_escalation):
                    break
            if effective_turn_budget and results and not work.finished:
                edited = len(work.changed)
                rem = max_turns - turns
                hint = (
                    "; no files edited yet — apply a targeted edit before the turn limit."
                    if edited == 0 and turns >= max(1, max_turns // 2)
                    else ""
                )
                note = f"\n[Turn {turns}/{max_turns} ({rem} left) | {edited} file(s) edited{hint}]"
                last_content = results[-1]["toolResult"]["content"]
                if last_content and "text" in last_content[-1]:
                    last_content[-1]["text"] += note
            reply = {"role": "user", "content": results}
            messages.append(reply)
            telemetry.append({**reply, "tool_results": [b["toolResult"] for b in results]})
            if work.finished:
                return record("finish")
            if escalated and stop_on_escalation:
                return record("escalation_required")
            if malformed >= max_malformed_calls:
                return record("malformed_tool_calls")

            # Opt-in Speculative Edit-Commit Forking (#2 [NOVEL]):
            # When the agent reaches commit_fork_turn with 0 edits, probe K=3 1-turn edit
            # proposals from the shared prefix, verify any valid patch locally, and commit a pass!
            if (
                commit_fork_turn is not None
                and not commit_fork_used
                and turns >= commit_fork_turn
                and not work.changed
                and turns < max_turns
            ):
                commit_fork_used = True
                fork_temps = [0.0, 0.4, 0.6][: max(1, commit_fork_k)]
                fork_cues = [
                    "Stop exploring. Based on the code you already inspected, emit your minimal edit_file or write_file call now.",
                    "Stop reading more files. Emit your best targeted edit_file or write_file fix right now.",
                    "You must edit code now. Call edit_file or write_file with your concrete fix hypothesis.",
                ]
                best_branch = None
                for b_idx, temp in enumerate(fork_temps):
                    cue = fork_cues[min(b_idx, len(fork_cues) - 1)]
                    probe_msgs = [
                        *messages,
                        {"role": "user", "content": [{"text": cue}]},
                    ]
                    try:
                        probe_resp = client.converse(
                            probe_msgs,
                            system=[{"text": system_prompt}],
                            tool_config={"tools": tools},
                            inference_config={"temperature": temp},
                        )
                    except Exception:  # noqa: BLE001, S112
                        continue
                    usage.update(probe_resp.usage.model_dump())
                    cost += probe_resp.cost_usd
                    probe_calls = [
                        blk["toolUse"]
                        for blk in probe_resp.message["content"]
                        if "toolUse" in blk
                        and isinstance(blk["toolUse"], dict)
                        and blk["toolUse"].get("name") in {"edit_file", "write_file"}
                        and isinstance(blk["toolUse"].get("input"), dict)
                    ]
                    if not probe_calls:
                        continue
                    with patched_workspace(root, "") as b_root:
                        b_work = _Workspace(
                            b_root,
                            task.model_copy(update={"workspace": baseline}),
                            verifier,
                            aci_mode=aci_mode,
                        )
                        b_adapters = {
                            "write_file": TypeAdapter(b_work.write_file),
                            "edit_file": TypeAdapter(b_work.edit_file),
                        }
                        applied_ok = False
                        for pc in probe_calls:
                            try:
                                if action_policy is not None:
                                    dec = action_policy.evaluate(pc["name"], pc["input"])
                                    if dec.outcome != "allow":
                                        continue
                                b_adapters[pc["name"]].validate_python(pc["input"], strict=True)
                                applied_ok = True
                            except (ValidationError, ValueError, OSError, TypeError):
                                continue
                        if not applied_ok or not b_work.changed:
                            continue
                        b_patch = b_work.patch()
                        b_ver = verifier(task.model_copy(update={"workspace": baseline}), b_patch)
                        if b_ver.passed:
                            # Apply the verified winning edits directly to the live workspace and finish!
                            for pc in probe_calls:
                                try:
                                    adapters[pc["name"]].validate_python(pc["input"], strict=True)
                                except (ValidationError, ValueError, OSError, TypeError):
                                    pass
                            work.verification = b_ver
                            work.finished = True
                            telemetry.append(
                                {
                                    **_telemetry_message(probe_resp.message),
                                    "tool_calls": probe_calls,
                                    "commit_fork_winner": b_idx,
                                }
                            )
                            return record("commit_fork_passed")
                        if best_branch is None:
                            best_branch = (probe_calls, b_ver)
                if best_branch is not None:
                    b_calls, b_ver = best_branch
                    for pc in b_calls:
                        try:
                            adapters[pc["name"]].validate_python(pc["input"], strict=True)
                        except (ValidationError, ValueError, OSError, TypeError):
                            pass
                    seen_read_calls.clear()
                    work.verification = b_ver
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "text": (
                                        "Applied your candidate edit and ran tests; test output:\n"
                                        f"{b_ver.stderr[:2000]}\n{b_ver.stdout[:2000]}\n"
                                        "Refine the patch and re-run tests."
                                    )
                                }
                            ],
                        }
                    )
        return record("max_turns")


def save_trajectory_jsonl(record: TrajectoryRecord, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(record.model_dump_json() + "\n")
