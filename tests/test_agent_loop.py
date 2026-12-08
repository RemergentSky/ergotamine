import json
from decimal import Decimal

import httpx
import pytest

from ergo_distill.agent_loop import TrajectoryRecord, run_agent_loop, save_trajectory_jsonl
from ergo_distill.types import (
    BudgetExceededError,
    ConverseResult,
    TokenUsage,
)
from ergo_distill.local_client import LocalMLXClient
from ergo_distill.verifier import EvalTask, PatchApplyError, VerificationResult, patched_workspace


def use(name, **arguments):
    return {"toolUse": {"name": name, "toolUseId": name + "_id", "input": arguments}}


class _TeacherConfig:
    model_id = "remote-teacher"


class Teacher:
    config = _TeacherConfig()

    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []
        self.seen = []

    def converse(self, messages, **kwargs):
        self.requests.append(kwargs)
        self.seen.append(list(messages))
        blocks = next(self.steps)
        if isinstance(blocks, Exception):
            raise blocks
        return ConverseResult(
            message={"role": "assistant", "content": blocks},
            stop_reason="tool_use" if any("toolUse" in b for b in blocks) else "end_turn",
            usage=TokenUsage(input_tokens=10, output_tokens=2, cache_read_input_tokens=8),
            cost_usd="0.00002",
            cumulative_spend_usd=1,
            latency_ms=5,
        )


@pytest.fixture
def task(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    (source / "answer.py").write_bytes(b"answer = 41")
    return EvalTask(workspace=source, language="python")


def run(task, client, **kwargs):
    return run_agent_loop(task, client, task_id="answer", prompt="Correct the answer.", **kwargs)


def test_teacher(task, tmp_path):
    teacher = Teacher(
        [use("read_file", path="answer.py")],
        [use("edit_file", path="answer.py", old_text="41", new_text="42")],
        [use("run_tests")],
        [use("finish", summary="Fixed the answer")],
    )

    def verify(manifest, patch):
        assert manifest.workspace != task.workspace
        with patched_workspace(manifest.workspace, patch) as snapshot:
            assert (snapshot / "answer.py").read_bytes() == b"answer = 42"
        return VerificationResult(
            passed=True, category="passed", duration_seconds=0, stdout="x" * 12000
        )

    record = run(task, teacher, verifier=verify)
    assert record.backend == "remote" and record.stop_reason == "finish"
    assert record.turns == 4 and record.tool_errors == 0
    assert record.total_usage.cache_read_input_tokens == 32
    assert record.total_cost_usd == Decimal("0.00008")
    assert record.final_verification.passed and len(record.final_verification.stdout) == 8192
    assert record.messages[2]["tool_results"][0]["content"] == [{"text": "answer = 41"}]
    assert (task.workspace / "answer.py").read_bytes() == b"answer = 41"
    for index, kwargs in enumerate(teacher.requests):
        assert kwargs["cache_system"] is True
        assert kwargs["cache_last_message"] is (index == 0)
        assert not kwargs.get("cache_tools", False)
    output = tmp_path / "out" / "traces.jsonl"
    for _ in range(2):
        save_trajectory_jsonl(record, output)
    assert [
        TrajectoryRecord.model_validate_json(line) for line in output.read_text().splitlines()
    ] == [record] * 2


def test_local_rollout(task):
    replies = iter(
        [
            ("list_files", "{}"),
            ("search_code", '{"query":"answer"}'),
            ("write_file", '{"path":"new folder/new file.txt","content":"fixed\\r\\n"}'),
            ("finish", '{"summary":"done"}'),
        ]
    )
    requests = []

    def handle(request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        requests.append(payload)
        name, args = next(replies)
        msg = {
            "role": "assistant",
            "content": None,
            "reasoning_content": "checking",
            "tool_calls": [
                {"id": name, "type": "function", "function": {"name": name, "arguments": args}}
            ],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 5},
            },
        )

    with LocalMLXClient("ergotamine", transport=httpx.MockTransport(handle)) as client:
        record = run(task, client)
    assert requests[0]["messages"][0]["role"] == "system"
    assert requests[0]["max_tokens"] == 8192
    assert (
        requests[0]["tools"][0]["function"]["parameters"]["properties"]["path"]["type"] == "string"
    )
    assert requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "list_files",
        "content": "answer.py",
    }
    assert requests[1]["messages"][-2]["reasoning_content"] == "checking"
    assert requests[2]["messages"][-1]["content"] == "answer.py:1:answer = 41"
    assert record.backend == "local_mlx" and record.model_id == "ergotamine"
    assert record.messages[1]["tokens_per_second"] > 0
    assert record.total_cost_usd == 0 and record.total_usage.output_tokens == 20
    with patched_workspace(task.workspace, record.final_patch) as snapshot:
        assert (snapshot / "new folder/new file.txt").read_bytes() == b"fixed\r\n"


def test_path_errors(task, tmp_path):
    outside = tmp_path / "escape"
    outside.write_text("untouched")
    git = task.workspace / ".git"
    git.mkdir()
    (git / "config").write_text("private")
    teacher = Teacher(
        [
            use("read_file", path="../etc/passwd"),
            use("write_file", path="/tmp/escape", content="bad"),
            use("write_file", path=str(outside), content="bad"),
            use("edit_file", path=".git/config", old_text="private", new_text="bad"),
            use("list_files", path="nested/.GiT"),
            use("search_code", path="../", query="x"),
        ],
        [{"text": "done"}],
    )
    record = run(task, teacher)
    assert record.tool_errors == 6 and record.final_patch == ""
    assert all(r["status"] == "error" for r in record.messages[2]["tool_results"])
    assert record.stop_reason == "end_turn"
    assert outside.read_text() == "untouched" and (git / "config").read_text() == "private"


def test_symlink_workspace(task):
    (task.workspace / "link").symlink_to(task.workspace.parent)
    with pytest.raises(PatchApplyError, match="link"):
        run(task, Teacher())


@pytest.mark.parametrize(
    ("limit", "stop", "turns"), [(1, "malformed_tool_calls", 1), (3, "end_turn", 2)]
)
def test_malformed_recovery(task, limit, stop, turns):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        msg = {"content": "done"}
        if len(requests) == 1:
            msg = {
                "tool_calls": [{"id": "x", "function": {"name": "write_file", "arguments": "{"}}]
            }
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}]})

    with LocalMLXClient(transport=httpx.MockTransport(handle)) as client:
        record = run(task, client, max_malformed_calls=limit)
    assert (record.tool_errors, record.turns, record.stop_reason) == (1, turns, stop)
    if turns == 2:
        assert requests[1]["messages"][-2]["tool_calls"][0]["function"]["arguments"] == "{"
        assert "malformed" in requests[1]["messages"][-1]["content"]


def test_remote_replays_non_dict_tool_input_as_object(task):
    bad_call = {"toolUse": {"toolUseId": "c1", "name": "read_file", "input": "not-a-dict"}}
    teacher = Teacher([bad_call], [{"text": "recovered"}])
    record = run(task, teacher)
    assert record.stop_reason == "end_turn"
    assert record.tool_errors == 1
    assert teacher.seen[1][1]["content"][0]["toolUse"]["input"] == {"_raw": "not-a-dict"}


def test_limits_and_partial_budget_record(task):
    steps = [[use("write_file", path="answer.py", content="fixed\n")]]
    record = run(task, Teacher(*steps), max_turns=1)
    assert record.stop_reason == "max_turns" and record.turns == 1
    error = BudgetExceededError(Decimal(1), Decimal(1), after_invocation=False)
    with pytest.raises(BudgetExceededError) as exc:
        run(task, Teacher(*steps, error))
    partial = exc.value.partial_trajectory
    assert partial.stop_reason == "budget_exceeded" and partial.final_patch == record.final_patch
    assert partial.total_cost_usd == record.total_cost_usd


@pytest.mark.parametrize("failure", ["http", "timeout"])
def test_transport_failure_not_retried(task, failure):
    calls = []

    def handle(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(400)

    with httpx.Client(transport=httpx.MockTransport(handle)) as injected:
        with (
            LocalMLXClient(client=injected, timeout=2) as client,
            pytest.raises(httpx.ReadTimeout if failure == "timeout" else httpx.HTTPStatusError),
        ):
            run(task, client)
        assert not injected.is_closed
    assert len(calls) == 1 and calls[0].extensions["timeout"]["read"] == 2


def test_verification_invalidated_and_empty_addition_rejected(task):
    def verify(manifest, patch):
        return VerificationResult(passed=True, category="passed", duration_seconds=0)

    record = run(
        task,
        Teacher(
            [use("run_tests")],
            [
                use("write_file", path="new.txt", content="new"),
                use("write_file", path="new.txt", content=""),
                use("write_file", path="answer.py", content=""),
            ],
        ),
        max_turns=2,
        verifier=verify,
    )
    assert record.tool_errors == 1 and record.final_verification is None
    with patched_workspace(task.workspace, record.final_patch) as repo:
        assert (repo / "answer.py").read_bytes() == b""
        assert (repo / "new.txt").read_bytes() == b"new"
