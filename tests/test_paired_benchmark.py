import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from ergo_distill.eval_runner import EvalSuiteEntry, EvalSuiteManifest
from ergo_distill.local_client import LocalMLXClient
from ergo_distill.openai_client import (
    OpenAIConfig,
    OpenAIPricingConfig,
    OpenAIResponsesClient,
    OpenAISpendLedger,
    OpenAITokenUsage,
)
from ergo_distill.paired_benchmark import (
    PairedBenchmarkConfig,
    balanced_arm_order,
    render_markdown_report,
    run_paired_suite,
    run_single_arm,
)
from ergo_distill.types import BudgetExceededError
from ergo_distill.verifier import EvalTask, VerificationResult, patched_workspace


def _resp_payload(
    *,
    resp_id: str,
    output: list[dict],
    input_tokens: int = 1000,
    cached_tokens: int = 800,
    output_tokens: int = 200,
    reasoning_tokens: int = 80,
) -> dict:
    return {
        "id": resp_id,
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": output,
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def _make_entry(tmp_path: Path, task_id: str = "task-1") -> EvalSuiteEntry:
    repo = tmp_path / f"repo_{task_id}"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return EvalSuiteEntry(
        task_id=task_id,
        prompt="Fix add(a, b) in calc.py to return a + b.",
        difficulty="easy",
        context_bucket="long_64k",
        source="public",
        task=EvalTask(workspace=repo, language="python"),
    )


def _mock_verifier(task: EvalTask, patch: str) -> VerificationResult:
    with patched_workspace(task.workspace, patch) as snap:
        text = (snap / "calc.py").read_text(encoding="utf-8")
        ok = "return a + b" in text
    return VerificationResult(
        passed=ok,
        category="passed" if ok else "test_failed",
        duration_seconds=0.05,
        stdout="1 passed" if ok else "1 failed",
    )


def test_openai_pricing_standard_and_long_context():
    pricing = OpenAIPricingConfig()
    # 1000 total input (800 cached + 200 uncached) + 200 output
    usage = OpenAITokenUsage.from_responses_usage(
        {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 800},
            "output_tokens": 200,
            "output_tokens_details": {"reasoning_tokens": 50},
        }
    )
    assert usage.input_tokens == 200
    assert usage.cache_read_input_tokens == 800
    assert usage.reasoning_tokens == 50
    # (200 * 2.00 + 800 * 0.10 + 200 * 10.00) / 1e6 = (400 + 80 + 2000) / 1e6 = 0.00248
    assert pricing.cost_usd(usage) == Decimal("0.00248")

    # Long context (> 272_000 total input) doubles input/cache and 1.5x output.
    big = OpenAITokenUsage.from_responses_usage(
        {
            "input_tokens": 300_000,
            "input_tokens_details": {"cached_tokens": 200_000},
            "output_tokens": 1_000,
        }
    )
    # ((100_000*2 + 200_000*0.1)*2 + 1000*10*1.5)/1e6 = (440_000 + 15_000)/1e6 = 0.455
    assert pricing.cost_usd(big) == Decimal("0.455")

    # gpt-6.2-astra automatically selects 4x pricing ($8 in / $0.40 cache read / $10 cache write / $40 out).
    astra_cfg = OpenAIConfig(model_id="gpt-6.2-astra")
    assert astra_cfg.pricing is not None
    assert astra_cfg.pricing.cost_usd(usage) == Decimal("0.00992")


def test_openai_policy_blocks_claude():
    with pytest.raises(ValueError, match="prohibited"):
        OpenAIConfig(model_id="claude-3-5-sonnet")


def test_openai_client_uses_developer_prefix_encrypted_reasoning_and_budget(tmp_path: Path):
    seen_payloads = []
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer test-secret"
        payload = json.loads(request.content)
        seen_payloads.append(payload)
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, text="rate limited")
        return httpx.Response(
            200,
            json=_resp_payload(
                resp_id="resp_1",
                output=[
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "ENC_BLOB"},
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "done"}],
                    },
                ],
            ),
        )

    ledger = OpenAISpendLedger(tmp_path / "spend.jsonl", max_usd=Decimal("0.003"))
    cfg = OpenAIConfig(model_id="gpt-6.2-sol", reasoning_effort="medium")
    with OpenAIResponsesClient(
        cfg,
        ledger=ledger,
        api_key="test-secret",
        transport=httpx.MockTransport(handler),
    ) as client:
        res = client.respond(
            [
                {"role": "developer", "content": "sys"},
                {"role": "user", "content": "hi"},
            ],
            prompt_cache_key="ergo-paired:" + "x" * 120,
        )
        assert res.retries == 1
        assert res.cost_usd == Decimal("0.00248")
        assert "instructions" not in seen_payloads[0]
        assert len(seen_payloads[0]["prompt_cache_key"]) <= 64
        assert seen_payloads[0]["store"] is False
        assert seen_payloads[0]["include"] == ["reasoning.encrypted_content"]
        assert seen_payloads[0]["reasoning"] == {"effort": "medium"}
        assert seen_payloads[0]["input"][0] == {"role": "developer", "content": "sys"}
        # Second call pushes over $0.003 cap -> recorded then raises BudgetExceededError
        with pytest.raises(BudgetExceededError, match="after invocation"):
            client.respond([{"role": "user", "content": "hi2"}])
        # Third call blocked before invocation
        with pytest.raises(BudgetExceededError, match="before invocation"):
            client.respond([{"role": "user", "content": "hi3"}])


def test_balanced_arm_order():
    orders = [balanced_arm_order(("arm_a", "arm_b"), i, seed=7) for i in range(4)]
    assert orders[0] != orders[1]
    assert orders[0] == orders[2]
    assert {o[0] for o in orders} == {"arm_a", "arm_b"}

    orders3 = [balanced_arm_order(("arm_a", "arm_b", "arm_c"), i, seed=7) for i in range(3)]
    assert {o[0] for o in orders3} == {"arm_a", "arm_b", "arm_c"}


def test_arm_b_delegation_isolation_patch_apply_and_rework(tmp_path: Path):
    entry = _make_entry(tmp_path, "py_1")
    frontier_requests = []
    frontier_steps = iter(
        [
            # Turn 1: delegate propose_patch to ergotamine
            _resp_payload(
                resp_id="r1",
                input_tokens=1000,
                cached_tokens=0,
                output_tokens=100,
                output=[
                    {"type": "reasoning", "id": "rs1", "encrypted_content": "BLOB1"},
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "delegate_subagent",
                        "arguments": json.dumps(
                            {
                                "goal": "Fix add() in calc.py",
                                "scope_paths": ["calc.py"],
                                "mode": "propose_patch",
                                "max_turns": 6,
                            }
                        ),
                    },
                ],
            ),
            # Turn 2: apply subagent patch
            _resp_payload(
                resp_id="r2",
                input_tokens=1500,
                cached_tokens=1000,
                output_tokens=80,
                output=[
                    {
                        "type": "function_call",
                        "call_id": "c2",
                        "name": "apply_subagent_patch",
                        "arguments": json.dumps({"delegation_id": "d1"}),
                    }
                ],
            ),
            # Turn 3: run tests and finish
            _resp_payload(
                resp_id="r3",
                input_tokens=1800,
                cached_tokens=1400,
                output_tokens=60,
                output=[
                    {"type": "function_call", "call_id": "c3", "name": "run_tests", "arguments": "{}"},
                    {
                        "type": "function_call",
                        "call_id": "c4",
                        "name": "finish",
                        "arguments": json.dumps({"summary": "Applied verified patch."}),
                    },
                ],
            ),
        ]
    )

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        frontier_requests.append(json.loads(request.content))
        return httpx.Response(200, json=next(frontier_steps))

    local_steps = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "l1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "calc.py",
                                                "old_text": "return a - b",
                                                "new_text": "return a + b",
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 400, "completion_tokens": 50},
            },
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "l2",
                                    "type": "function",
                                    "function": {
                                        "name": "finish",
                                        "arguments": json.dumps({"summary": "Fixed subtraction bug."}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 30},
            },
        ]
    )

    def local_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(local_steps))

    ledger = OpenAISpendLedger(tmp_path / "spend.jsonl", max_usd=Decimal("5.00"))
    cfg = PairedBenchmarkConfig(arms=("arm_a", "arm_b"))
    with (
        OpenAIResponsesClient(
            OpenAIConfig(), ledger=ledger, transport=httpx.MockTransport(frontier_handler)
        ) as fclient,
        LocalMLXClient(
            "local/ergotamine-v5_7b-dpo-ep0_5",
            base_url="http://127.0.0.1:18001/v1",
            transport=httpx.MockTransport(local_handler),
        ) as lclient,
    ):
        outcome, trace = run_single_arm(
            entry,
            arm="arm_b",
            arm_order_index=0,
            config=cfg,
            frontier_client=fclient,
            local_client=lclient,
            verifier=_mock_verifier,
        )

    assert outcome.passed is True
    assert outcome.delegated is True
    assert len(outcome.delegations) == 1
    d = outcome.delegations[0]
    assert d.applied_by_coordinator is True
    assert d.reworked_by_coordinator is False
    assert d.files_changed == ["calc.py"]
    assert outcome.local_ergotamine_usage.input_tokens == 900
    assert outcome.local_ergotamine_usage.output_tokens == 80
    assert outcome.local_ergotamine_usage.api_calls == 2
    assert outcome.coordinator_usage.api_calls == 3
    assert outcome.coordinator_usage.cache_read_input_tokens == 2400
    # Verify encrypted reasoning blob was replayed in-flight to turn 2, stripped in saved trace.
    assert any(
        item.get("encrypted_content") == "BLOB1" for item in frontier_requests[1]["input"]
    )
    assert all(
        "encrypted_content" not in item
        for item in trace.events[0]["output_items"]
    )
    # Original fixture workspace untouched
    assert "return a - b" in (entry.task.workspace / "calc.py").read_text(encoding="utf-8")


def test_paired_suite_and_report_with_control_arm(tmp_path: Path):
    entries = (_make_entry(tmp_path, "t1"), _make_entry(tmp_path, "t2"))
    manifest = EvalSuiteManifest(name="pilot_test", entries=entries)

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        tool_names = {t["name"] for t in payload.get("tools") or ()}
        # Detect whether this is a coordinator or subagent turn.
        has_delegate = "delegate_subagent" in tool_names
        already_called = any(item.get("type") == "function_call_output" for item in payload["input"])
        if not already_called:
            if has_delegate and ":arm_c:" in payload.get("prompt_cache_key", ""):
                return httpx.Response(
                    200,
                    json=_resp_payload(
                        resp_id="c_del",
                        output=[
                            {
                                "type": "function_call",
                                "call_id": "call_del",
                                "name": "delegate_subagent",
                                "arguments": json.dumps(
                                    {"goal": "Inspect calc.py", "scope_paths": ["calc.py"], "mode": "read_only"}
                                ),
                            }
                        ],
                    ),
                )
            return httpx.Response(
                200,
                json=_resp_payload(
                    resp_id="edit",
                    output=[
                        {
                            "type": "function_call",
                            "call_id": "call_edit",
                            "name": "edit_file" if "edit_file" in tool_names else "finish",
                            "arguments": json.dumps(
                                {
                                    "path": "calc.py",
                                    "old_text": "return a - b",
                                    "new_text": "return a + b",
                                }
                                if "edit_file" in tool_names
                                else {"summary": "calc.py has a - b bug"}
                            ),
                        }
                    ],
                ),
            )
        if any(
            item.get("type") == "function_call" and item.get("name") == "delegate_subagent"
            for item in payload["input"]
        ) and not any(
            item.get("type") == "function_call" and item.get("name") == "edit_file"
            for item in payload["input"]
        ):
            return httpx.Response(
                200,
                json=_resp_payload(
                    resp_id="c_edit",
                    output=[
                        {
                            "type": "function_call",
                            "call_id": "call_edit2",
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "path": "calc.py",
                                    "old_text": "return a - b",
                                    "new_text": "return a + b",
                                }
                            ),
                        }
                    ],
                ),
            )
        return httpx.Response(
            200,
            json=_resp_payload(
                resp_id="fin",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "call_fin",
                        "name": "finish",
                        "arguments": json.dumps({"summary": "done"}),
                    }
                ],
            ),
        )

    def local_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    out_dir = tmp_path / "paired_out"
    ledger = OpenAISpendLedger(out_dir / "spend.jsonl", max_usd=Decimal("10.00"))
    cfg = PairedBenchmarkConfig(arms=("arm_a", "arm_b", "arm_c"))
    with (
        OpenAIResponsesClient(
            OpenAIConfig(), ledger=ledger, transport=httpx.MockTransport(frontier_handler)
        ) as fclient,
        LocalMLXClient(
            "local/ergotamine-v5_7b-dpo-ep0_5",
            transport=httpx.MockTransport(local_handler),
        ) as lclient,
    ):
        outputs = run_paired_suite(
            manifest,
            output_dir=out_dir,
            config=cfg,
            frontier_client=fclient,
            local_client=lclient,
            verifier=_mock_verifier,
        )

    assert outputs.summary_json_path.exists()
    assert outputs.report_md_path.exists()
    assert outputs.summary["arms"]["arm_a"]["passed"] == 2
    assert outputs.summary["arms"]["arm_b"]["passed"] == 2
    assert outputs.summary["arms"]["arm_c"]["passed"] == 2
    assert Decimal(outputs.summary["arms"]["arm_c"]["frontier_usage"]["frontier_subagent_cost_usd"]) > 0
    assert outputs.summary["comparisons"]["arm_b_vs_arm_a"]["mcnemar_exact_p"] == 1.0
    md = render_markdown_report(outputs.summary)
    assert "arm_b_vs_arm_a" in md and "arm_c_vs_arm_a" in md


def test_parallel_delegation_batch_assigns_deterministic_ids(tmp_path: Path):
    entry = _make_entry(tmp_path, "par_1")
    steps = iter(
        [
            _resp_payload(
                resp_id="p1",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "c_a",
                        "name": "delegate_subagent",
                        "arguments": json.dumps({"goal": "Check calc.py", "scope_paths": ["calc.py"], "mode": "read_only"}),
                    },
                    {
                        "type": "function_call",
                        "call_id": "c_b",
                        "name": "delegate_subagent",
                        "arguments": json.dumps({"goal": "Check tests", "scope_paths": ["calc.py"], "mode": "read_only"}),
                    },
                ],
            ),
            _resp_payload(
                resp_id="p2",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "c_edit",
                        "name": "edit_file",
                        "arguments": json.dumps(
                            {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"}
                        ),
                    },
                    {
                        "type": "function_call",
                        "call_id": "c_fin",
                        "name": "finish",
                        "arguments": json.dumps({"summary": "fixed"}),
                    },
                ],
            ),
        ]
    )

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(steps))

    def local_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "found bug"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            },
        )

    ledger = OpenAISpendLedger(tmp_path / "spend.jsonl", max_usd=Decimal("5.00"))
    cfg = PairedBenchmarkConfig(arms=("arm_b",), max_parallel_delegations=2)
    with (
        OpenAIResponsesClient(OpenAIConfig(), ledger=ledger, transport=httpx.MockTransport(frontier_handler)) as fclient,
        LocalMLXClient("local/ergotamine-v5_7b-dpo-ep0_5", transport=httpx.MockTransport(local_handler)) as lclient,
    ):
        outcome, _ = run_single_arm(
            entry,
            arm="arm_b",
            arm_order_index=0,
            config=cfg,
            frontier_client=fclient,
            local_client=lclient,
            verifier=_mock_verifier,
        )

    assert outcome.passed is True
    assert [d.delegation_id for d in outcome.delegations] == ["d1", "d2"]
    assert outcome.local_ergotamine_usage.api_calls == 2
    assert outcome.local_ergotamine_usage.input_tokens == 240


def test_empty_propose_patch_counts_as_rework_and_turn_footer_sent(tmp_path: Path):
    entry = _make_entry(tmp_path, "empty_1")
    seen_local_payloads = []
    frontier_steps = iter(
        [
            _resp_payload(
                resp_id="e1",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "c_del",
                        "name": "delegate_subagent",
                        "arguments": json.dumps(
                            {
                                "goal": "Fix calc.py",
                                "scope_paths": ["calc.py"],
                                "mode": "propose_patch",
                                "max_turns": 2,
                            }
                        ),
                    }
                ],
            ),
            _resp_payload(
                resp_id="e2",
                output=[
                    {
                        "type": "function_call",
                        "call_id": "c_ed",
                        "name": "edit_file",
                        "arguments": json.dumps(
                            {"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"}
                        ),
                    },
                    {
                        "type": "function_call",
                        "call_id": "c_fin",
                        "name": "finish",
                        "arguments": json.dumps({"summary": "fixed myself"}),
                    },
                ],
            ),
        ]
    )

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(frontier_steps))

    local_steps = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "r1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "calc.py"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ran out of turns"},
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 20},
            },
        ]
    )

    def local_handler(request: httpx.Request) -> httpx.Response:
        seen_local_payloads.append(json.loads(request.content))
        return httpx.Response(200, json=next(local_steps))

    ledger = OpenAISpendLedger(tmp_path / "spend.jsonl", max_usd=Decimal("5.00"))
    cfg = PairedBenchmarkConfig(arms=("arm_b",), local_subagent_reasoning_effort="low")
    with (
        OpenAIResponsesClient(OpenAIConfig(), ledger=ledger, transport=httpx.MockTransport(frontier_handler)) as fclient,
        LocalMLXClient("local/ergotamine-v5_7b-dpo-ep0_5", transport=httpx.MockTransport(local_handler)) as lclient,
    ):
        outcome, _ = run_single_arm(
            entry,
            arm="arm_b",
            arm_order_index=0,
            config=cfg,
            frontier_client=fclient,
            local_client=lclient,
            verifier=_mock_verifier,
        )

    assert outcome.passed is True
    assert len(outcome.delegations) == 1
    d = outcome.delegations[0]
    assert d.patch_chars == 0
    assert d.applied_by_coordinator is False
    assert d.reworked_by_coordinator is True
    assert seen_local_payloads[0]["reasoning_effort"] == "low"
    # Second local turn tool message should include our subagent turn-budget nudge footer
    tool_msgs = [m["content"] for m in seen_local_payloads[1]["messages"] if m["role"] == "tool"]
    assert any("[Subagent turn 1/2" in txt for txt in tool_msgs)


