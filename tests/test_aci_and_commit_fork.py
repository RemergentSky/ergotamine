"""Unit tests for opt-in ACI Harness v1 (#3) and Speculative Edit-Commit Forking (#2 [NOVEL])."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from ergo_distill.agent_loop import run_agent_loop
from ergo_distill.types import ConverseResult, TokenUsage
from ergo_distill.verifier import EvalTask, VerificationResult


def test_aci_mode_numbers_lines_diagnoses_edits_and_breaks_duplicate_reads(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
    task = EvalTask(language="python", workspace=tmp_path, test_command=("pytest",), backend="docker")

    class FakeClient:
        def __init__(self) -> None:
            self.model_id = "fake"
            self.config = type("Cfg", (), {"model_id": "fake"})()
            self.step = 0

        def converse(self, messages, **kwargs):
            self.step += 1
            if self.step in (1, 2):
                # Identical read_file twice -> 2nd must be caught by duplicate-call breaker
                call = {"toolUseId": f"r{self.step}", "name": "read_file", "input": {"path": "app.py"}}
            elif self.step == 3:
                # Ambiguous edit_file matching 2 lines -> must report line numbers [1, 3]
                call = {"toolUseId": "e1", "name": "edit_file", "input": {"path": "app.py", "old_text": "x = 1", "new_text": "x = 9"}}
            else:
                return ConverseResult(
                    message={"role": "assistant", "content": [{"text": "Done."}]},
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                    cost_usd=Decimal(0),
                    cumulative_spend_usd=Decimal(0),
                    latency_ms=1,
                )
            return ConverseResult(
                message={"role": "assistant", "content": [{"toolUse": call}]},
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=10, output_tokens=5),
                cost_usd=Decimal(0),
                cumulative_spend_usd=Decimal(0),
                latency_ms=1,
            )

    rec = run_agent_loop(
        task,
        FakeClient(),  # type: ignore[arg-type]
        task_id="aci_test_01",
        prompt="Fix app.py",
        aci_mode=True,
    )
    tool_texts = [
        m["tool_results"][0]["content"][0]["text"]
        for m in rec.messages
        if "tool_results" in m
    ]
    assert "[Lines 1-3 of 3]" in tool_texts[0]
    assert "    1| x = 1" in tool_texts[0]
    assert "[Turn 1/16" in tool_texts[0]
    assert "Duplicate read skipped" in tool_texts[1]
    assert "found 2 matches near lines [1, 3]" in tool_texts[2]


def test_commit_fork_proposes_verifies_and_commits_winning_patch(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    task = EvalTask(language="python", workspace=tmp_path, test_command=("pytest",), backend="docker")

    def fake_verifier(_task: EvalTask, patch: str) -> VerificationResult:
        ok = "return a + b" in patch
        return VerificationResult(
            passed=ok,
            category="passed" if ok else "test_failed",
            exit_code=0 if ok else 1,
            duration_seconds=0.05,
            stdout="1 passed" if ok else "",
            stderr="" if ok else "AssertionError",
        )

    class StallingThenEditingClient:
        def __init__(self) -> None:
            self.model_id = "fake"
            self.config = type("Cfg", (), {"model_id": "fake"})()
            self.calls = 0

        def converse(self, messages, **kwargs):
            self.calls += 1
            if self.calls <= 2:
                # Normal turns 1-2: just reads
                return ConverseResult(
                    message={
                        "role": "assistant",
                        "content": [{"toolUse": {"toolUseId": f"r{self.calls}", "name": "read_file", "input": {"path": "calc.py"}}}],
                    },
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=10, output_tokens=5),
                    cost_usd=Decimal(0),
                    cumulative_spend_usd=Decimal(0),
                    latency_ms=1,
                )
            # Commit-fork branch 0: bad patch; branch 1: winning patch!
            temp = (kwargs.get("inference_config") or {}).get("temperature", 0.0)
            new_text = "    return a * b" if temp == 0.0 else "    return a + b"
            return ConverseResult(
                message={
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": f"f{self.calls}",
                                "name": "edit_file",
                                "input": {"path": "calc.py", "old_text": "    return a - b", "new_text": new_text},
                            }
                        }
                    ],
                },
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=10, output_tokens=5),
                cost_usd=Decimal(0),
                cumulative_spend_usd=Decimal(0),
                latency_ms=1,
            )

    rec = run_agent_loop(
        task,
        StallingThenEditingClient(),  # type: ignore[arg-type]
        task_id="fork_test_01",
        prompt="Fix add(a, b)",
        verifier=fake_verifier,
        max_turns=8,
        commit_fork_turn=2,
        commit_fork_k=3,
    )
    assert rec.stop_reason == "commit_fork_passed"
    assert rec.final_verification is not None and rec.final_verification.passed
    assert "+    return a + b" in rec.final_patch
