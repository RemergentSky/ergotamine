import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ergo_distill import eval_runner
from ergo_distill.eval_runner import (
    EvalCaseOutcome,
    EvalSuiteManifest,
    EvalSummary,
    SolverOutput,
    compare_summaries,
    run_eval_suite,
)
from ergo_distill.verifier import VerificationResult, patched_workspace
from ergo_distill.verifier.docker_runner import run_command

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "eval" / "seed_manifest.yaml"


def entry_data(task_id, language="python", difficulty="easy"):
    return {
        "task_id": task_id,
        "prompt": "Implement the requested behavior.",
        "difficulty": difficulty,
        "context_bucket": "short",
        "source": "public",
        "task": {"workspace": f"./fixtures/{task_id}", "language": language},
    }


def verification(category):
    return VerificationResult(passed=category == "passed", category=category, duration_seconds=0.5)


@pytest.mark.parametrize("extension", ["yaml", "json"])
def test_manifest_loads_relative_and_absolute_workspaces(tmp_path, extension):
    manifest_path = tmp_path / f"manifest.{extension}"
    first = entry_data("first")
    first["task"]["workspace"] = "fixtures/other/../first"
    second = entry_data("second", "rust")
    second["task"]["workspace"] = str(tmp_path / "separate")
    data = {"name": "Benchmark", "entries": [first, second]}
    encode = yaml.safe_dump if extension == "yaml" else json.dumps
    manifest_path.write_text(encode(data), encoding="utf-8")

    manifest = EvalSuiteManifest.load(manifest_path)
    assert manifest.name == "Benchmark"
    assert [entry.task.workspace for entry in manifest.entries] == [
        tmp_path / "fixtures" / "first",
        tmp_path / "separate",
    ]


def test_manifest_rejects_duplicate_task_ids():
    with pytest.raises(ValidationError, match="Duplicate task_id"):
        EvalSuiteManifest.model_validate(
            {"entries": [entry_data("duplicate"), entry_data("duplicate", "swift")]}
        )


def test_eval_summary(tmp_path, capsys):
    cases = [
        ("passed", "python", "easy"),
        ("patch_failed", "python", "easy"),
        ("timeout", "rust", "medium"),
        ("test_failed", "swift", "hard"),
        ("infra_error", "swift", "hard"),
        ("passed", "swift", "hard"),
    ]
    manifest = EvalSuiteManifest.model_validate(
        {
            "entries": [
                entry_data(str(index), language, difficulty)
                for index, (_, language, difficulty) in enumerate(cases)
            ]
        }
    )
    calls = []

    def solver(entry):
        index = int(entry.task_id)
        return SolverOutput(
            patch=cases[index][0],
            verification=verification("passed") if index == 0 else None,
            turns=2,
            tool_errors=int(index == 2),
            cost_usd=Decimal("0.01"),
            decode_tok_s=40 if index % 2 else None,
            duration_seconds=index + 0.5,
            trajectory_path=tmp_path / f"{index}.json",
        )

    def verify(task, patch):
        calls.append((task.language, patch))
        return verification(patch)

    summary = run_eval_suite(manifest, solver, verifier_fn=verify, output_dir=tmp_path)
    assert calls == [(language, category) for category, language, _ in cases[1:]]
    assert summary.total_tasks == 6
    assert summary.pass_at_1 == pytest.approx(2 / 6)
    assert summary.pass_at_1_by_language == {"python": 0.5, "rust": 0, "swift": 1 / 3}
    assert summary.pass_at_1_by_difficulty == {"easy": 0.5, "medium": 0, "hard": 1 / 3}
    assert summary.counts_by_category == {
        "passed": 2,
        "patch_failed": 1,
        "timeout": 1,
        "test_failed": 1,
        "infra_error": 1,
    }
    assert summary.rates_by_category["timeout"] == pytest.approx(1 / 6)
    assert summary.median_latency_seconds == 3.5
    assert summary.mean_latency_seconds == pytest.approx(20.5 / 6)
    assert summary.tool_error_rate == pytest.approx(1 / 12)
    assert summary.total_cost_usd == Decimal("0.06")
    assert summary.mean_decode_tok_s == 40
    assert summary == EvalSummary.model_validate_json((tmp_path / "summary.json").read_bytes())
    assert "Pass@1 overall" in capsys.readouterr().out


def test_default_dispatch(monkeypatch):
    swift = entry_data("apple", "swift")
    swift["task"]["backend"] = "macos_local"
    manifest = EvalSuiteManifest.model_validate({"entries": [entry_data("container"), swift]})
    calls = []

    def docker(task, patch):
        calls.append(("docker", task.language, patch))
        return verification("passed")

    def macos(task, patch):
        calls.append(("macos_local", task.language, patch))
        return verification("passed")

    monkeypatch.setattr(eval_runner, "verify_docker", docker)
    monkeypatch.setattr(eval_runner, "verify_macos", macos)
    run_eval_suite(manifest, lambda _: SolverOutput(patch="patch", duration_seconds=0))
    assert calls == [("docker", "python", "patch"), ("macos_local", "swift", "patch")]


@pytest.mark.parametrize("incomplete_tail", [b"", b'{"task_id":', None])
def test_resume_after_interruption(tmp_path, incomplete_tail):
    manifest = EvalSuiteManifest.model_validate(
        {"entries": [entry_data("first"), entry_data("remaining", "rust")]}
    )
    visited = []

    def solve(entry):
        visited.append(entry.task_id)
        return SolverOutput(patch="", verification=verification("test_failed"), duration_seconds=1)

    def interrupted(entry):
        if entry.task_id == "remaining":
            raise RuntimeError("interrupted")
        return solve(entry)

    with pytest.raises(RuntimeError, match="interrupted"):
        run_eval_suite(manifest, interrupted, output_dir=tmp_path)

    path = tmp_path / "outcomes.jsonl"
    completed = path.read_bytes()
    if incomplete_tail is None:
        path.write_bytes(completed.rstrip(b"\n"))
    else:
        path.write_bytes(completed + incomplete_tail)

    summary = run_eval_suite(manifest, solve, output_dir=tmp_path)
    assert summary.total_tasks == 2
    assert summary.counts_by_category["test_failed"] == 2
    assert visited == ["first", "remaining"]
    records = path.read_bytes().splitlines()
    assert [EvalCaseOutcome.model_validate_json(record).task_id for record in records] == visited

    run_eval_suite(manifest, solve, output_dir=tmp_path)
    assert visited == ["first", "remaining"]
    run_eval_suite(manifest, solve, output_dir=tmp_path, resume=False)
    assert visited == ["first", "remaining"] * 2
    assert path.read_bytes().splitlines() == records


def test_resume_rejects_corrupt_complete_record(tmp_path):
    manifest = EvalSuiteManifest.model_validate({"entries": [entry_data("first")]})
    path = tmp_path / "outcomes.jsonl"
    path.write_bytes(b'{"task_id":\n')

    with pytest.raises(ValidationError):
        run_eval_suite(manifest, lambda _: pytest.fail("Solver ran"), output_dir=tmp_path)
    assert path.read_bytes() == b'{"task_id":\n'


def test_compare_summaries_and_cli(tmp_path, capsys):
    manifest = EvalSuiteManifest.load(SEED)
    models = [
        ("Inkling 2 Mini", ("test_failed", "passed", "passed"), 40),
        ("ergotamine", ("passed", "test_failed", "passed"), 42.5),
    ]
    paths = []
    for name, categories, throughput in models:
        verdicts = dict(zip((entry.task_id for entry in manifest.entries), categories, strict=True))

        def solve(entry, verdicts=verdicts, throughput=throughput):
            return SolverOutput(
                patch="",
                verification=verification(verdicts[entry.task_id]),
                decode_tok_s=throughput,
                duration_seconds=1,
            )

        directory = tmp_path / name
        run_eval_suite(manifest.model_copy(update={"name": name}), solve, output_dir=directory)
        paths.append(directory / "summary.json")

    assert compare_summaries(*paths) == {
        "Pass@1 overall": 0,
        "Pass@1 python": 1,
        "Pass@1 rust": -1,
        "Pass@1 swift": 0,
        "Mean decode tok/s": 2.5,
    }
    assert "100.0 pp" in capsys.readouterr().out

    result = subprocess.run(
        [sys.executable, "-m", "ergo_distill.eval_runner", "compare", *map(str, paths)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Inkling 2 Mini" in result.stdout
    assert "ergotamine" in result.stdout
    assert "-100.0 pp" in result.stdout
    assert "+2.50" in result.stdout


def test_seed_python_fixture_passes_with_patch():
    manifest = EvalSuiteManifest.load(SEED)
    assert [entry.task.language for entry in manifest.entries] == ["python", "rust", "swift"]
    assert all(entry.task.workspace.is_dir() for entry in manifest.entries)
    python_entry = manifest.entries[0]
    patch = (
        "--- a/sample.py\n"
        "+++ b/sample.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def is_even(value: int) -> bool:\n"
        "-    return value % 2 == 1\n"
        "+    return value % 2 == 0\n"
    )

    def verify(task, candidate_patch):
        with patched_workspace(task.workspace, candidate_patch) as workspace:
            result = run_command(
                [sys.executable, "-m", *task.argv], cwd=workspace, timeout=task.timeout_seconds
            )
        assert result.returncode == 0, (result.stdout, result.stderr)
        return verification("passed")

    summary = run_eval_suite(
        manifest.model_copy(update={"entries": (python_entry,)}),
        lambda _: SolverOutput(patch=patch, duration_seconds=0),
        verifier_fn=verify,
    )
    assert summary.pass_at_1_by_language == {"python": 1, "rust": None, "swift": None}
    assert "== 1" in (python_entry.task.workspace / "sample.py").read_text(encoding="utf-8")
