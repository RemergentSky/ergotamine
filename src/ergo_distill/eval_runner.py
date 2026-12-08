"""Run a fixed evaluation suite against an injected solver."""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from decimal import Decimal
from fcntl import LOCK_EX, flock
from os.path import abspath
from pathlib import Path
from statistics import mean, median
from typing import BinaryIO, Literal, Protocol, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from rich.console import Console
from rich.table import Table

from .verifier import EvalTask, Language, VerificationResult, verify_docker, verify_macos
from .verifier.models import Category

Difficulty = Literal["easy", "medium", "hard"]
Verifier = Callable[[EvalTask, str], VerificationResult]


class EvalSuiteEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    difficulty: Difficulty
    context_bucket: Literal["short", "long_32k", "long_64k"]
    source: Literal["public", "sanitized_personal"]
    task: EvalTask


class EvalSuiteManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entries: tuple[EvalSuiteEntry, ...] = Field(min_length=1)
    name: str = "Eval suite"

    @model_validator(mode="after")
    def unique_task_ids(self):
        duplicates = [
            task_id
            for task_id, count in Counter(e.task_id for e in self.entries).items()
            if count > 1
        ]
        if duplicates:
            raise ValueError(f"Duplicate task_id values: {', '.join(duplicates)}")
        return self

    @classmethod
    def load(cls, path: Path | str) -> "EvalSuiteManifest":
        path = Path(abspath(path))
        raw = path.read_text(encoding="utf-8")
        match path.suffix.lower():
            case ".yaml" | ".yml":
                manifest = cls.model_validate(yaml.safe_load(raw))
            case ".json":
                manifest = cls.model_validate_json(raw)
            case _:
                raise ValueError(f"Expected a JSON or YAML manifest: {path}")

        entries = []
        for entry in manifest.entries:
            # Normalize without dereferencing the workspace. The patcher checks its root.
            workspace = Path(abspath(path.parent / entry.task.workspace))
            task = entry.task.model_copy(update={"workspace": workspace})
            entries.append(entry.model_copy(update={"task": task}))
        return manifest.model_copy(update={"entries": tuple(entries)})


class SolverOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    patch: str
    verification: VerificationResult | None = None
    turns: int = Field(default=0, ge=0)
    tool_errors: int = Field(default=0, ge=0)
    cost_usd: Decimal = Field(default=Decimal(0), ge=0, allow_inf_nan=False)
    decode_tok_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    trajectory_path: Path | None = None


class Solver(Protocol):
    def __call__(self, entry: EvalSuiteEntry, /) -> SolverOutput: ...


class EvalCaseOutcome(BaseModel):
    task_id: str
    language: Language
    difficulty: Difficulty
    verification: VerificationResult
    turns: int
    tool_errors: int
    cost_usd: Decimal
    decode_tok_s: float | None
    duration_seconds: float
    trajectory_path: Path | None

    @property
    def passed(self) -> bool:
        return self.verification.passed

    @property
    def category(self) -> Category:
        return self.verification.category


class EvalSummary(BaseModel):
    suite_name: str
    total_tasks: int
    pass_at_1: float
    pass_at_1_by_language: dict[Language, float | None]
    pass_at_1_by_difficulty: dict[Difficulty, float | None]
    counts_by_category: dict[Category, int]
    rates_by_category: dict[Category, float]
    median_latency_seconds: float
    mean_latency_seconds: float
    tool_error_rate: float | None
    total_cost_usd: Decimal
    mean_decode_tok_s: float | None


def _pass_rate(outcomes: Sequence[EvalCaseOutcome]) -> float | None:
    return sum(case.passed for case in outcomes) / len(outcomes) if outcomes else None


def _summarize(manifest: EvalSuiteManifest, outcomes: list[EvalCaseOutcome]) -> EvalSummary:
    categories = Counter(case.category for case in outcomes)
    latencies = [case.duration_seconds for case in outcomes]
    decode_rates = [case.decode_tok_s for case in outcomes if case.decode_tok_s is not None]
    turns = sum(case.turns for case in outcomes)
    return EvalSummary(
        suite_name=manifest.name,
        total_tasks=len(outcomes),
        pass_at_1=sum(case.passed for case in outcomes) / len(outcomes),
        pass_at_1_by_language={
            language: _pass_rate([case for case in outcomes if case.language == language])
            for language in get_args(Language)
        },
        pass_at_1_by_difficulty={
            difficulty: _pass_rate([case for case in outcomes if case.difficulty == difficulty])
            for difficulty in get_args(Difficulty)
        },
        counts_by_category={category: categories[category] for category in get_args(Category)},
        rates_by_category={
            category: categories[category] / len(outcomes) for category in get_args(Category)
        },
        median_latency_seconds=median(latencies),
        mean_latency_seconds=mean(latencies),
        tool_error_rate=sum(case.tool_errors for case in outcomes) / turns if turns else None,
        total_cost_usd=sum((case.cost_usd for case in outcomes), Decimal(0)),
        mean_decode_tok_s=mean(decode_rates) if decode_rates else None,
    )


def _run_case(
    entry: EvalSuiteEntry, solver: Solver, verifier_fn: Verifier | None
) -> EvalCaseOutcome:
    output = solver(entry)
    verification = output.verification
    duration = output.duration_seconds
    if verification is None:
        verifier = verifier_fn
        if verifier is None:
            verifier = verify_macos if entry.task.backend == "macos_local" else verify_docker
        verification = verifier(entry.task, output.patch)
        duration += verification.duration_seconds
    return EvalCaseOutcome(
        task_id=entry.task_id,
        language=entry.task.language,
        difficulty=entry.difficulty,
        verification=verification,
        turns=output.turns,
        tool_errors=output.tool_errors,
        cost_usd=output.cost_usd,
        decode_tok_s=output.decode_tok_s,
        duration_seconds=duration,
        trajectory_path=output.trajectory_path,
    )


@contextmanager
def _open_outcomes(output_dir: Path | str | None):
    if output_dir is None:
        yield None
        return
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "outcomes.jsonl").open("a+b") as stream:
        flock(stream, LOCK_EX)
        yield stream


def _load_outcomes(stream: BinaryIO, resume: bool) -> dict[str, EvalCaseOutcome]:
    if not resume:
        stream.truncate(0)
        return {}

    outcomes = {}
    stream.seek(0)
    while line := stream.readline():
        record_start = stream.tell() - len(line)
        try:
            outcome = EvalCaseOutcome.model_validate_json(line)
        except ValidationError:
            if line.endswith(b"\n"):
                raise
            try:
                json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                stream.truncate(record_start)
                break
            raise
        if outcome.task_id in outcomes:
            raise ValueError(f"Duplicate outcome for task_id {outcome.task_id!r}")
        outcomes[outcome.task_id] = outcome
        if not line.endswith(b"\n"):
            stream.write(b"\n")
    return outcomes


def run_eval_suite(
    manifest: EvalSuiteManifest,
    solver: Solver,
    *,
    verifier_fn: Verifier | None = None,
    output_dir: Path | str | None = None,
    resume: bool = True,
) -> EvalSummary:
    """Evaluate each task once and optionally persist completed outcomes for resumption."""
    with _open_outcomes(output_dir) as stream:
        outcomes = _load_outcomes(stream, resume) if stream is not None else {}
        for entry in manifest.entries:
            if entry.task_id in outcomes:
                previous = outcomes[entry.task_id]
                if (
                    previous.language != entry.task.language
                    or previous.difficulty != entry.difficulty
                ):
                    raise ValueError(f"Saved outcome metadata differs for {entry.task_id!r}")
        for entry in manifest.entries:
            if entry.task_id in outcomes:
                continue
            outcome = _run_case(entry, solver, verifier_fn)
            if stream is not None:
                stream.write((outcome.model_dump_json() + "\n").encode("utf-8"))
                stream.flush()
            outcomes[entry.task_id] = outcome

        summary = _summarize(manifest, [outcomes[entry.task_id] for entry in manifest.entries])
        if output_dir is not None:
            directory = Path(output_dir)
            temporary_summary = directory / "summary.json.tmp"
            temporary_summary.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
            temporary_summary.replace(directory / "summary.json")
    _print_comparison({"Suite": _summary_metrics(summary, include_breakdown=True)}, manifest.name)
    return summary


def _summary_metrics(summary: EvalSummary, *, include_breakdown: bool = False):
    metrics = {"Pass@1 overall": (summary.pass_at_1, "%")}
    metrics.update(
        {
            f"Pass@1 {language}": (summary.pass_at_1_by_language.get(language), "%")
            for language in get_args(Language)
        }
    )
    metrics["Mean decode tok/s"] = (summary.mean_decode_tok_s, "")
    if include_breakdown:
        metrics.update(
            {
                f"Pass@1 {level}": (summary.pass_at_1_by_difficulty[level], "%")
                for level in get_args(Difficulty)
            }
        )
        metrics.update(
            {
                category: (summary.counts_by_category[category], "count")
                for category in get_args(Category)
            }
        )
        metrics.update(
            {
                "Median latency (s)": (summary.median_latency_seconds, ""),
                "Mean latency (s)": (summary.mean_latency_seconds, ""),
                "Tool errors / turn": (summary.tool_error_rate, ""),
                "Total cost (USD)": (summary.total_cost_usd, "USD"),
            }
        )
    return metrics


def _print_comparison(columns, title):
    table = Table(title=title)
    table.add_column("Metric")
    for label in columns:
        table.add_column(label, justify="right")
    for metric in next(iter(columns.values())):
        cells = []
        for metrics in columns.values():
            value, unit = metrics[metric]
            if value is None:
                cell = "—"
            elif unit == "%":
                cell = f"{value:.1%}"
            elif unit == "pp":
                cell = f"{100 * value:+.1f} pp"
            elif unit == "delta":
                cell = f"{value:+.2f}"
            elif unit in {"USD", "count"}:
                cell = str(value)
            else:
                cell = f"{value:.2f}"
            cells.append(cell)
        table.add_row(metric, *cells)
    Console().print(table)


def compare_summaries(
    baseline_path: Path | str, candidate_path: Path | str
) -> dict[str, float | None]:
    """Print a comparison and return candidate minus baseline in the source units."""
    baseline = EvalSummary.model_validate_json(Path(baseline_path).read_bytes())
    candidate = EvalSummary.model_validate_json(Path(candidate_path).read_bytes())
    before, after = _summary_metrics(baseline), _summary_metrics(candidate)
    delta = {}
    for metric, (baseline_value, unit) in before.items():
        candidate_value, _ = after[metric]
        difference = None
        if baseline_value is not None and candidate_value is not None:
            difference = candidate_value - baseline_value
        delta[metric] = (difference, "pp" if unit == "%" else "delta")
    _print_comparison(
        {"Baseline": before, "Candidate": after, "Delta": delta},
        f"{baseline.suite_name} · {candidate.suite_name}",
    )
    return {metric: value for metric, (value, _) in delta.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    compare = subcommands.add_parser("compare", help="Compare baseline and candidate summaries")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare_summaries(args.baseline, args.candidate)


if __name__ == "__main__":
    main()
