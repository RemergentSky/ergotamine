#!/usr/bin/env python3
"""Run paired frontier-alone vs. frontier+ergotamine (and optional control) coding benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import get_args

import httpx
from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ergo_distill.eval_runner import EvalSuiteManifest
from ergo_distill.local_client import LocalMLXClient
from ergo_distill.openai_client import (
    OpenAIConfig,
    OpenAIResponsesClient,
    OpenAISpendLedger,
)
from ergo_distill.paired_benchmark import (
    ArmName,
    ArmRunOutcome,
    PairedBenchmarkConfig,
    render_markdown_report,
    run_paired_suite,
    summarize_paired_outcomes,
)
from ergo_distill.verifier import Language


def _parse_arms(raw: str) -> tuple[ArmName, ...]:
    valid = set(get_args(ArmName))
    arms = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not arms or any(a not in valid for a in arms):
        raise argparse.ArgumentTypeError(f"Expected comma-separated subset of {sorted(valid)}")
    if len(set(arms)) != len(arms):
        raise argparse.ArgumentTypeError("Duplicate arms are not allowed")
    return arms  # type: ignore[return-value]


def _parse_languages(raw: str) -> set[str]:
    valid = set(get_args(Language))
    langs = {part.strip() for part in raw.split(",") if part.strip()}
    if not langs or langs - valid:
        raise argparse.ArgumentTypeError(f"Expected comma-separated subset of {sorted(valid)}")
    return langs


def _verify_local_splash(base_url: str, model_id: str) -> None:
    url = base_url.rstrip("/") + "/models"
    resp = httpx.get(url, timeout=10.0, trust_env=False)
    resp.raise_for_status()
    body = resp.json()
    ids = {m.get("id") for m in body.get("data") or () if isinstance(m, dict)}
    if model_id not in ids:
        raise RuntimeError(
            f"Local Splash endpoint at {url} does not advertise {model_id!r}; available={sorted(ids)}"
        )


def _filter_manifest(
    manifest: EvalSuiteManifest,
    *,
    languages: set[str] | None,
    task_ids: list[str] | None,
    limit: int | None,
) -> EvalSuiteManifest:
    entries = list(manifest.entries)
    if languages is not None:
        entries = [e for e in entries if e.task.language in languages]
    if task_ids:
        selected = []
        for token in task_ids:
            matches = [e for e in entries if e.task_id == token or e.task_id.endswith(token)]
            if len(matches) != 1:
                raise ValueError(f"Task selector {token!r} matched {len(matches)} entries (expected 1)")
            selected.append(matches[0])
        entries = selected
    if limit is not None:
        entries = entries[:limit]
    if not entries:
        raise ValueError("No tasks matched the selected filters")
    return manifest.model_copy(update={"entries": tuple(entries)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/srv/fast/scratch/ergo-distill/held_out_manifest.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite-name", default=None)
    parser.add_argument("--arms", type=_parse_arms, default=("arm_a", "arm_b"))
    parser.add_argument("--languages", type=_parse_languages, default=None)
    parser.add_argument(
        "--task-ids",
        default=None,
        help="Comma-separated exact task_ids or unique suffixes (preserves order).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--max-usd", type=Decimal, default=Decimal("5.00"))
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default="medium",
    )
    parser.add_argument(
        "--control-subagent-effort",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default="low",
    )
    parser.add_argument(
        "--local-subagent-effort",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default="low",
    )
    parser.add_argument("--local-base-url", default="http://127.0.0.1:18001/v1")
    parser.add_argument("--local-model", default="local/ergotamine-v5_7b-dpo-ep0_5")
    parser.add_argument("--local-timeout", type=float, default=300.0)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--subagent-max-turns", type=int, default=14)
    parser.add_argument("--wall-time-limit", type=float, default=600.0)
    parser.add_argument("--max-frontier-output-tokens", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)

    console = Console()
    cfg = PairedBenchmarkConfig(
        arms=args.arms,
        seed=args.seed,
        max_turns=args.max_turns,
        subagent_max_turns_cap=args.subagent_max_turns,
        wall_time_limit_seconds=args.wall_time_limit,
        max_frontier_output_tokens=args.max_frontier_output_tokens,
        coordinator_reasoning_effort=args.reasoning_effort,
        control_subagent_reasoning_effort=args.control_subagent_effort,
        local_subagent_reasoning_effort=args.local_subagent_effort,
    )

    if args.report_only:
        outcomes_path = args.output_dir / "arm_outcomes.jsonl"
        outcomes = [
            ArmRunOutcome.model_validate_json(line)
            for line in outcomes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        summary = summarize_paired_outcomes(
            outcomes,
            suite_name=args.suite_name or args.output_dir.name,
            config=cfg,
        )
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "report.md").write_text(
            render_markdown_report(summary), encoding="utf-8"
        )
        console.print(f"Regenerated {args.output_dir / 'report.md'}")
        return 0

    ledger_path = args.ledger or (args.output_dir / "spend_ledger.jsonl")
    ledger = OpenAISpendLedger(ledger_path, max_usd=args.max_usd)
    openai_cfg = OpenAIConfig(
        model_id=args.model,
        base_url=args.openai_base_url,
        reasoning_effort=args.reasoning_effort,
    )

    if "arm_b" in args.arms or args.smoke_test:
        _verify_local_splash(args.local_base_url, args.local_model)
        console.print(
            f"[green]Splash OK:[/green] {args.local_base_url} serving {args.local_model}",
            highlight=False,
        )

    if args.smoke_test:
        with OpenAIResponsesClient(
            openai_cfg, ledger=ledger, api_key_file=args.api_key_file
        ) as client:
            res = client.respond(
                [
                    {"role": "developer", "content": "Reply with one word: ok"},
                    {"role": "user", "content": "ping"},
                ],
                max_output_tokens=128,
                reasoning_effort="low",
                ledger_metadata={"role": "smoke_test"},
            )
            print(
                json.dumps(
                    {
                        "response_id": res.response_id,
                        "status": res.status,
                        "stop_reason": res.stop_reason,
                        "usage": res.usage.model_dump(),
                        "raw_usage": res.raw_usage,
                        "cost_usd": format(res.cost_usd, "f"),
                        "latency_ms": res.latency_ms,
                    },
                    indent=2,
                )
            )
        return 0

    manifest = EvalSuiteManifest.load(args.manifest)
    task_id_tokens = (
        [t.strip() for t in args.task_ids.split(",") if t.strip()] if args.task_ids else None
    )
    filtered = _filter_manifest(
        manifest,
        languages=args.languages,
        task_ids=task_id_tokens,
        limit=args.limit,
    )
    if args.suite_name:
        filtered = filtered.model_copy(update={"name": args.suite_name})

    with OpenAIResponsesClient(
        openai_cfg, ledger=ledger, api_key_file=args.api_key_file
    ) as frontier_client:
        local_client = (
            LocalMLXClient(
                args.local_model,
                base_url=args.local_base_url,
                timeout=args.local_timeout,
            )
            if "arm_b" in args.arms
            else None
        )
        try:
            outputs = run_paired_suite(
                filtered,
                output_dir=args.output_dir,
                config=cfg,
                frontier_client=frontier_client,
                local_client=local_client,
                resume=args.resume,
            )
        finally:
            if local_client is not None:
                local_client.close()

    console.print(f"[bold green]Completed paired run.[/bold green] Report: {outputs.report_md_path}")
    console.print(f"Total recorded frontier spend: ${ledger.total_usd():.6f} / ${ledger.max_usd:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
