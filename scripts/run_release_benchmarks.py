#!/usr/bin/env python3
"""Master autonomous post-training release benchmark orchestrator (Suites A, B, C, D, E).

Coordinates Base Inkling-2-Mini vs. ergotamine (Q8_0 & Q6_K) locally via
Splash on Apple Silicon, supporting pull-based handoff OR single-slot
morning fallback OR --report-only regeneration from existing run directories.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_behavioral_eval import run_behavioral_suite

from ergo_distill.local_client import LocalMLXClient
from ergo_distill.release_eval.general_suite import run_d1_general_coding, run_d3_context_telemetry
from ergo_distill.release_eval.report import write_release_report
from ergo_distill.release_eval.stats import (
    build_stratified_manifest,
    compare_runs,
    summarize_eval_run,
)


def _wait_for_model(
    *,
    handoff_dir: Path | None,
    slot: str,
    model_id: str,
    base_url: str,
    prefetch_slots: list[str] | None = None,
    wait: bool = True,
    timeout_s: int = 43200,
) -> Path | None:
    """Signal desired_model.json and wait until /v1/models serves model_id."""
    if handoff_dir is not None:
        handoff_dir.mkdir(parents=True, exist_ok=True)
        (handoff_dir / "desired_model.json").write_text(
            json.dumps(
                {
                    "slot": slot,
                    "model_id": model_id,
                    "prefetch_slots": prefetch_slots or [],
                    "requested_at": datetime.now(UTC).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    models_url = base_url.rstrip("/") + "/models"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            resp = httpx.get(models_url, timeout=5.0, trust_env=False)
            if resp.status_code == 200:
                ids = {m.get("id") for m in resp.json().get("data") or () if isinstance(m, dict)}
                if model_id in ids:
                    if handoff_dir and (handoff_dir / f"telemetry_{slot}.json").exists():
                        return handoff_dir / f"telemetry_{slot}.json"
                    return (handoff_dir / f"telemetry_{slot}.json") if handoff_dir else None
        except httpx.HTTPError:
            pass
        if not wait:
            print(f"[wait] Model {model_id!r} not live at {models_url} (--no-wait set); exiting 42.", flush=True)
            raise SystemExit(42)
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for Splash to serve {model_id!r} at {models_url}")
        time.sleep(15)


def _run_eval_cli(
    *,
    manifest: Path,
    output_dir: Path,
    base_url: str,
    model_id: str,
    max_turns: int = 16,
    extra_args: list[str] | None = None,
) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_eval.py"),
        "--backend",
        "local_mlx",
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output_dir),
        "--base-url",
        base_url,
        "--model",
        model_id,
        "--max-turns",
        str(max_turns),
        "--request-timeout",
        "300",
        "--resume",
        *(extra_args or ()),
    ]
    subprocess.run(cmd, check=True)


def assemble_and_write_report(
    *,
    output_dir: Path,
    manifest_path: Path,
    base_dir: Path,
    pilot_dir: Path,
    q8_dir: Path | None,
    q6_dir: Path | None,
    suite_b: dict[str, Any] | None = None,
    suite_c: dict[str, Any] | None = None,
    suite_d: dict[str, Any] | None = None,
) -> dict[str, Any]:
    suite_a: dict[str, Any] = {}
    if base_dir.exists() and pilot_dir.exists():
        suite_a["pilot_vs_base"] = compare_runs(base_dir, pilot_dir, manifest_path=manifest_path)
    if base_dir.exists() and q8_dir and (q8_dir / "outcomes.jsonl").exists():
        suite_a["q8_0_vs_base"] = compare_runs(base_dir, q8_dir, manifest_path=manifest_path)
    if base_dir.exists() and q6_dir and (q6_dir / "outcomes.jsonl").exists():
        suite_a["q6_k_vs_base"] = compare_runs(base_dir, q6_dir, manifest_path=manifest_path)
    if q8_dir and q6_dir and (q8_dir / "outcomes.jsonl").exists() and (q6_dir / "outcomes.jsonl").exists():
        suite_a["q6_k_vs_q8_0"] = compare_runs(q8_dir, q6_dir, manifest_path=manifest_path)

    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "suite_a": suite_a,
        "suite_b": suite_b or {},
        "suite_c": suite_c or {},
        "suite_d": suite_d or {},
    }
    paths = write_release_report(bundle, output_dir)
    return {"bundle": bundle, "paths": {k: str(v) for k, v in paths.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("./held_out_manifest.yaml"))
    parser.add_argument("--handoff-dir", type=Path, default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/release_eval_report")
    parser.add_argument("--base-dir", type=Path, default=ROOT / "runs/baseline_inkling2_mini_held_out")
    parser.add_argument("--pilot-dir", type=Path, default=ROOT / "runs/pilot_ergotamine_held_out")
    parser.add_argument("--q8-dir", type=Path, default=ROOT / "runs/phase5_ergotamine_q8_0_held_out_v0")
    parser.add_argument("--q6-dir", type=Path, default=ROOT / "runs/phase5_ergotamine_q6_k_held_out_v0")
    parser.add_argument("--slot", choices=("all", "ergotamine_q8_0", "ergotamine_q6_k", "base_inkling2_mini"), default="all")
    parser.add_argument("--model", default=None, help="Explicit model id override for single-slot runs.")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--skip-suite-b", action="store_true")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suite_b: dict[str, Any] = {}
    suite_c: dict[str, Any] = {}
    suite_d: dict[str, Any] = {}

    if args.report_only:
        res = assemble_and_write_report(
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            base_dir=args.base_dir,
            pilot_dir=args.pilot_dir,
            q8_dir=args.q8_dir,
            q6_dir=args.q6_dir,
        )
        print(json.dumps({"paths": res["paths"], "verdict": res["bundle"].get("release_gate")}, indent=2))
        return 0

    strat_manifest = args.output_dir / "stratified_30_manifest.yaml"
    if not strat_manifest.exists():
        build_stratified_manifest(args.manifest, args.base_dir, strat_manifest)

    slot_models = {
        "ergotamine_q8_0": args.model or "local/ergotamine-q8_0",
        "ergotamine_q6_k": args.model or "local/ergotamine-q6_k",
        "base_inkling2_mini": args.model or "thinkingmachines/Inkling-2-Mini",
    }
    slots_to_run = (
        ["ergotamine_q8_0", "ergotamine_q6_k", "base_inkling2_mini"] if args.slot == "all" else [args.slot]
    )
    d1_bench = ROOT / "eval/general_coding_microbench.json"

    for slot in slots_to_run:
        model_id = slot_models[slot]
        prefetch = ["ergotamine_q6_k"] if slot == "ergotamine_q8_0" and args.slot == "all" else []
        tele_file = _wait_for_model(
            handoff_dir=args.handoff_dir,
            slot=slot,
            model_id=model_id,
            base_url=args.base_url,
            prefetch_slots=prefetch,
            wait=not args.no_wait,
        )

        # Stage 1: Fail-fast Suite C (36 behavioral cases) + Suite D3 (4K/16K/32K) + D1
        with LocalMLXClient(model_id, base_url=args.base_url, timeout=180.0) as client:
            suite_c[slot] = run_behavioral_suite(
                client=client,
                output_dir=args.output_dir / f"suite_c_{slot}",
            )
            d1_res = run_d1_general_coding(
                client=client,
                bench_path=d1_bench,
                output_dir=args.output_dir / f"suite_d1_{slot}",
            )
        d3_res = run_d3_context_telemetry(
            base_url=args.base_url,
            model_id=model_id,
            output_dir=args.output_dir / f"suite_d3_{slot}",
            telemetry_file=tele_file,
        )
        suite_d[slot] = {"d1_general": d1_res, "d3_context": d3_res}

        # Stage 2: Headline Suite A (75-task unmodified v0 16-turn) for Q8_0 and Q6_K
        if slot == "ergotamine_q8_0":
            _run_eval_cli(manifest=args.manifest, output_dir=args.q8_dir, base_url=args.base_url, model_id=model_id)
            # Write interim report immediately after Q8_0 finishes!
            assemble_and_write_report(
                output_dir=args.output_dir,
                manifest_path=args.manifest,
                base_dir=args.base_dir,
                pilot_dir=args.pilot_dir,
                q8_dir=args.q8_dir,
                q6_dir=args.q6_dir,
                suite_b=suite_b,
                suite_c=suite_c,
                suite_d=suite_d,
            )
        elif slot == "ergotamine_q6_k":
            _run_eval_cli(manifest=args.manifest, output_dir=args.q6_dir, base_url=args.base_url, model_id=model_id)

        # Stage 3: Suite B ablations on stratified 30-task manifest
        if not args.skip_suite_b:
            cells = [
                ("b1_effort_low", 16, ["--reasoning-effort", "low"]),
                ("b2_aci", 16, ["--aci"]),
                ("b3_aci_commit_fork", 16, ["--aci", "--commit-fork-turn", "6", "--commit-fork-k", "3"]),
            ]
            if slot != "base_inkling2_mini":
                cells.append(("b4_32turn_aci", 32, ["--aci"]))
            suite_b[slot] = {}
            for cell_name, turns, flags in cells:
                cdir = args.output_dir / f"suite_b_{slot}_{cell_name}"
                _run_eval_cli(
                    manifest=strat_manifest,
                    output_dir=cdir,
                    base_url=args.base_url,
                    model_id=model_id,
                    max_turns=turns,
                    extra_args=flags,
                )
                suite_b[slot][cell_name] = summarize_eval_run(cdir, manifest_path=strat_manifest)

    final = assemble_and_write_report(
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        base_dir=args.base_dir,
        pilot_dir=args.pilot_dir,
        q8_dir=args.q8_dir,
        q6_dir=args.q6_dir,
        suite_b=suite_b,
        suite_c=suite_c,
        suite_d=suite_d,
    )
    print(json.dumps({"paths": final["paths"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
