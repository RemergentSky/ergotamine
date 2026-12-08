# Held-out evaluation

Phase 1 targets 75 fixed tasks across Python (30), Rust (25), and Swift (20).
Include short, 32K, and 64K contexts. Freeze prompts, starting workspaces,
and verification commands before the baseline. Use the same suite for the
baseline and candidate. Exclude these tasks and their variants, solutions,
and trajectories from training prompt selection, SFT, and DPO.

[The seed manifest](seed_manifest.yaml) contains three synthetic smoke
tasks with intentionally failing implementations. The fixtures have no
external package dependencies apart from their test tools. Keep smoke
results separate from Phase 1 benchmark results.

A trusted YAML or JSON manifest has a `name` and an `entries` list. Each
entry has a unique `task_id`, a `prompt`, a `difficulty` (`easy`,
`medium`, or `hard`), a `context_bucket` (`short`, `long_32k`, or
`long_64k`), a `source` (`public` or `sanitized_personal`), and a
verifier `task`. Relative `task.workspace` paths start at the manifest
directory. Tests run in Docker by default. Swift tasks that require Apple SDKs
can set `backend: macos_local` for verification on a dedicated macOS worker.

Load the manifest with `EvalSuiteManifest.load(path)` and pass it and a
solver callable to `run_eval_suite(manifest, solver, output_dir=...)`.
The solver accepts an entry and returns `SolverOutput`. Supply its final
`verification` if it already verified the submitted patch, and include
that verification time in `duration_seconds`. Otherwise, the runner verifies
the patch and adds the verification duration.

Use a separate output directory for each model and fixed suite. The runner
records completed cases in `outcomes.jsonl` and resumes by task ID. Cases
that record a verification failure count as completed. If a solver raises,
the run stops and retains its completed records. Set `resume=False` to rerun
every case when the suite or model changes.

`summary.json` reports pass@1 fractions, outcome counts and proportions,
arithmetic mean and median latency, tool errors per solver turn, total USD
cost, and arithmetic mean decode throughput over cases that reported it.
Compare two runs with the following command. Deltas are candidate minus
baseline and pass@1 deltas are in percentage points.

```sh
python -m ergo_distill.eval_runner compare baseline/summary.json candidate/summary.json
```

Run the smoke checks offline with `pytest -q tests/test_eval_runner.py`.
The Python smoke check applies a known-good diff to a disposable fixture
copy and executes its tests with the current Python environment.
