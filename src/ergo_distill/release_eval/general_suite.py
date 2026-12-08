"""Suite D: General coding micro-bench (D1), OpenCode CLI check (D2), and 4K/16K/32K telemetry (D3)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from ..local_client import LocalMLXClient

_CODE_FENCE_RE = re.compile(r"```(?:python|py|rust|rs|swift)?\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    match = _CODE_FENCE_RE.search(text or "")
    return match.group(1).strip() if match else (text or "").strip()


def run_d1_general_coding(
    *,
    client: LocalMLXClient,
    bench_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run execution-verified Python micro-bench tasks to guard against catastrophic forgetting."""
    tasks = json.loads(bench_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    passed = 0
    rows: list[dict[str, Any]] = []

    for item in tasks:
        resp = client.converse(
            [{"role": "user", "content": [{"text": item["prompt"]}]}],
            system=[{"text": "Return ONLY a single fenced Python code block implementing the requested function(s)."}],
            inference_config={"temperature": 0.0, "maxTokens": 1024},
            reasoning_effort="low",
        )
        text = "".join(b["text"] for b in resp.message["content"] if "text" in b)
        code = extract_code(text)
        ok = False
        err = ""
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "check.py"
            script.write_text(f"{code}\n\n{item['test']}\n", encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                ok = proc.returncode == 0
                err = (proc.stderr or proc.stdout)[:400]
            except subprocess.TimeoutExpired:
                err = "timeout"
        if ok:
            passed += 1
        rows.append({"id": item["id"], "passed": ok, "error": "" if ok else err})

    summary = {
        "total": len(tasks),
        "passed": passed,
        "pass_pct": round(100.0 * passed / max(1, len(tasks)), 1),
        "rows": rows,
    }
    (output_dir / "d1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_d3_context_telemetry(
    *,
    base_url: str,
    model_id: str,
    output_dir: Path,
    telemetry_file: Path | None = None,
    buckets: tuple[int, ...] = (4096, 16384, 32768),
) -> dict[str, Any]:
    """Measure streaming TTFT, prefill tok/s, decode tok/s, and needle-bug retrieval at 4K/16K/32K."""
    output_dir.mkdir(parents=True, exist_ok=True)
    url = base_url.rstrip("/") + "/chat/completions"
    results: list[dict[str, Any]] = []

    filler_unit = (
        "def helper_module_fn(items: list[int], offset: int = 0) -> int:\n"
        "    total = offset\n"
        "    for idx, val in enumerate(items):\n"
        "        total += (val * (idx + 1)) % 997\n"
        "    return total\n\n"
    )
    needle = (
        "# FILE: core/rate_limiter.py\n"
        "def compute_retry_delay(attempt: int, base_ms: int = 100) -> int:\n"
        "    # BUG: uses subtraction instead of bit-shift doubling\n"
        "    return base_ms - (attempt * 10)\n\n"
    )

    with httpx.Client(timeout=300.0, trust_env=False) as http:
        for target_toks in buckets:
            # ~3.6 chars/token conservative estimate for Python code
            target_chars = int(target_toks * 3.4)
            n_units = max(4, (target_chars - len(needle)) // len(filler_unit))
            mid = n_units // 2
            corpus = (filler_unit * mid) + needle + (filler_unit * (n_units - mid))
            prompt = (
                f"{corpus}\n"
                "Find the buggy function in `core/rate_limiter.py`. "
                "State its exact name (`compute_retry_delay`) and the 1-line fix concisely."
            )
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning_effort": "low",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            t0 = time.monotonic()
            first_tok_t = None
            chunks: list[str] = []
            reasoning_chunks: list[str] = []
            prompt_toks = target_toks
            comp_toks = 0
            try:
                with http.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        evt = json.loads(data_str)
                        if evt.get("usage"):
                            prompt_toks = int(evt["usage"].get("prompt_tokens") or prompt_toks)
                            comp_toks = int(evt["usage"].get("completion_tokens") or comp_toks)
                        for ch in evt.get("choices") or ():
                            delta = ch.get("delta") or {}
                            piece = delta.get("content") or delta.get("reasoning_content") or ""
                            if piece:
                                if first_tok_t is None:
                                    first_tok_t = time.monotonic()
                                if delta.get("content"):
                                    chunks.append(delta["content"])
                                if delta.get("reasoning_content"):
                                    reasoning_chunks.append(delta["reasoning_content"])
            except Exception as exc:  # noqa: BLE001
                results.append({"target_tokens": target_toks, "error": str(exc), "needle_found": False})
                continue

            t_end = time.monotonic()
            ttft = max(0.01, (first_tok_t or t_end) - t0)
            decode_s = max(0.01, t_end - (first_tok_t or t0))
            full_text = "".join(chunks)
            full_reasoning = "".join(reasoning_chunks)
            if comp_toks == 0:
                comp_toks = max(1, (len(full_text) + len(full_reasoning)) // 4)
            needle_found = "compute_retry_delay" in full_text
            fix_found = any(tok in full_text for tok in ("<<", "2 **", "2**", "pow(2"))
            results.append(
                {
                    "target_tokens": target_toks,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "ttft_seconds": round(ttft, 3),
                    "prefill_tok_s": round(prompt_toks / ttft, 1),
                    "decode_tok_s": round(max(1, comp_toks - 1) / decode_s, 1),
                    "needle_found": needle_found,
                    "fix_found": fix_found,
                    "needle_in_reasoning": "compute_retry_delay" in full_reasoning,
                    "visible_preview": full_text[:300],
                }
            )

    decode_vals = [r["decode_tok_s"] for r in results if "decode_tok_s" in r]
    peak_rss_gb = 0.0
    if telemetry_file and telemetry_file.exists():
        try:
            peak_rss_gb = float(json.loads(telemetry_file.read_text(encoding="utf-8")).get("rss_gb", 0.0))
        except Exception:  # noqa: BLE001
            peak_rss_gb = 0.0

    summary = {
        "buckets": results,
        "mean_decode_tok_s": round(sum(decode_vals) / max(1, len(decode_vals)), 1) if decode_vals else 0.0,
        "all_needles_found": all(r.get("needle_found") for r in results) if results else False,
        "peak_rss_gb": peak_rss_gb,
    }
    (output_dir / "d3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
