"""Unit tests for Phase 5 training upgrades (#1 DPOP+RPO-NLL, #4 warmup/wd, #5 phase weights, #6 SWE-Swiss Swift)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

from ergo_distill.agent_loop import agent_tool_specs
from ergo_distill.sanitizer import SanitizeConfig

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase5_7b_configs_validate_all_fields() -> None:
    sft = _load("train_unsloth_sft", "scripts/train_unsloth_sft.py")
    for name in ("train_phase5_7_sft.yaml", "train_phase5_7b_ep2_sft.yaml"):
        raw = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        cfg = sft.Config.model_validate(raw)
        assert cfg.load_in_4bit is False
        assert cfg.target_modules is None
        assert cfg.max_grad_norm == 1.0
        assert cfg.loop_core_lr_scale == 0.45
        assert cfg.coda_lr_scale == 1.15


def test_compute_phase_weights_boosts_edit_and_recovery_and_damps_long_reads() -> None:
    sft = _load("train_unsloth_sft", "scripts/train_unsloth_sft.py")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
        # Turn 1: pure read-only, 400 tokens (>350 threshold)
        {"role": "assistant", "content": "thinking...", "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "code"},
        # Turn 2: edit_file, 20 tokens -> boosted to 2.5
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "edit_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "content": '{"passed": false, "stderr": "AssertionError"}'},
        # Turn 3: post-fail recovery, 15 tokens -> boosted to 2.5
        {"role": "assistant", "content": "fixing", "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]},
    ]
    masks = [0] * 10 + [1] * 400 + [0] * 10 + [1] * 20 + [0] * 10 + [1] * 15
    weights = sft.compute_phase_weights(
        messages,
        masks,
        edit_turn_weight=2.5,
        verbose_read_think_weight=0.4,
        verbose_read_threshold=350,
    )
    assert len(weights) == len(masks)
    # Turn 1: first 350 tokens at 1.0, trailing 50 at 0.4
    assert all(w == 1.0 for w in weights[10 : 10 + 350])
    assert all(w == 0.4 for w in weights[10 + 350 : 410])
    # Turn 2 (edit_file): all 20 tokens at 2.5
    assert all(w == 2.5 for w in weights[420:440])
    # Turn 3 (post-test-fail recovery): all 15 tokens at 2.5
    assert all(w == 2.5 for w in weights[450:465])


