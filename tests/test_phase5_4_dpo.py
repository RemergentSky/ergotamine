"""Unit tests for Phase 5.4 Option A DPO config, anchor interleaving, and row validation."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_unsloth_dpo as dpo
import train_unsloth_sft as sft


def test_phase5_7b_dpo_config_validates():
    raw = yaml.safe_load((ROOT / "configs" / "train_phase5_7b_dpo.yaml").read_text(encoding="utf-8"))
    cfg = sft.Config.model_validate(raw)
    assert cfg.dpo is not None
    assert cfg.dpo.beta == 0.15
    assert cfg.dpo.anchor_nll_weight == 0.15
    assert cfg.dpo.learning_rate == 5.0e-6
    assert cfg.abort_on_nonfinite_grad is True
    assert cfg.strict_no_skips is True
    assert cfg.balanced_windows is True


def test_interleaved_anchor_order_spreads_16_anchors_across_32_windows():
    kinds = ["preference"] * 112 + ["anchor"] * 16
    order = dpo.build_interleaved_anchor_order(kinds, window_size=4, seed=54)
    assert sorted(order) == list(range(128))
    anchor_counts = [
        sum(1 for i in order[w : w + 4] if kinds[i] == "anchor")
        for w in range(0, 128, 4)
    ]
    assert sum(anchor_counts) == 16
    assert max(anchor_counts) == 1
    # Anchors should appear in every second window (windows 0, 2, 4, ..., 30)
    assert anchor_counts[::2] == [1] * 16
    assert anchor_counts[1::2] == [0] * 16


def test_interleaved_anchor_order_no_tail_starvation():
    # Regression for Phase 5.4c: 40 anchors across 52 windows previously packed 0..39 and starved 40..51.
    kinds = ["preference"] * 168 + ["anchor"] * 40
    order = dpo.build_interleaved_anchor_order(kinds, window_size=4, seed=55)
    assert sorted(order) == list(range(208))
    anchor_counts = [
        sum(1 for i in order[w : w + 4] if kinds[i] == "anchor")
        for w in range(0, 208, 4)
    ]
    assert len(anchor_counts) == 52
    assert sum(anchor_counts) == 40
    assert max(anchor_counts) == 1
    # Final 12 windows must receive proportional anchors (not 0!)
    assert sum(anchor_counts[-12:]) >= 9
    # No two consecutive windows should both be unanchored when 40/52 windows have anchors
    for a, b in zip(anchor_counts, anchor_counts[1:]):
        assert a + b >= 1


def test_interleaved_anchor_order_handles_partial_tail_and_excess_anchors():
    # Partial tail window (2 anchors across 10 rows, window_size=4 -> caps=[4,4,2])
    kinds = ["preference"] * 8 + ["anchor"] * 2
    order = dpo.build_interleaved_anchor_order(kinds, window_size=4, seed=1)
    assert sorted(order) == list(range(10))
    # More anchors than windows (10 anchors across 4 windows of size 4 -> caps=[4,4,4,4])
    kinds_dense = ["preference"] * 6 + ["anchor"] * 10
    order_dense = dpo.build_interleaved_anchor_order(kinds_dense, window_size=4, seed=2)
    assert sorted(order_dense) == list(range(16))
    counts = [
        sum(1 for i in order_dense[w : w + 4] if kinds_dense[i] == "anchor")
        for w in range(0, 16, 4)
    ]
    assert min(counts) == 2 and max(counts) == 3
