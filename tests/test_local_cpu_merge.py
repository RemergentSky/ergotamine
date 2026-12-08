"""Unit tests for multi-adapter and zone-selective ΔW merging in export_local_cpu_gguf.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
save_file = safetensors_torch.save_file

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from export_local_cpu_gguf import (  # noqa: E402
    compose_cpu_lora_deltas,
    layer_zone_for_key,
    parse_merge_term,
)


def _write_synthetic_adapter(
    adapter_dir: Path,
    *,
    seed: int,
    r: int = 4,
    alpha: float = 8.0,
    b_layout: str = "rank_major",
    extra_key: bool = False,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Create a tiny valid Inkling-2-Mini LoRA adapter across prelude (L0), core (L6), and coda (L18)."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    E = 128
    tensors: dict[str, torch.Tensor] = {}
    raw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for layer_idx in (0, 6, 18):
        # Dense attention linear
        p_attn = f"base_model.model.model.language_model.layers.{layer_idx}.self_attn.q_proj.linear"
        A = torch.randn((r, 16), generator=g, dtype=torch.float32) * 0.1
        B = torch.randn((16, r), generator=g, dtype=torch.float32) * 0.1
        tensors[f"{p_attn}.lora_A.weight"] = A
        tensors[f"{p_attn}.lora_B.weight"] = B
        raw[f"model.language_model.layers.{layer_idx}.self_attn.q_proj.linear.weight"] = (A, B)

        # 3D MoE down_proj (in=1152, out=2304 -> keep real shapes only for layer 6 to stay fast? No, shapes are asserted!)
        # Actually use tiny exact test only on down_proj for layer 6? Wait: build_cpu_lora_deltas asserts 1152/2304.
        # On CPU, 128*4*1152 is only 589k floats (~2.3 MB) — super fast!
        p_exp = f"base_model.model.model.language_model.layers.{layer_idx}.mlp.experts"
        Ae = torch.randn((E * r, 1152), generator=g, dtype=torch.float32) * 0.05
        Be = torch.randn((2304, E * r), generator=g, dtype=torch.float32) * 0.05
        tensors[f"{p_exp}.lora_A.weight"] = Ae
        tensors[f"{p_exp}.lora_B.weight"] = Be
        raw[f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"] = (Ae, Be)

    if extra_key:
        p_extra = "base_model.model.model.language_model.layers.1.self_attn.k_proj.linear"
        tensors[f"{p_extra}.lora_A.weight"] = torch.zeros((r, 16))
        tensors[f"{p_extra}.lora_B.weight"] = torch.zeros((16, r))

    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    cfg = {
        "r": r,
        "lora_alpha": alpha,
        "lora_B_layout": b_layout,
        "unsloth_fused_expert_lora": {
            "lora_A_layout": "grouped_by_expert",
            "lora_B_layout": b_layout,
            "parameters": {"down_proj": {"num_experts": E, "lora_B_layout": b_layout}},
        },
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return raw


def test_layer_zone_for_key_boundaries():
    assert layer_zone_for_key("model.language_model.layers.0.self_attn.q_proj.linear.weight") == "prelude"
    assert layer_zone_for_key("model.language_model.layers.5.mlp.experts.down_proj") == "prelude"
    assert layer_zone_for_key("model.language_model.layers.6.self_attn.q_proj.linear.weight") == "core"
    assert layer_zone_for_key("model.language_model.layers.17.mlp.experts.gate_up_proj") == "core"
    assert layer_zone_for_key("model.language_model.layers.18.self_attn.o_proj.linear.weight") == "coda"
    assert layer_zone_for_key("model.language_model.layers.23.mlp.experts.down_proj") == "coda"
    with pytest.raises(ValueError, match="layer zone"):
        layer_zone_for_key("model.language_model.embed_tokens.weight")


def test_parse_merge_term_variants_and_errors():
    t1 = parse_merge_term("/tmp/a1=0.35")
    assert t1["adapter_dir"] == Path("/tmp/a1")
    assert t1["weights"] == {"prelude": 0.35, "core": 0.35, "coda": 0.35}

    t2 = parse_merge_term("/tmp/a2=-0.75")
    assert t2["weights"] == {"prelude": -0.75, "core": -0.75, "coda": -0.75}

    t3 = parse_merge_term("/tmp/a3=prelude:0.35,core:0.10,coda:0.35")
    assert t3["weights"] == {"prelude": 0.35, "core": 0.10, "coda": 0.35}

    t4 = parse_merge_term("/tmp/a4=core:0.10,default:0.35")
    assert t4["weights"] == {"prelude": 0.35, "core": 0.10, "coda": 0.35}

    with pytest.raises(ValueError):
        parse_merge_term("/tmp/no_equals")
    with pytest.raises(ValueError, match="Unknown zone"):
        parse_merge_term("/tmp/a=middle:0.5,default:0.1")
    with pytest.raises(ValueError, match="Missing zone"):
        parse_merge_term("/tmp/a=prelude:0.5,core:0.1")


def test_compose_cpu_lora_deltas_exact_delta_space_and_zones(tmp_path: Path):
    d1 = tmp_path / "a1"
    d2 = tmp_path / "a2"
    raw1 = _write_synthetic_adapter(d1, seed=11, r=4, alpha=8.0, b_layout="rank_major")
    raw2 = _write_synthetic_adapter(d2, seed=29, r=4, alpha=8.0, b_layout="rank_major")
    sc = 8.0 / 4.0

    terms = [
        parse_merge_term(f"{d1}=1.0"),
        parse_merge_term(f"{d2}=prelude:0.35,core:0.10,coda:-0.25"),
    ]
    composed, summary = compose_cpu_lora_deltas(terms)
    assert summary["zone_tensor_counts"] == {"prelude": 2, "core": 2, "coda": 2}
    assert summary["active_merged_tensors"] == 6

    expected_w2 = {0: 0.35, 6: 0.10, 18: -0.25}
    for layer_idx, w2 in expected_w2.items():
        # 1) Dense attention check: exact ΔW sum vs naive A/B average
        k_attn = f"model.language_model.layers.{layer_idx}.self_attn.q_proj.linear.weight"
        A1, B1 = raw1[k_attn]
        A2, B2 = raw2[k_attn]
        expected_delta = 1.0 * sc * (B1 @ A1) + w2 * sc * (B2 @ A2)
        got_delta = composed[k_attn]()
        torch.testing.assert_close(got_delta, expected_delta, atol=1e-5, rtol=1e-5)

        naive_ab = sc * ((B1 + w2 * B2) @ (A1 + w2 * A2))
        assert not torch.allclose(got_delta, naive_ab, atol=1e-3)

        # 2) Sliced 3D MoE expert check (rank_major, experts 0..4)
        k_exp = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
        Ae1, Be1 = raw1[k_exp]
        Ae2, Be2 = raw2[k_exp]
        sl = slice(0, 4)
        A1_3 = Ae1.reshape(128, 4, 1152)[sl]
        B1_3 = Be1.reshape(2304, 4, 128)[..., sl]
        A2_3 = Ae2.reshape(128, 4, 1152)[sl]
        B2_3 = Be2.reshape(2304, 4, 128)[..., sl]
        exp_expected = (
            1.0 * sc * torch.einsum("ore,eri->eoi", B1_3, A1_3)
            + w2 * sc * torch.einsum("ore,eri->eoi", B2_3, A2_3)
        )
        exp_got = composed[k_exp](sl)
        torch.testing.assert_close(exp_got, exp_expected, atol=1e-5, rtol=1e-5)


def test_compose_cpu_lora_deltas_rejects_key_mismatch(tmp_path: Path):
    d1 = tmp_path / "a1"
    d2 = tmp_path / "a2"
    _write_synthetic_adapter(d1, seed=1)
    _write_synthetic_adapter(d2, seed=2, extra_key=True)
    with pytest.raises(ValueError, match="key mismatch"):
        compose_cpu_lora_deltas([parse_merge_term(f"{d1}=1.0"), parse_merge_term(f"{d2}=0.3")])
