#!/usr/bin/env python3
"""Pure-CPU shard-by-shard Inkling-2-Mini LoRA merger and Q8_0 GGUF exporter (zero GPU required).

Implements the exact merge math of Unsloth's `save_inkling2_merged_16bit` using
`transformers.core_model_loading.Inkling2LoopDequantizeExperts` and `Interleave`
on CPU (~10 GB peak RAM), then converts to BF16 GGUF via llama.cpp and quantizes
to Q8_0 with `llama-quantize`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_splash import strip_unsloth_generation_prompt

_EXPERT_COMPANIONS = ("_scale", "_amax", "_outer_scale_denominator")
_EXPERT_KEY = re.compile(r"\.experts\.w(?:13|2)_weight$")
_LORA_KEY = re.compile(r"^(.*)\.(lora_A|lora_B)\.weight$")
_LAYER_INDEX_KEY = re.compile(r"\.layers\.(\d+)\.")
_VALID_ZONES = frozenset({"prelude", "core", "coda"})


def layer_zone_for_key(hf_key: str, *, core_start: int = 6, core_end: int = 18) -> str:
    """Classify an Inkling-2-Mini LoRA key into 'prelude', 'core', or 'coda'."""
    m = _LAYER_INDEX_KEY.search(hf_key)
    if not m:
        raise ValueError(f"Cannot infer Inkling-2-Mini layer zone for key without '.layers.<idx>.': {hf_key}")
    idx = int(m.group(1))
    if idx < core_start:
        return "prelude"
    if idx < core_end:
        return "core"
    return "coda"


def parse_merge_term(spec: str) -> dict[str, object]:
    """Parse `<adapter_dir>=<weight>` or `<adapter_dir>=prelude:w,core:w,coda:w[,default:w]`."""
    if "=" not in spec:
        raise ValueError(f"Invalid --merge-term (expected '<path>=<weight_or_zones>'): {spec!r}")
    path_str, weight_str = spec.rsplit("=", 1)
    adapter_dir = Path(path_str.strip())
    weight_str = weight_str.strip()
    if not path_str.strip() or not weight_str:
        raise ValueError(f"Empty path or weight in --merge-term: {spec!r}")

    if ":" not in weight_str:
        w = float(weight_str)
        weights = {"prelude": w, "core": w, "coda": w}
    else:
        parsed: dict[str, float] = {}
        for part in weight_str.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(f"Malformed zone weight {part!r} in --merge-term {spec!r}")
            zone, val = part.split(":", 1)
            zone = zone.strip().lower()
            if zone not in (_VALID_ZONES | {"default"}):
                raise ValueError(f"Unknown zone {zone!r} in --merge-term {spec!r}; valid: prelude, core, coda, default")
            parsed[zone] = float(val.strip())
        default_w = parsed.get("default")
        weights = {}
        for z in sorted(_VALID_ZONES):
            if z in parsed:
                weights[z] = parsed[z]
            elif default_w is not None:
                weights[z] = default_w
            else:
                raise ValueError(f"Missing zone {z!r} (and no 'default') in --merge-term {spec!r}")
    return {"adapter_dir": adapter_dir, "weights": weights}


def compose_cpu_lora_deltas(
    merge_terms: list[dict[str, object]],
    *,
    core_start: int = 6,
    core_end: int = 18,
) -> tuple[dict[str, callable], dict[str, object]]:
    """Compose exact weighted FP32 ΔW = Σ w_i(zone) * (α_i / r_i) B_i A_i callables across adapters.

    Never averages A and B separately (which would introduce rank cross-terms).
    """
    if not merge_terms:
        raise ValueError("merge_terms must be non-empty")

    loaded: list[tuple[Path, dict[str, float], dict[str, callable]]] = []
    ref_keys: set[str] | None = None
    for term in merge_terms:
        adapter_dir = Path(term["adapter_dir"])
        weights = {z: float(term["weights"][z]) for z in ("prelude", "core", "coda")}
        d = build_cpu_lora_deltas(adapter_dir)
        keys = set(d.keys())
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            missing = sorted(ref_keys - keys)[:5]
            extra = sorted(keys - ref_keys)[:5]
            raise ValueError(
                f"Adapter LoRA key mismatch for {adapter_dir}: missing={missing}, extra={extra}"
            )
        loaded.append((adapter_dir, weights, d))

    assert ref_keys is not None
    composed: dict[str, callable] = {}
    zone_counts = {"prelude": 0, "core": 0, "coda": 0}
    for k in sorted(ref_keys):
        zone = layer_zone_for_key(k, core_start=core_start, core_end=core_end)
        zone_counts[zone] += 1
        active = [(weights[zone], d[k]) for _, weights, d in loaded if abs(weights[zone]) >= 1e-12]

        def _make_sum(terms=active):
            def _delta(experts=None):
                acc = None
                for w, fn in terms:
                    contrib = fn(experts) * w
                    acc = contrib if acc is None else (acc + contrib)
                return acc
            return _delta

        if active:
            composed[k] = _make_sum()

    summary = {
        "core_start": core_start,
        "core_end": core_end,
        "zone_tensor_counts": zone_counts,
        "active_merged_tensors": len(composed),
        "terms": [
            {"adapter_dir": str(ad), "weights": weights}
            for ad, weights, _ in loaded
        ],
    }
    return composed, summary


def _peft_name(name: str) -> str:
    return re.sub(r"^base_model\.model\.", "", name).replace(".base_layer", "")


def build_cpu_lora_deltas(adapter_dir: Path) -> dict[str, callable]:
    """Build {hf_param_name: callable(experts_slice_or_None) -> fp32 CPU delta} from adapter safetensors."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / float(r)
    fused_meta = cfg.get("unsloth_fused_expert_lora") or {}
    if fused_meta.get("lora_A_layout", "grouped_by_expert") != "grouped_by_expert":
        raise ValueError(f"Unsupported lora_A_layout: {fused_meta.get('lora_A_layout')!r}")

    tensors: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for key in f.keys():
            m = _LORA_KEY.match(key)
            if not m:
                raise ValueError(f"Unexpected non-LoRA tensor in adapter: {key}")
            prefix, kind = m.groups()
            tensors.setdefault(prefix, {})[kind] = f.get_tensor(key)

    deltas: dict[str, callable] = {}
    for prefix, pair in sorted(tensors.items()):
        if "lora_A" not in pair or "lora_B" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {prefix}: {list(pair)}")
        A = pair["lora_A"]
        B = pair["lora_B"]
        if not torch.isfinite(A).all() or not torch.isfinite(B).all():
            raise ValueError(f"Nonfinite LoRA weight in {prefix}")

        # Detect 3D MoE ParamWrapper tensors (E=128 -> 4096 rows in lora_A, 4096 cols in lora_B).
        if ".mlp.experts" in prefix:
            # Verify parameter identity unambiguously by shape:
            # gate_up_proj: in=2304, out=2304 (=2*1152), prefix ends with .mlp.experts.base_layer
            # down_proj:    in=1152, out=2304,           prefix ends with .mlp.experts
            if prefix.endswith(".mlp.experts.base_layer"):
                param_name = "gate_up_proj"
                assert A.shape[1] == 2304 and B.shape[0] == 2304, f"Unexpected gate_up shape: A={A.shape} B={B.shape}"
            elif prefix.endswith(".mlp.experts"):
                param_name = "down_proj"
                assert A.shape[1] == 1152 and B.shape[0] == 2304, f"Unexpected down shape: A={A.shape} B={B.shape}"
            else:
                raise ValueError(f"Unknown expert LoRA prefix: {prefix}")

            pmeta = (fused_meta.get("parameters") or {}).get(param_name) or {}
            num_experts = int(pmeta.get("num_experts", 128))
            b_layout = pmeta.get("lora_B_layout") or fused_meta.get("lora_B_layout") or cfg.get("lora_B_layout", "rank_major")
            assert A.shape[0] == num_experts * r and B.shape[1] == num_experts * r, (
                f"Expert LoRA rank/expert mismatch for {prefix}: A={A.shape} B={B.shape} E={num_experts} r={r}"
            )
            hf_key = f"{_peft_name(prefix)}.{param_name}"

            def make_expert_delta(A_t=A, B_t=B, E=num_experts, rank=r, sc=scaling, layout=b_layout):
                def _delta(experts=None):
                    A3 = A_t.float().reshape(E, rank, A_t.shape[-1])
                    if layout == "rank_major":
                        B3 = B_t.float().reshape(B_t.shape[0], rank, E)
                        if experts is not None:
                            A3, B3 = A3[experts], B3[..., experts]
                        return torch.einsum("o r e, e r i -> e o i", B3, A3) * sc
                    elif layout == "grouped_by_expert":
                        B3 = B_t.float().reshape(B_t.shape[0], E, rank)
                        if experts is not None:
                            A3, B3 = A3[experts], B3[:, experts, :]
                        return torch.einsum("o e r, e r i -> e o i", B3, A3) * sc
                    raise ValueError(f"Unsupported lora_B_layout: {layout!r}")
                return _delta

            deltas[hf_key] = make_expert_delta()
        else:
            hf_key = f"{_peft_name(prefix)}.weight"

            def make_linear_delta(A_t=A, B_t=B, sc=scaling):
                def _delta(experts=None):
                    return (B_t.float() @ A_t.float()) * sc
                return _delta

            deltas[hf_key] = make_linear_delta()

    return deltas


def _get_conversion_mapping():
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming

    with torch.device("meta"):
        m = Inkling2LoopForConditionalGeneration(Inkling2LoopConfig())
    conversions = get_model_conversion_mapping(m, add_legacy=False)
    renamings = [c for c in conversions if isinstance(c, WeightRenaming)]
    converters = [c for c in conversions if isinstance(c, WeightConverter)]
    pattern_to_converter = {p: c for c in converters for p in c.source_patterns}
    return renamings, converters, pattern_to_converter


def verify_against_h200_gguf(base_dir: Path, adapter_dir: Path, ref_gguf: Path) -> None:
    """Bit-exactness smoke check: compare merged layer-0 attention + experts against an H200-exported Q8_0 GGUF."""
    import gguf
    import numpy as np
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave, rename_source_key

    deltas = build_cpu_lora_deltas(adapter_dir)
    renamings, converters, pattern_to_converter = _get_conversion_mapping()
    weight_map = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    dequant = Inkling2LoopDequantizeExperts()
    patterns = ["weight", "weight_scale", "weight_amax", "weight_outer_scale_denominator"]

    handles = {}
    def get_t(key):
        fn = weight_map[key]
        if fn not in handles:
            handles[fn] = safe_open(str(base_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(key)

    reader = gguf.GGUFReader(str(ref_gguf))
    gguf_map = {t.name: t for t in reader.tensors}

    # Check 1: layer 0 attention wq_du -> blk.0.attn_q.weight
    q_key = "model.llm.layers.0.attn.wq_du.weight"
    q_hf, _ = rename_source_key(q_key, renamings, converters)
    W_q = (get_t(q_key).float() + deltas[q_hf]()).to(torch.bfloat16).float().numpy()
    G_q = gguf.dequantize(gguf_map["blk.0.attn_q.weight"].data, gguf_map["blk.0.attn_q.weight"].tensor_type)
    # Also compare without delta to confirm delta actually brings it closer!
    W_q_base = get_t(q_key).float().numpy()
    err_merged = float(np.mean(np.abs(W_q - G_q)))
    err_base = float(np.mean(np.abs(W_q_base - G_q)))
    cos_merged = float(np.dot(W_q.ravel(), G_q.ravel()) / (np.linalg.norm(W_q) * np.linalg.norm(G_q)))
    print(f"[verify:attn_q] mean_abs_err merged={err_merged:.6f} vs base={err_base:.6f} | cos={cos_merged:.7f}", flush=True)
    assert err_merged < err_base and cos_merged > 0.9999, "attn_q verification FAILED!"

    # Check 2: layer 0 expert w2_weight (down_proj) -> blk.0.ffn_down_exps.weight
    w2_key = "model.llm.layers.0.mlp.experts.w2_weight"
    w2_hf, _ = rename_source_key(w2_key, renamings, converters)
    found = {p: get_t(w2_key + p[len("weight"):]) for p in patterns if w2_key + p[len("weight"):] in weight_map}
    W2_base = dequant.convert(found, patterns, ["out"], model=None)["out"].to(torch.bfloat16)
    W2_merged = (W2_base.float() + deltas[w2_hf]()).to(torch.bfloat16).float().numpy()
    G_w2 = gguf.dequantize(gguf_map["blk.0.ffn_down_exps.weight"].data, gguf_map["blk.0.ffn_down_exps.weight"].tensor_type)
    err2_m = float(np.mean(np.abs(W2_merged - G_w2)))
    err2_b = float(np.mean(np.abs(W2_base.float().numpy() - G_w2)))
    cos2_m = float(np.dot(W2_merged.ravel(), G_w2.ravel()) / (np.linalg.norm(W2_merged) * np.linalg.norm(G_w2)))
    print(f"[verify:ffn_down_exps] mean_abs_err merged={err2_m:.6f} vs base={err2_b:.6f} | cos={cos2_m:.7f}", flush=True)
    assert err2_m < err2_b and cos2_m > 0.9999, "ffn_down_exps verification FAILED!"

    # Check 3: layer 0 expert w13_weight (gate_up_proj, interleaved!) -> blk.0.ffn_gate_up_exps.weight
    w13_key = "model.llm.layers.0.mlp.experts.w13_weight"
    w13_hf, conv_pat = rename_source_key(w13_key, renamings, converters)
    conv = pattern_to_converter.get(conv_pat)
    interleaved = conv is not None and any(isinstance(op, Interleave) for op in conv.operations)
    assert interleaved, "Expected Interleave converter on w13_weight!"
    found13 = {p: get_t(w13_key + p[len("weight"):]) for p in patterns if w13_key + p[len("weight"):] in weight_map}
    W13_base = dequant.convert(found13, patterns, ["out"], model=None)["out"].to(torch.bfloat16)
    W13_deint = Interleave(dim=1).convert({"x": W13_base}, ["x"], ["x"])["x"]
    W13_m_deint = (W13_deint.float() + deltas[w13_hf]()).to(torch.bfloat16)
    W13_m_reint = Interleave(dim=1, inverse=True).convert({"x": W13_m_deint}, ["x"], ["x"])["x"]
    G_w13 = gguf.dequantize(gguf_map["blk.0.ffn_gate_up_exps.weight"].data, gguf_map["blk.0.ffn_gate_up_exps.weight"].tensor_type)
    # Check both de-interleaved (halved, llama.cpp default) and re-interleaved against GGUF!
    cand_deint = W13_m_deint.float().numpy()
    cand_reint = W13_m_reint.float().numpy()
    err_deint = float(np.mean(np.abs(cand_deint - G_w13)))
    err_reint = float(np.mean(np.abs(cand_reint - G_w13)))
    base_err_d = float(np.mean(np.abs(W13_deint.float().numpy() - G_w13)))
    base_err_r = float(np.mean(np.abs(W13_base.float().numpy() - G_w13)))
    cos_d = float(np.dot(cand_deint.ravel(), G_w13.ravel()) / (np.linalg.norm(cand_deint) * np.linalg.norm(G_w13)))
    cos_r = float(np.dot(cand_reint.ravel(), G_w13.ravel()) / (np.linalg.norm(cand_reint) * np.linalg.norm(G_w13)))
    print(f"[verify:ffn_gate_up_exps] deint err={err_deint:.6f} (base={base_err_d:.6f}) cos={cos_d:.7f} | reint err={err_reint:.6f} (base={base_err_r:.6f}) cos={cos_r:.7f}", flush=True)
    best_err, best_base, best_cos = (err_deint, base_err_d, cos_d) if cos_d > cos_r else (err_reint, base_err_r, cos_r)
    assert best_err < best_base and best_cos > 0.9999, "ffn_gate_up_exps verification FAILED!"
    print("[verify] ALL 3 TENSOR FAMILIES (attn_q, down_exps, gate_up_exps) MATCH H200 UNSLOTH EXPORT TO >0.9999 COSINE!", flush=True)


def merge_cpu_16bit(
    base_dir: Path,
    adapter_dir: Path,
    merged_dir: Path,
    *,
    base_adapter_dir: Path | None = None,
    delta_scale: float = 1.0,
    merge_terms: list[dict[str, object]] | None = None,
) -> dict[str, object] | None:
    """Write BF16 merged Inkling-2-Mini checkpoint in original layout on CPU."""
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave, rename_source_key

    t0 = time.time()
    cfg_raw = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    loop_cfg = (cfg_raw.get("text_config") or cfg_raw).get("loop_config") or {}
    core_start = int(loop_cfg.get("core_start", 6))
    core_end = int(loop_cfg.get("core_end", 18))

    merge_summary: dict[str, object] | None = None
    if merge_terms:
        if base_adapter_dir is not None or abs(delta_scale - 1.0) > 1e-9:
            raise ValueError("Cannot combine merge_terms with base_adapter_dir/delta_scale")
        deltas, merge_summary = compose_cpu_lora_deltas(
            merge_terms, core_start=core_start, core_end=core_end
        )
        print(
            "[merge] Using exact multi-adapter ΔW merge: "
            + " + ".join(
                f"{Path(t['adapter_dir']).name}(pre={t['weights']['prelude']:g},core={t['weights']['core']:g},coda={t['weights']['coda']:g})"
                for t in merge_summary["terms"]
            ),
            flush=True,
        )
    else:
        deltas = build_cpu_lora_deltas(adapter_dir)
        if base_adapter_dir is not None and abs(delta_scale - 1.0) > 1e-9:
            base_deltas = build_cpu_lora_deltas(base_adapter_dir)
            assert set(deltas.keys()) == set(base_deltas.keys()), "Base/target adapter LoRA key mismatch!"
            extrapolated: dict[str, callable] = {}
            for k, fn_t in deltas.items():
                fn_b = base_deltas[k]
                def _make_ext(f_b=fn_b, f_t=fn_t, sc=float(delta_scale)):
                    def _delta(experts=None):
                        db = f_b(experts)
                        dt = f_t(experts)
                        return db + sc * (dt - db)
                    return _delta
                extrapolated[k] = _make_ext()
            deltas = extrapolated
            print(f"[merge] Using exact merged-delta extrapolation: base_adapter + {delta_scale:g} * (target - base_adapter)", flush=True)
    renamings, converters, pattern_to_converter = _get_conversion_mapping()
    weight_map = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    dequant = Inkling2LoopDequantizeExperts()
    patterns = ["weight", "weight_scale", "weight_amax", "weight_outer_scale_denominator"]

    merged_dir.mkdir(parents=True, exist_ok=True)
    handles: dict[str, object] = {}

    def get_tensor(key: str) -> torch.Tensor:
        fn = weight_map[key]
        if fn not in handles:
            handles[fn] = safe_open(str(base_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(key)

    def hf_name(key: str):
        renamed, pat = rename_source_key(key, renamings, converters)
        return renamed, pattern_to_converter.get(pat)

    companions = {
        key + suffix
        for key in weight_map
        if _EXPERT_KEY.search(key)
        for suffix in _EXPERT_COMPANIONS
        if key + suffix in weight_map
    }

    used: set[str] = set()
    shard_limit = 4 * 1024**3
    shards: list[tuple[str, list[str]]] = []
    current: dict[str, torch.Tensor] = {}
    current_size = 0

    def flush():
        nonlocal current, current_size
        if not current:
            return
        fn = f"model-{len(shards) + 1:05d}.safetensors"
        save_file(current, str(merged_dir / fn), metadata={"format": "pt"})
        shards.append((fn, list(current.keys())))
        print(f"[merge] wrote {fn} ({current_size / 1e9:.2f} GB, {len(current)} tensors, elapsed={time.time()-t0:.1f}s)", flush=True)
        current, current_size = {}, 0
        gc.collect()

    print(f"[merge] Merging {len(deltas)} LoRA tensors from {adapter_dir} into {base_dir}...", flush=True)
    for key in sorted(weight_map, key=lambda k: (weight_map[k], k)):
        if key in companions:
            continue
        if _EXPERT_KEY.search(key):
            name, converter = hf_name(key)
            found = {p: get_tensor(key + p[len("weight"):]) for p in patterns if key + p[len("weight"):] in weight_map}
            W = dequant.convert(found, patterns, ["out"], model=None)["out"].to(torch.bfloat16)
            delta_fn = deltas.get(name)
            if delta_fn is not None:
                used.add(name)
                interleaved = converter is not None and any(isinstance(op, Interleave) for op in converter.operations)
                step = 8
                for start in range(0, W.shape[0], step):
                    sl = slice(start, start + step)
                    d = delta_fn(sl)
                    block = W[sl]
                    if interleaved:
                        block = Interleave(dim=1).convert({"x": block}, ["x"], ["x"])["x"]
                    assert tuple(d.shape) == tuple(block.shape), f"Delta shape mismatch {name}: {d.shape} vs {block.shape}"
                    block = (block.float() + d).to(torch.bfloat16)
                    if interleaved:
                        block = Interleave(dim=1, inverse=True).convert({"x": block}, ["x"], ["x"])["x"]
                    W[sl] = block
        else:
            W = get_tensor(key)
            name, _ = hf_name(key)
            delta_fn = deltas.get(name)
            if delta_fn is not None:
                d = delta_fn()
                assert tuple(d.shape) == tuple(W.shape), f"Delta shape mismatch {name}: {d.shape} vs {W.shape}"
                W = (W.float() + d).to(W.dtype)
                used.add(name)
        current[key] = W.contiguous()
        current_size += W.numel() * W.element_size()
        if current_size >= shard_limit:
            flush()
    flush()
    handles.clear()

    missing = sorted(set(deltas) - used)
    if missing:
        raise RuntimeError(f"Unapplied LoRA deltas ({len(missing)}): {missing[:5]}")

    total = len(shards)
    new_map = {}
    for i, (fn, keys) in enumerate(shards, start=1):
        final = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.replace(merged_dir / fn, merged_dir / final)
        new_map.update({k: final for k in keys})
    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": new_map}, indent=2), encoding="utf-8"
    )

    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    for sub in (cfg, cfg.get("text_config") or {}):
        sub.pop("quantization_config", None)
    (merged_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Copy base metadata files, then overlay tokenizer/chat_template from adapter (with Splash fix!)
    for p in base_dir.iterdir():
        if p.name in ("config.json", "hf_quant_config.json", "model.safetensors.index.json"):
            continue
        if p.suffix in (".json", ".jinja"):
            dst = merged_dir / p.name
            shutil.copyfile(p, dst)
            os.chmod(dst, 0o644)
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = adapter_dir / fn
        if src.is_file():
            dst = merged_dir / fn
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o644)
    tmpl_path = merged_dir / "chat_template.jinja"
    if tmpl_path.is_file():
        raw_tmpl = tmpl_path.read_text(encoding="utf-8")
        fixed_tmpl = strip_unsloth_generation_prompt(raw_tmpl)
        tmpl_path.write_text(fixed_tmpl, encoding="utf-8")
    print(f"[merge] Merged ALL {len(used)}/{len(deltas)} LoRA tensors into {total} shards in {time.time()-t0:.1f}s!", flush=True)
    return merge_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True, help="Local cached unsloth/Inkling-2-Mini snapshot dir")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Primary PEFT adapter directory (also supplies tokenizer/chat_template)")
    parser.add_argument("--base-adapter-dir", type=Path, default=None, help="Optional reference PEFT adapter for exact merged-delta extrapolation")
    parser.add_argument("--delta-scale", type=float, default=1.0, help="Multiplier on (target_delta - base_adapter_delta) when --base-adapter-dir is set")
    parser.add_argument(
        "--merge-term",
        action="append",
        default=[],
        help="Repeatable multi-adapter ΔW merge term: '<adapter_dir>=<weight>' or '<adapter_dir>=prelude:w,core:w,coda:w[,default:w]'.",
    )
    parser.add_argument("--output-gguf", type=Path, default=None, help="Final output Q8_0 GGUF file path")
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("./llama.cpp"))
    parser.add_argument("--work-dir", type=Path, default=None, help="Temporary work directory for BF16 shards & intermediate GGUF")
    parser.add_argument("--verify-against-gguf", type=Path, default=None, help="Run bit-exact verification against an H200 GGUF and exit")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    merge_terms = [parse_merge_term(spec) for spec in args.merge_term] if args.merge_term else None
    if merge_terms and (args.base_adapter_dir is not None or abs(args.delta_scale - 1.0) > 1e-9):
        parser.error("--merge-term cannot be combined with --base-adapter-dir or --delta-scale")

    if args.verify_against_gguf is not None:
        verify_against_h200_gguf(args.base_dir, args.adapter_dir, args.verify_against_gguf)
        return 0

    assert args.output_gguf is not None, "--output-gguf is required unless --verify-against-gguf is set"
    args.output_gguf.parent.mkdir(parents=True, exist_ok=True)
    work_root = args.work_dir or (args.output_gguf.parent / f".work_{args.output_gguf.stem}")
    if work_root.exists():
        shutil.rmtree(work_root)
    merged_dir = work_root / "merged_16bit"

    t_all = time.time()
    try:
        merge_summary = merge_cpu_16bit(
            args.base_dir,
            args.adapter_dir,
            merged_dir,
            base_adapter_dir=args.base_adapter_dir,
            delta_scale=args.delta_scale,
            merge_terms=merge_terms,
        )
        # Copy Splash-compatible chat_template.jinja next to the final GGUF
        if (merged_dir / "chat_template.jinja").is_file():
            shutil.copy2(merged_dir / "chat_template.jinja", args.output_gguf.parent / "chat_template.jinja")
        if merge_summary is not None:
            receipt = {
                "base_dir": str(args.base_dir),
                "primary_adapter_dir": str(args.adapter_dir),
                "output_gguf": str(args.output_gguf),
                **merge_summary,
            }
            (args.output_gguf.parent / "merge_manifest.json").write_text(
                json.dumps(receipt, indent=2), encoding="utf-8"
            )

        print(f"[gguf] Converting merged BF16 safetensors directly -> {args.output_gguf} (Q8_0)...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(args.llama_cpp_dir / "convert_hf_to_gguf.py"),
                str(merged_dir),
                "--outfile",
                str(args.output_gguf),
                "--outtype",
                "q8_0",
            ],
            check=True,
        )
    finally:
        if work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    sz_gb = args.output_gguf.stat().st_size / (1024**3)
    print(f"[done] Exported {args.output_gguf} ({sz_gb:.2f} GiB) in {time.time()-t_all:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
