#!/usr/bin/env python3
"""Merge a trained Inkling-2-Mini PEFT LoRA adapter and export for Splash."""

import argparse
import json
import re
from pathlib import Path

_UNSLOTH_GEN_PROMPT_RE = re.compile(
    r"\n?\{%-?\s*if\s+add_generation_prompt\s*-?%\}\s*\{\{-?\s*\"<\|message_model\|>\"\s*-?\}\}\s*\{%-?\s*endif\s*-?%\}\s*$"
)
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def parse_zone_scales(spec: str | None) -> dict[str, float]:
    """Parse 'prelude=1.0,core=0.5,coda=1.25' into validated scale multipliers."""
    scales = {"prelude": 1.0, "core": 1.0, "coda": 1.0}
    if not spec:
        return scales
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected zone=scale pair, got {item!r}")
        zone, raw_val = item.split("=", 1)
        zone = zone.strip()
        if zone not in scales:
            raise ValueError(f"Unknown loop zone {zone!r}; expected prelude, core, or coda")
        val = float(raw_val.strip())
        if val < 0:
            raise ValueError(f"Zone scale must be >= 0, got {val}")
        scales[zone] = val
    return scales


def apply_zone_scales_to_adapter(model, scales: dict[str, float]) -> dict[str, int]:
    """Multiply PEFT lora_B weights per Inkling-2-Mini loop zone before merge/export."""
    counts = {"prelude": 0, "core": 0, "coda": 0}
    if all(v == 1.0 for v in scales.values()):
        return counts
    for name, param in model.named_parameters():
        if "lora_B" not in name:
            continue
        match = _LAYER_RE.search(name)
        idx = int(match.group(1)) if match else -1
        zone = "core" if 6 <= idx <= 17 else ("coda" if 18 <= idx <= 23 else "prelude")
        scale = scales[zone]
        if scale != 1.0:
            param.data.mul_(scale)
        counts[zone] += 1
    return counts


def strip_unsloth_generation_prompt(template: str) -> str:
    """Remove Unsloth's trailing add_generation_prompt block that breaks Splash parsing."""
    cleaned = _UNSLOTH_GEN_PROMPT_RE.sub("\n", template)
    return cleaned if template.endswith("\n") else cleaned.rstrip("\n")


def fix_tokenizer_chat_template(tokenizer) -> bool:
    """Strip Unsloth's incompatible generation prompt on both processor and inner tokenizer."""
    changed = False
    for owner in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        if owner is None:
            continue
        tmpl = getattr(owner, "chat_template", None)
        if isinstance(tmpl, str):
            fixed = strip_unsloth_generation_prompt(tmpl)
            if fixed != tmpl:
                owner.chat_template = fixed
                changed = True
    return changed


def build_export_plan(
    *,
    adapter: Path,
    output_dir: Path,
    export_format: str,
    quant: str,
    max_seq_length: int,
) -> dict:
    plan = {
        "adapter": str(adapter),
        "output_dir": str(output_dir),
        "format": export_format,
        "max_seq_length": max_seq_length,
        "loader": "unsloth.FastModel.from_pretrained",
    }
    if export_format == "gguf":
        plan["quantization_method"] = quant
        plan["save_method"] = "save_pretrained_gguf"
        plan["serve_hint"] = (
            f"splash serve --model local/ergotamine --model-dir {output_dir} "
            "--language-only --port 8000"
        )
    else:
        plan["save_method"] = "save_pretrained_merged(save_method='merged_16bit')"
        plan["serve_hint"] = (
            f"splash serve --model local/ergotamine --model-dir {output_dir} "
            "--language-only --port 8000"
        )
    return plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path, help="Trained PEFT adapter directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New export output directory")
    parser.add_argument(
        "--format",
        choices=("gguf", "merged_16bit"),
        default="gguf",
        help="Export format (Inkling-2 supports gguf and merged_16bit; merged_4bit is unsupported)",
    )
    parser.add_argument(
        "--quant",
        nargs="+",
        choices=("q4_k_m", "q6_k", "q8_0"),
        default=["q6_k"],
        help="One or more GGUF quantization methods when --format=gguf (default: q6_k)",
    )
    parser.add_argument("--max-seq-length", type=int, default=32768)
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override 4-bit base load (default: auto-detect from adapter_config.json)",
    )
    parser.add_argument(
        "--zone-scales",
        default=None,
        help="Optional per-zone lora_B multipliers before merge, e.g. prelude=1.0,core=0.5,coda=1.25",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print export plan without loading models")
    args = parser.parse_args(argv)
    zone_scales = parse_zone_scales(args.zone_scales)

    quant_list = list(args.quant) if isinstance(args.quant, (list, tuple)) else [args.quant]
    quant_arg = quant_list[0] if len(quant_list) == 1 else quant_list

    plan = build_export_plan(
        adapter=args.adapter,
        output_dir=args.output_dir,
        export_format=args.format,
        quant=quant_arg,
        max_seq_length=args.max_seq_length,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"Expected PEFT adapter_config.json in {args.adapter}")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    # Auto-detect BF16 vs 4-bit from adapter_config.json so BF16 LoRA merges cleanly in pure BF16.
    if args.load_in_4bit is None:
        adapter_cfg = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = str(adapter_cfg.get("base_model_name_or_path") or "").lower()
        load_in_4bit = "4bit" in base_id or "bnb" in base_id
    else:
        load_in_4bit = bool(args.load_in_4bit)

    import os

    import torch
    from unsloth import FastModel

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(args.adapter),
        max_seq_length=args.max_seq_length,
        load_in_4bit=load_in_4bit,
        dtype=torch.bfloat16,
    )
    if fix_tokenizer_chat_template(tokenizer):
        print("Stripped Unsloth add_generation_prompt suffix for Splash compatibility")
    if any(v != 1.0 for v in zone_scales.values()):
        counts = apply_zone_scales_to_adapter(model, zone_scales)
        print(f"Applied loop-zone lora_B scales {zone_scales} across {counts}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Guard against read-only (0444) HF-cache tokenizer.json breaking save_inkling2_merged_16bit.
    hf_cache_root = Path(os.environ["HF_HOME"]) if os.environ.get("HF_HOME") else (Path.home() / ".cache" / "huggingface")
    for root_dir in (args.adapter, hf_cache_root):
        if root_dir and root_dir.is_dir():
            for p in root_dir.rglob("tokenizer*.json"):
                try:
                    os.chmod(p, 0o644)
                except OSError:
                    pass
    if args.format == "gguf":
        model.save_pretrained_gguf(
            str(args.output_dir),
            tokenizer,
            quantization_method=quant_arg,
        )
    else:
        model.save_pretrained_merged(
            str(args.output_dir),
            tokenizer,
            save_method="merged_16bit",
        )
    tmpl = getattr(tokenizer, "chat_template", None) or getattr(
        getattr(tokenizer, "tokenizer", None), "chat_template", None
    )
    if isinstance(tmpl, str):
        (args.output_dir / "chat_template.jinja").write_text(tmpl, encoding="utf-8")
    print(f"Exported to {args.output_dir}")
    print(f"Serve on M5 Pro with:\n  {plan['serve_hint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
