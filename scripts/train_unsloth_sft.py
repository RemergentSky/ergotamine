"""Packed QLoRA training. GPU environment needs Unsloth, FlashAttention 2 and TRL
with pack_dataset(strategy="bfd") and the SFT padding-free data collator.
Install the project in the environment before launching this script.
"""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ergo_distill.format_dataset import (
    _CODE_ARTIFACT_SANITIZE,
    check_text,
    compute_assistant_loss_mask,
    read_jsonl,
    validate_messages,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Stage(StrictModel):
    learning_rate: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    epochs: Annotated[int, Field(gt=0)]


class Preference(Stage):
    beta: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    length_normalize: bool = False
    dpop_lambda: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    nll_alpha: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    anchor_nll_weight: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.20


class Config(StrictModel):
    model_name: Literal["unsloth/Inkling-2-Mini-unsloth-bnb-4bit", "unsloth/Inkling-2-Mini"]
    output_name: Literal["ergotamine", "ergotamine-pilot"]
    load_in_4bit: bool = True
    finetune_vision_layers: Literal[False] = False
    finetune_language_layers: Literal[True] = True
    finetune_attention_modules: Literal[True] = True
    finetune_mlp_modules: bool = True
    target_modules: list[str] | None = Field(default=None, min_length=1)
    lora_r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0, lt=1)
    loop_core_lr_scale: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    coda_lr_scale: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    edit_turn_weight: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    verbose_read_think_weight: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    warmup_ratio: Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)] = 0.05
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.01
    max_grad_norm: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    max_seq_length: int = Field(gt=1)
    packing: bool = True
    assistant_only_loss: Literal[True]
    bf16: Literal[True]
    gradient_checkpointing: Literal["unsloth"]
    lr_scheduler_type: Literal["cosine"]
    checkpoint_epochs: Literal[0.25, 0.5]
    save_adapter_only: Literal[True]
    save_total_limit: int = Field(default=2, gt=0)
    load_best_model_at_end: bool = True
    abort_on_nonfinite_grad: bool = False
    balanced_windows: bool = False
    strict_no_skips: bool = False
    gradient_accumulation_steps: int = Field(gt=0)
    seed: int
    sft: Stage
    dpo: Preference | None = None


def load_rows(path, stage):
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError("Dataset is empty")
    for row in rows:
        check_text(row, _CODE_ARTIFACT_SANITIZE)
        if not isinstance(row["task_id"], str) or not row["task_id"].strip():
            raise ValueError("Invalid task ID")
        if stage == "sft":
            messages = row["messages"]
            validate_messages(messages)
            mask = row["assistant_turn_mask"]
            if (
                not isinstance(mask, list)
                or len(mask) != len(messages)
                or not all(type(v) is bool for v in mask)
                or not any(mask)
                or any(flag and m["role"] != "assistant" for flag, m in zip(mask, messages, strict=True))
            ):
                raise ValueError("Incorrect assistant turn mask")
        else:
            row_kind = row.get("row_kind", "preference")
            if row_kind == "anchor":
                if row["prompt"]:
                    validate_messages(row["prompt"])
                    if row["prompt"][-1]["role"] not in ("user", "tool"):
                        raise ValueError("Anchor prompt must end with a user or tool message")
                    validate_messages(row["chosen"])
                    if row["chosen"][0]["role"] != "assistant":
                        raise ValueError("Invalid anchor completion")
                else:
                    validate_messages(row["chosen"])
                    if not any(m["role"] == "assistant" for m in row["chosen"]):
                        raise ValueError("Multi-turn anchor missing assistant turns")
            elif row_kind == "preference":
                validate_messages(row["prompt"])
                if row["prompt"][-1]["role"] not in ("user", "tool"):
                    raise ValueError("Preference prompt must end with a user or tool message")
                for key in ("chosen", "rejected"):
                    validate_messages(row[key])
                    if row[key][0]["role"] != "assistant":
                        raise ValueError("Invalid preference completion")
                if row["chosen"] == row["rejected"]:
                    raise ValueError("Identical preference completions")
            else:
                raise ValueError(f"Unknown DPO row_kind: {row_kind!r}")
    return rows


def prepare(stage):
    parser = argparse.ArgumentParser(description=f"Train the ergotamine {stage.upper()} adapter")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--val-dataset", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    if stage == "sft":
        parser.add_argument("--init-adapter", type=Path, default=None, help="Optional PEFT adapter to resume SFT from")
    if stage == "dpo":
        parser.add_argument("--sft-adapter", type=Path, help="Final SFT adapter directory")
    args = parser.parse_args()
    config = Config.model_validate(yaml.safe_load(args.config.read_text()))
    settings = getattr(config, stage)
    if settings is None:
        parser.error(f"Config lacks {stage} stage")
    if args.validate_config and not args.dataset and not args.dry_run:
        print("Config valid")
        return
    if not args.dataset:
        parser.error("--dataset is required")
    train = load_rows(args.dataset, stage)
    val = load_rows(args.val_dataset, stage) if args.val_dataset else []
    if {r["task_id"] for r in train} & {r["task_id"] for r in val}:
        raise ValueError("Task ID overlap between training and validation")
    if args.dry_run or args.validate_config:
        samples = []
        for row in train:
            if stage == "sft":
                samples.append(row["messages"])
            elif row.get("row_kind", "preference") == "anchor":
                samples.append(row["prompt"] + row["chosen"])
            else:
                samples.extend(row["prompt"] + row[k] for k in ("chosen", "rejected"))
        tokens = sum(math.ceil(len(json.dumps(s, ensure_ascii=False)) / 4) for s in samples)
        batches = math.ceil(tokens / config.max_seq_length) if stage == "sft" else len(train)
        steps = math.ceil(batches / config.gradient_accumulation_steps) * settings.epochs
        print(
            json.dumps(
                {
                    "train_rows": len(train),
                    "validation_rows": len(val),
                    "estimated_tokens": tokens,
                    "estimated_optimizer_steps": steps,
                    "estimate_basis": "4 serialized characters/token; assumes ideal SFT packing",
                }
            )
        )
        return
    if stage == "dpo" and not (
        args.sft_adapter and (args.sft_adapter / "adapter_config.json").is_file()
    ):
        parser.error("Training requires --sft-adapter from the SFT stage")
    output = args.output_dir or Path("checkpoints") / config.output_name / stage
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory")
    return config, train, val, output, args


def encode(
    tokenizer,
    messages,
    limit,
    *,
    completion_start=0,
    tools=None,
    reasoning_effort=None,
    assistant_turn_mask=None,
    strict_effort=False,
):
    """Prove each turn is an exact token prefix of the final template rendering.

    Reject templates that rewrite history, oversize examples and empty supervision.
    Assistant headers/terminators belong to their assistant turn.
    """
    # HF chat templates consume parsed function arguments. Preserve malformed
    # student strings so the rejected action still matches the recorded failure.
    messages = deepcopy(messages)
    for msg in messages:
        for call in msg.get("tool_calls", []):
            function = call["function"]
            raw_args = function.get("arguments")
            if isinstance(raw_args, str):
                parsed = None
                try:
                    parsed = json.loads(raw_args)
                except ValueError:
                    if "\\<REDACTED_" in raw_args:
                        try:
                            parsed = json.loads(raw_args.replace("\\<REDACTED_", "\\n<REDACTED_"))
                        except ValueError:
                            parsed = None
                if isinstance(parsed, str):
                    try:
                        parsed = json.loads(parsed)
                    except ValueError:
                        parsed = None
                if not isinstance(parsed, dict):
                    raise ValueError("Malformed tool call arguments JSON")
                function["arguments"] = parsed
            elif not isinstance(raw_args, dict):
                raise ValueError("Malformed tool call arguments JSON")

    tok = getattr(tokenizer, "tokenizer", tokenizer)

    def _apply(history, **extra):
        kwargs = {"tokenize": True, "add_generation_prompt": False, **extra}
        if tools:
            kwargs["tools"] = tools
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        try:
            return tok.apply_chat_template(history, **kwargs)
        except TypeError:
            if strict_effort and reasoning_effort is not None:
                raise
            kwargs.pop("reasoning_effort", None)
            return tok.apply_chat_template(history, **kwargs)

    def render(history):
        return _apply(history, return_dict=False)

    # Prefer native {% generation %} assistant masks when the template provides them
    # (e.g. Inkling-2-Mini), since multi-turn templates may strip historical reasoning.
    if completion_start == 0:
        try:
            native = _apply(messages, return_dict=True, return_assistant_tokens_mask=True)
        except TypeError:
            native = None
        if (
            hasattr(native, "get")
            and isinstance(native.get("input_ids"), list)
            and isinstance(native.get("assistant_masks"), list)
            and len(native["input_ids"]) == len(native["assistant_masks"])
            and any(native["assistant_masks"][1:])
        ):
            ids = native["input_ids"]
            if len(ids) > limit:
                raise ValueError("Trajectory exceeds max_seq_length; curate before training")
            masks = [int(bool(m)) for m in native["assistant_masks"]]
            if assistant_turn_mask is not None:
                assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
                if any(not assistant_turn_mask[i] for i in assistant_indices):
                    runs: list[tuple[int, int]] = []
                    run_start = None
                    for idx, flag in enumerate(masks):
                        if flag and run_start is None:
                            run_start = idx
                        elif not flag and run_start is not None:
                            runs.append((run_start, idx))
                            run_start = None
                    if run_start is not None:
                        runs.append((run_start, len(masks)))
                    if len(runs) != len(assistant_indices):
                        raise ValueError(
                            f"Cannot apply selective assistant_turn_mask: {len(runs)} spans != {len(assistant_indices)} assistant turns"
                        )
                    for (lo, hi), msg_idx in zip(runs, assistant_indices, strict=True):
                        if not assistant_turn_mask[msg_idx]:
                            for pos in range(lo, hi):
                                masks[pos] = 0
            labels = [tok_id if m else -100 for tok_id, m in zip(ids, masks, strict=True)]
            if all(label == -100 for label in labels[1:]):
                raise ValueError("No assistant prediction targets")
            return {"input_ids": ids, "labels": labels, "assistant_masks": masks}

    spans = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or i < completion_start:
            continue
        if assistant_turn_mask is not None and not assistant_turn_mask[i]:
            continue
        history = messages[:i]
        before = render(history) if history else []
        after = render(history + [message])
        # Some templates accept reasoning only as literal thinking tags. Detect
        # field support by rendering the same turn with the reasoning removed.
        if message.get("reasoning_content"):
            plain = dict(message)
            thought = plain.pop("reasoning_content")
            if render(history + [plain]) == after:
                plain["content"] = f"<think>{thought}</think>\n{plain['content']}"
                messages[i] = message = plain
                after = render(history + [message])
        if message.get("tool_calls"):
            plain = {k: v for k, v in message.items() if k != "tool_calls"}
            if render(history + [plain]) == after:
                raise ValueError("Chat template omitted tool calls")
        if after[: len(before)] != before:
            raise ValueError("Chat template rewrites history; cannot prove turn boundaries")
        if len(after) == len(before):
            raise ValueError("Chat template omitted assistant turn")
        spans.append((len(before), len(after)))
    ids = render(messages)
    if len(ids) > limit:
        raise ValueError("Trajectory exceeds max_seq_length; curate before training")
    # Historical assistant renderings can differ from last-turn renderings.
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant" and i >= completion_start:
            prefix = render(messages[: i + 1])
            if prefix != ids[: len(prefix)]:
                raise ValueError("Chat template rewrites history; cannot prove turn boundaries")
    labels = compute_assistant_loss_mask(ids, spans)
    if all(label == -100 for label in labels[1:]):
        raise ValueError("No assistant prediction targets")
    return {
        "input_ids": ids,
        "labels": labels,
        "assistant_masks": [int(label != -100) for label in labels],
    }


def load_model(config, adapter=None):
    import torch
    from unsloth import FastModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a BF16-capable CUDA GPU")
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(adapter or config.model_name),
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,
        dtype=torch.bfloat16,
        full_finetuning=False,
    )
    if adapter is None:
        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=config.finetune_vision_layers,
            finetune_language_layers=config.finetune_language_layers,
            finetune_attention_modules=config.finetune_attention_modules,
            finetune_mlp_modules=config.finetune_mlp_modules,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            use_gradient_checkpointing=config.gradient_checkpointing,
            random_state=config.seed,
        )
    elif not getattr(model, "peft_config", None):
        raise ValueError("Expected a PEFT adapter")
    FastModel.for_training(model, use_gradient_checkpointing=config.gradient_checkpointing)
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("No trainable adapter parameters")
    return model, tokenizer


def training_args(config, stage, output, size, has_val):
    from transformers import TrainingArguments

    settings = getattr(config, stage)
    steps = math.ceil(size / config.gradient_accumulation_steps)
    total_steps = max(1, math.ceil(steps * settings.epochs))
    warmup_steps = math.ceil(total_steps * config.warmup_ratio) if config.warmup_ratio > 0 else 0
    interval = max(1, math.ceil(steps * config.checkpoint_epochs))
    return TrainingArguments(
        output_dir=str(output),
        num_train_epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_steps=warmup_steps,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        prediction_loss_only=True,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        bf16=True,
        optim="adamw_8bit",
        seed=config.seed,
        report_to="none",
        remove_unused_columns=False,
        save_only_model=True,
        save_total_limit=config.save_total_limit,
        logging_steps=1,
        save_steps=interval,
        eval_steps=interval,
        eval_strategy="steps" if has_val else "no",
        load_best_model_at_end=has_val and config.load_best_model_at_end,
        metric_for_best_model="eval_loss" if (has_val and config.load_best_model_at_end) else None,
        greater_is_better=False,
    )


_EDIT_TOOLS = frozenset({"edit_file", "write_file", "edit", "write", "str_replace_editor"})
_READ_ONLY_TOOLS = frozenset({"read_file", "search_code", "list_files", "read", "grep", "glob"})
_FAIL_CUES = ('"passed": false', "test_failed", "failed", "assertionerror", "panicked", "error:")


def compute_phase_weights(
    messages: list[dict],
    assistant_masks: list[int],
    *,
    edit_turn_weight: float = 1.0,
    verbose_read_think_weight: float = 1.0,
    verbose_read_threshold: int = 350,
) -> list[float]:
    """Build per-token SFT phase weights emphasizing edit/recovery turns over long read-only stalls."""
    n = len(assistant_masks)
    if edit_turn_weight == 1.0 and verbose_read_think_weight == 1.0:
        return [1.0] * n

    # Locate contiguous assistant-mask spans (each corresponds to one assistant turn).
    runs: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(assistant_masks):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, n))

    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(runs) != len(assistant_indices):
        return [1.0] * n

    weights = [1.0] * n
    for (lo, hi), msg_idx in zip(runs, assistant_indices, strict=True):
        msg = messages[msg_idx]
        tool_names = [
            (tc.get("function") or {}).get("name") or "" for tc in (msg.get("tool_calls") or ())
        ]
        prev_failed = False
        if msg_idx > 0 and messages[msg_idx - 1].get("role") == "tool":
            prev_txt = str(messages[msg_idx - 1].get("content") or "").lower()
            prev_failed = any(cue in prev_txt for cue in _FAIL_CUES)

        is_edit_or_recovery = any(t in _EDIT_TOOLS for t in tool_names) or prev_failed
        is_pure_read = bool(tool_names) and all(t in _READ_ONLY_TOOLS for t in tool_names)

        if is_edit_or_recovery:
            for pos in range(lo, hi):
                weights[pos] = edit_turn_weight
        elif is_pure_read and (hi - lo) > verbose_read_threshold:
            for pos in range(lo + verbose_read_threshold, hi):
                weights[pos] = verbose_read_think_weight
    return weights


def build_zone_param_groups(model, base_lr: float, *, core_scale: float = 1.0, coda_scale: float = 1.0):
    """Group trainable LoRA parameters by Inkling-2-Mini loop zone (0-5, 6-17 looped, 18-23 coda)."""
    import re

    layer_re = re.compile(r"\.layers\.(\d+)\.")
    buckets = {"prelude": [], "core": [], "coda": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        match = layer_re.search(name)
        idx = int(match.group(1)) if match else -1
        if 6 <= idx <= 17:
            buckets["core"].append(param)
        elif 18 <= idx <= 23:
            buckets["coda"].append(param)
        else:
            buckets["prelude"].append(param)
    counts = {k: sum(p.numel() for p in v) for k, v in buckets.items()}
    print(
        f"[zone-lr] trainable params by zone: prelude={counts['prelude']:,} (1.0x), "
        f"core={counts['core']:,} ({core_scale}x), coda={counts['coda']:,} ({coda_scale}x)",
        flush=True,
    )
    groups = []
    for zone, scale in (("prelude", 1.0), ("core", core_scale), ("coda", coda_scale)):
        if buckets[zone]:
            groups.append({"params": buckets[zone], "lr": base_lr * scale})
    return groups


def make_zone_scaled_optimizer(trainer, config):
    """Shared AdamW8bit zone-scaled optimizer factory used by both SFT and DPO trainers."""
    if trainer.optimizer is None and (
        config.loop_core_lr_scale != 1.0 or config.coda_lr_scale != 1.0
    ):
        import bitsandbytes as bnb

        groups = build_zone_param_groups(
            trainer.model,
            trainer.args.learning_rate,
            core_scale=config.loop_core_lr_scale,
            coda_scale=config.coda_lr_scale,
        )
        trainer.optimizer = bnb.optim.AdamW8bit(
            groups,
            lr=trainer.args.learning_rate,
            weight_decay=trainer.args.weight_decay,
        )
        return trainer.optimizer
    return None


def inspect_grad_health(model) -> dict:
    """Compute exact FP64 pre-clip global grad norm and report any nonfinite trainable gradients."""
    import re
    import torch

    layer_re = re.compile(r"\.layers\.(\d+)\.")
    sq_sum = 0.0
    nonfinite = []
    grad_tensors = 0
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        grad_tensors += 1
        g = param.grad.detach()
        finite_mask = torch.isfinite(g)
        if not bool(finite_mask.all().item()):
            match = layer_re.search(name)
            idx = int(match.group(1)) if match else -1
            zone = "core" if 6 <= idx <= 17 else ("coda" if 18 <= idx <= 23 else "prelude")
            bad_count = int((~finite_mask).sum().item())
            nonfinite.append(
                {
                    "name": name,
                    "zone": zone,
                    "shape": list(g.shape),
                    "bad_count": bad_count,
                    "numel": int(g.numel()),
                }
            )
        else:
            sq_sum += float(g.double().pow(2).sum().item())
    return {
        "grad_tensors": grad_tensors,
        "fp64_global_norm": math.sqrt(sq_sum) if not nonfinite else float("nan"),
        "nonfinite": nonfinite,
    }


def compute_chunked_shifted_ce(
    base,
    fwd_inputs: dict,
    labels,
    *,
    loss_weights=None,
    num_items_in_batch=None,
    is_training: bool = True,
    chunk_size: int = 1024,
):
    """Exact active-token FP32 chunked CE with accumulation-window token normalization."""
    import torch
    import torch.nn.functional as F

    if labels is None:
        raise RuntimeError("compute_chunked_shifted_ce requires labels")
    if bool((labels[..., 0] != -100).any().item()):
        raise RuntimeError(
            "Expected labels[..., 0] == -100 so shifted active count matches Trainer num_items_in_batch"
        )
    outputs = base.model(**fwd_inputs, use_cache=False)
    hidden = outputs.last_hidden_state[..., :-1, :]
    shift_labels = labels[..., 1:]
    active = shift_labels != -100
    active_hidden = hidden[active]
    active_labels = shift_labels[active]
    if active_labels.numel() == 0:
        raise RuntimeError("Zero active shifted targets in microbatch")

    active_weights = (
        loss_weights[..., 1:].to(device=hidden.device, dtype=torch.float32)[active]
        if loss_weights is not None
        else torch.ones_like(active_labels, dtype=torch.float32)
    )
    total_weighted = torch.zeros((), device=hidden.device, dtype=torch.float32)
    softcap = getattr(base, "logit_softcap", None)
    final_softcap = getattr(getattr(base, "config", None), "final_logit_softcapping", None)
    for start in range(0, active_labels.numel(), chunk_size):
        end = start + chunk_size
        logits_chunk = base.lm_head(active_hidden[start:end]).float()
        if callable(softcap):
            logits_chunk = softcap(logits_chunk)
        elif isinstance(final_softcap, (int, float)) and final_softcap > 0:
            logits_chunk = torch.tanh(logits_chunk / float(final_softcap)) * float(final_softcap)
        per_tok = F.cross_entropy(logits_chunk, active_labels[start:end], reduction="none")
        total_weighted = total_weighted + (per_tok * active_weights[start:end]).sum()

    if is_training and num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            denom = num_items_in_batch.to(device=hidden.device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(num_items_in_batch), device=hidden.device, dtype=torch.float32)
        if float(denom.item()) <= 0.0:
            raise RuntimeError(f"Invalid non-positive num_items_in_batch={denom.item()}")
        loss = total_weighted / denom
    else:
        loss = total_weighted / active_weights.sum().clamp_min(1.0)
    return loss, outputs, float(total_weighted.detach().item()), int(active_labels.numel())


def build_balanced_window_order(sources: list[str], window_size: int, seed: int) -> list[int]:
    """Build per-epoch index order so every full accumulation window mixes behavioral & coding rows."""
    import random

    rng = random.Random(seed)
    behav_idx = [i for i, s in enumerate(sources) if "behavioral" in s]
    other_idx = [i for i, s in enumerate(sources) if "behavioral" not in s]
    rng.shuffle(behav_idx)
    rng.shuffle(other_idx)
    n_total = len(sources)
    n_windows = max(1, math.ceil(n_total / window_size))
    # Compute exact capacity of each window (full windows first, optional partial tail window last).
    caps = [window_size] * (n_total // window_size)
    rem = n_total % window_size
    if rem:
        caps.append(rem)
    windows: list[list[int]] = [[] for _ in range(n_windows)]
    # Distribute behavioral rows round-robin across windows respecting each window's capacity.
    w_cursor = 0
    for idx in behav_idx:
        while len(windows[w_cursor]) >= caps[w_cursor]:
            w_cursor = (w_cursor + 1) % n_windows
        windows[w_cursor].append(idx)
        w_cursor = (w_cursor + 1) % n_windows
    # Fill remaining slots with coding/retention rows.
    w_cursor = 0
    for idx in other_idx:
        while len(windows[w_cursor]) >= caps[w_cursor]:
            w_cursor = (w_cursor + 1) % n_windows
        windows[w_cursor].append(idx)
        w_cursor = (w_cursor + 1) % n_windows
    for w in windows:
        rng.shuffle(w)
    # Shuffle full windows only; keep any partial tail window at the end so 8-row alignment never drifts!
    full_windows = [w for w in windows if len(w) == window_size]
    tail_windows = [w for w in windows if len(w) < window_size]
    rng.shuffle(full_windows)
    return [i for w in (full_windows + tail_windows) for i in w]


def main():
    options = prepare("sft")
    if not options:
        return
    config, train, val, output, args = options
    model, tokenizer = load_model(config, getattr(args, "init_adapter", None))
    from datasets import Dataset
    from transformers import Trainer
    from trl import pack_dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    use_phase_weights = (
        config.edit_turn_weight != 1.0 or config.verbose_read_think_weight != 1.0
    )

    def pack(rows, split_name="train"):
        encoded = []
        skip_reasons: dict[str, int] = {}
        sources_kept: list[str] = []
        for row in rows:
            try:
                item = encode(
                    tokenizer,
                    row["messages"],
                    config.max_seq_length,
                    tools=row.get("tools"),
                    reasoning_effort=row.get("reasoning_effort"),
                    assistant_turn_mask=row.get("assistant_turn_mask"),
                )
                if use_phase_weights:
                    item["loss_weights"] = compute_phase_weights(
                        row["messages"],
                        item["assistant_masks"],
                        edit_turn_weight=config.edit_turn_weight,
                        verbose_read_think_weight=config.verbose_read_think_weight,
                    )
                encoded.append(item)
                sources_kept.append(str(row.get("source") or "unknown"))
            except ValueError as exc:
                msg_low = str(exc).lower()
                if "exceeds max_seq_length" in msg_low:
                    reason = "exceeds_max_seq_length"
                elif "malformed tool call" in msg_low:
                    reason = "malformed_tool_call"
                elif "over" in msg_low or "length" in msg_low:
                    reason = f"other_length:{str(exc)[:60]}"
                else:
                    raise
                if config.strict_no_skips:
                    raise ValueError(
                        f"[{split_name}] strict_no_skips rejected {row.get('task_id')}: {exc}"
                    ) from exc
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue
        skipped = sum(skip_reasons.values())
        if skipped:
            print(
                f"[{split_name}] Skipped {skipped}/{len(rows)} rows (max_seq_length={config.max_seq_length}): {skip_reasons}",
                flush=True,
            )
        if not encoded:
            raise ValueError(f"No {split_name} rows fit within max_seq_length={config.max_seq_length}")
        data = Dataset.from_list(encoded)
        if not config.packing:
            return data, sources_kept
        return pack_dataset(data, seq_length=config.max_seq_length, strategy="bfd"), sources_kept

    train, train_sources = pack(train, "train")
    val_ds, val_sources = pack(val, "val") if val else (None, [])
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    base_collator = DataCollatorForLanguageModeling(
        pad_token_id=text_tok.eos_token_id, padding_free=True
    )
    # Verify the installed TRL version honors both assistant masks and packed
    # sequence starts before allowing any optimizer step.
    probe = {
        "input_ids": [1, 2, 3, 4, 5],
        "labels": [-100, 2, 3, -100, 5],
        "assistant_masks": [0, 1, 1, 0, 1],
        "seq_lengths": [2, 3],
    }
    batch = base_collator([probe])
    if batch["labels"].tolist() != [[-100, 2, -100, -100, 5]] or batch["position_ids"].tolist() != [
        [0, 1, 0, 1, 2]
    ]:
        raise RuntimeError("Installed TRL collator failed packed assistant-label check")

    def collator(examples):
        import torch

        raw_weights = [ex.get("loss_weights") for ex in examples]
        stripped = [{k: v for k, v in ex.items() if k != "loss_weights"} for ex in examples]
        out = base_collator(stripped)
        if use_phase_weights and all(w is not None for w in raw_weights):
            flat = [val for seq in raw_weights for val in seq]
            if len(flat) == out["input_ids"].shape[-1]:
                out["loss_weights"] = torch.tensor([flat], dtype=torch.float32)
        return out

    from transformers import TrainerCallback

    class NonFiniteGradGuardCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if model is None:
                return control
            health = inspect_grad_health(model)
            if health["nonfinite"]:
                first = health["nonfinite"][0]
                msg = (
                    f"[grad-guard] step={state.global_step + 1} NONFINITE GRADIENTS detected in "
                    f"{len(health['nonfinite'])}/{health['grad_tensors']} tensors; first={first}"
                )
                print(msg, flush=True)
                if config.abort_on_nonfinite_grad:
                    raise RuntimeError(msg)
            else:
                print(
                    f"[grad-guard] step={state.global_step + 1} fp64_preclip_norm={health['fp64_global_norm']:.4f} "
                    f"({health['grad_tensors']} finite grad tensors)",
                    flush=True,
                )
            return control

    class BalancedWindowSampler:
        def __init__(self, sources: list[str], window_size: int, base_seed: int):
            self.sources = list(sources)
            self.window_size = window_size
            self.base_seed = base_seed
            self.epoch = 0

        def __iter__(self):
            order = build_balanced_window_order(self.sources, self.window_size, self.base_seed + self.epoch)
            self.epoch += 1
            return iter(order)

        def __len__(self):
            return len(self.sources)

    class ZoneScaledTrainer(Trainer):
        loss_is_scaled_for_ga = True

        def __init__(self, *t_args, train_sources=None, val_sources=None, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self.model_accepts_loss_kwargs = True
            self._train_sources = list(train_sources or ())
            self._val_sources = list(val_sources or ())
            self._eval_ce_sum = 0.0
            self._eval_tok_sum = 0
            self._eval_idx = 0
            self._eval_by_source: dict[str, list[float]] = {}

        def _get_train_sampler(self, train_dataset=None):
            if config.balanced_windows and not config.packing and self._train_sources:
                return BalancedWindowSampler(
                    self._train_sources, config.gradient_accumulation_steps, config.seed
                )
            return super()._get_train_sampler(train_dataset) if train_dataset is not None else super()._get_train_sampler()

        def create_optimizer(self):
            opt = make_zone_scaled_optimizer(self, config)
            return opt if opt is not None else super().create_optimizer()

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            self._eval_ce_sum = 0.0
            self._eval_tok_sum = 0
            self._eval_idx = 0
            self._eval_by_source = {}
            metrics = super().evaluate(
                eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix
            )
            if self._eval_tok_sum > 0:
                global_tok_loss = self._eval_ce_sum / self._eval_tok_sum
                metrics[f"{metric_key_prefix}_global_tok_loss"] = round(global_tok_loss, 6)
                src_summary = {
                    src: round(ce / max(1.0, tok), 4)
                    for src, (ce, tok) in sorted(self._eval_by_source.items())
                }
                print(
                    f"[eval-global] {metric_key_prefix}_global_tok_loss={global_tok_loss:.4f} "
                    f"(tokens={self._eval_tok_sum:,}) by_source={src_summary}",
                    flush=True,
                )
            return metrics

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss_weights = inputs.pop("loss_weights", None)
            import torch
            import torch.nn.functional as F

            labels = inputs.get("labels")
            fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            if hasattr(base, "model") and hasattr(base, "lm_head"):
                loss, outputs, ce_sum, tok_cnt = compute_chunked_shifted_ce(
                    base,
                    fwd_inputs,
                    labels,
                    loss_weights=loss_weights,
                    num_items_in_batch=num_items_in_batch,
                    is_training=model.training,
                )
                if not model.training:
                    self._eval_ce_sum += ce_sum
                    self._eval_tok_sum += tok_cnt
                    src = self._val_sources[self._eval_idx] if self._eval_idx < len(self._val_sources) else "unknown"
                    self._eval_idx += 1
                    bucket = self._eval_by_source.setdefault(src, [0.0, 0.0])
                    bucket[0] += ce_sum
                    bucket[1] += float(tok_cnt)
                return (loss, outputs) if return_outputs else loss

            if loss_weights is None:
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )

            outputs = model(**fwd_inputs)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_weights = loss_weights[..., 1:].to(device=logits.device, dtype=torch.float32).contiguous()
            mask = (shift_labels != -100).to(torch.float32)
            per_tok = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(shift_labels)
            weighted = per_tok * shift_weights * mask
            if model.training and num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(device=logits.device, dtype=torch.float32)
                    if isinstance(num_items_in_batch, torch.Tensor)
                    else torch.tensor(float(num_items_in_batch), device=logits.device, dtype=torch.float32)
                )
                loss = weighted.sum() / denom.clamp_min(1.0)
            else:
                loss = weighted.sum() / (shift_weights * mask).sum().clamp_min(1.0)
            return (loss, outputs) if return_outputs else loss

    trainer = ZoneScaledTrainer(
        model=model,
        args=training_args(config, "sft", output, len(train), bool(val)),
        train_dataset=train,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[NonFiniteGradGuardCallback()],
        train_sources=train_sources,
        val_sources=val_sources,
    )
    trainer.train()
    model.save_pretrained(output / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(output / "adapter")


if __name__ == "__main__":
    main()
