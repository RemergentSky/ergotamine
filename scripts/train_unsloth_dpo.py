"""Single-GPU DPO / DPOP+RPO-NLL + coding-anchor NLL starting from a trained SFT adapter.

Upgraded for Phase 5.4:
- Uses exact chunked active-token shifted FP32 cross-entropy (no full-vocab logit OOM,
  no dependence on opaque model auxiliary loss terms).
- Supports mixed preference pairs (`row_kind="preference"`) and coding-retention NLL anchors
  (`row_kind="anchor"`, weighted by `config.dpo.anchor_nll_weight`) with deterministic
  window interleaving when `config.balanced_windows=True`.
- Verifies exact shared-prompt token prefix equality between chosen & rejected branches and
  enforces zero silent skips when `config.strict_no_skips=True`.
- Enforces strict finiteness checks on cached reference scores, live scores, scalar chain-rule
  coefficients, losses, and pre-clip gradients (aborting before optimizer step on any NaN/Inf).
"""

from __future__ import annotations

import math

from train_unsloth_sft import (
    compute_chunked_shifted_ce,
    encode,
    inspect_grad_health,
    load_model,
    make_zone_scaled_optimizer,
    prepare,
    training_args,
)


def compute_branch_log_probability(policy, sequence: dict, *, length_normalize: bool):
    """Return exact shifted active-token log-probability via chunked FP32 lm_head."""
    labels = sequence["labels"]
    fwd_inputs = {k: v for k, v in sequence.items() if k != "labels"}
    base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        mean_ce, _, _, tok_cnt = compute_chunked_shifted_ce(
            base,
            fwd_inputs,
            labels,
            loss_weights=None,
            num_items_in_batch=None,
            is_training=False,  # mean over this branch's active shifted tokens
        )
        mean_lp = -mean_ce
        return mean_lp if length_normalize else (mean_lp * float(tok_cnt))

    result = policy(**sequence, use_cache=False)
    mean_lp = -result.loss.float()
    if length_normalize:
        return mean_lp
    return mean_lp * (labels[:, 1:] != -100).sum().to(mean_lp.dtype)


def dpo_loss_from_scalars(chosen, rejected, ref_chosen, ref_rejected, dpo_cfg):
    """Exact DPOP + chosen RPO-NLL scalar objective from branch log-probabilities."""
    import torch

    d_chosen = chosen - ref_chosen
    d_rejected = rejected - ref_rejected
    dpop_pen = dpo_cfg.dpop_lambda * torch.clamp(-d_chosen, min=0.0)
    margin = d_chosen - d_rejected - dpop_pen
    loss = -torch.nn.functional.logsigmoid(dpo_cfg.beta * margin)
    if dpo_cfg.nll_alpha > 0:
        loss = loss - dpo_cfg.nll_alpha * chosen
    return loss, margin


def build_interleaved_anchor_order(row_kinds: list[str], window_size: int, seed: int) -> list[int]:
    """Place coding anchors evenly across ALL accumulation windows (no anchor-free tail)."""
    import random

    rng = random.Random(seed)
    anchor_idx = [i for i, k in enumerate(row_kinds) if k == "anchor"]
    pref_idx = [i for i, k in enumerate(row_kinds) if k != "anchor"]
    rng.shuffle(anchor_idx)
    rng.shuffle(pref_idx)

    n_total = len(row_kinds)
    if n_total == 0:
        return []
    caps = [window_size] * (n_total // window_size)
    if n_total % window_size:
        caps.append(n_total % window_size)
    n_win = len(caps)
    windows: list[list[int]] = [[] for _ in range(n_win)]

    def _place_in_window(start_w: int, item: int) -> None:
        w = start_w % n_win
        while len(windows[w]) >= caps[w]:
            w = (w + 1) % n_win
        windows[w].append(item)

    if anchor_idx:
        n_anchors = len(anchor_idx)
        base_per_win, rem = divmod(n_anchors, n_win)
        cursor = 0
        for _ in range(base_per_win):
            for w in range(n_win):
                _place_in_window(w, anchor_idx[cursor])
                cursor += 1
        for pos in range(rem):
            target_w = (pos * n_win) // rem
            _place_in_window(target_w, anchor_idx[cursor])
            cursor += 1

    for p_i in pref_idx:
        for w in range(n_win):
            if len(windows[w]) < caps[w]:
                windows[w].append(p_i)
                break
    for w in windows:
        rng.shuffle(w)
    return [i for w in windows for i in w]


def encode_and_validate_dpo_row(tokenizer, row: dict, *, max_seq_length: int, strict_effort: bool = True) -> dict:
    """Encode a preference or anchor row and enforce exact shared-prompt prefix & zero-prefix-label guards."""
    row_kind = row.get("row_kind", "preference")
    prompt = row["prompt"]
    tools = row.get("tools")
    effort = row.get("reasoning_effort")
    out: dict = {"row_kind": row_kind, "task_id": row["task_id"]}

    branches = ("chosen",) if row_kind == "anchor" else ("chosen", "rejected")
    for key in branches:
        enc = encode(
            tokenizer,
            prompt + row[key],
            max_seq_length,
            completion_start=len(prompt),
            tools=tools,
            reasoning_effort=effort,
            strict_effort=strict_effort,
        )
        # Position 0 must never be supervised so shifted labels match non-(-100) count.
        if enc["assistant_masks"][0] != 0:
            raise ValueError(f"{row['task_id']}:{key}: position 0 unexpectedly supervised")
        if sum(enc["assistant_masks"][1:]) <= 0:
            raise ValueError(f"{row['task_id']}:{key}: zero active shifted targets")
        out[key] = enc

    if row_kind == "preference":
        c_mask = out["chosen"]["assistant_masks"]
        r_mask = out["rejected"]["assistant_masks"]
        c_start = c_mask.index(1)
        r_start = r_mask.index(1)
        if c_start != r_start or out["chosen"]["input_ids"][:c_start] != out["rejected"]["input_ids"][:r_start]:
            raise ValueError(
                f"{row['task_id']}: chosen/rejected prompt token prefixes diverge "
                f"(c_start={c_start}, r_start={r_start})"
            )
    return out


def collate_dpo_pairs(pairs: list[dict]) -> dict:
    """Collate a single preference or anchor row into device-ready tensors."""
    import torch

    (pair,) = pairs
    row_kind = pair.get("row_kind", "preference")
    batch: dict = {"row_kind": row_kind}
    branches = ("chosen",) if row_kind == "anchor" else ("chosen", "rejected")
    for key in branches:
        sequence = pair[key]
        tokens = torch.tensor([sequence["input_ids"]], dtype=torch.long)
        mask = torch.tensor([sequence["assistant_masks"]], dtype=torch.bool)
        batch[key] = {"input_ids": tokens, "labels": tokens.masked_fill(~mask, -100)}
    for ref_key in ("ref_chosen", "ref_rejected"):
        if ref_key in pair and pair[ref_key] is not None:
            batch[ref_key] = torch.tensor(float(pair[ref_key]), dtype=torch.float32)
    return batch


def _assert_finite_tensor(val, label: str) -> None:
    import torch

    if not bool(torch.isfinite(val).all().item()):
        raise RuntimeError(f"[dpo-guard] Nonfinite {label}: {val}")


def build_preference_trainer(
    *,
    model,
    config,
    train_dataset,
    eval_dataset,
    output_dir,
    row_kinds: list[str] | None = None,
    sequential_eval_order: bool = False,
):
    """Construct the audited two-pass PreferenceTrainer (shared by production training & H200 preflight)."""
    import torch
    from transformers import Trainer, TrainerCallback

    class NonFiniteGradGuardCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if model is None:
                return control
            health = inspect_grad_health(model)
            if health["nonfinite"]:
                msg = (
                    f"[dpo-grad-guard] step={state.global_step + 1} NONFINITE GRADIENTS in "
                    f"{len(health['nonfinite'])}/{health['grad_tensors']} tensors; first={health['nonfinite'][0]}"
                )
                print(msg, flush=True)
                if config.abort_on_nonfinite_grad:
                    raise RuntimeError(msg)
            else:
                print(
                    f"[dpo-grad-guard] step={state.global_step + 1} fp64_norm={health['fp64_global_norm']:.4f} "
                    f"({health['grad_tensors']} finite tensors)",
                    flush=True,
                )
            return control

    class InterleavedAnchorSampler:
        def __init__(self, kinds: list[str], window_size: int, base_seed: int):
            self.kinds = list(kinds)
            self.window_size = window_size
            self.base_seed = base_seed
            self.epoch = 0

        def __iter__(self):
            order = build_interleaved_anchor_order(self.kinds, self.window_size, self.base_seed + self.epoch)
            self.epoch += 1
            return iter(order)

        def __len__(self):
            return len(self.kinds)

    class PreferenceTrainer(Trainer):
        def __init__(self, *t_args, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self.model_accepts_loss_kwargs = False
            self._row_kinds = list(row_kinds or ())
            self._sequential_order = sequential_eval_order

        def _get_train_sampler(self, train_dataset=None):
            if self._sequential_order:
                from torch.utils.data import SequentialSampler

                return SequentialSampler(self.train_dataset)
            if config.balanced_windows and self._row_kinds:
                return InterleavedAnchorSampler(
                    self._row_kinds, config.gradient_accumulation_steps, config.seed
                )
            return super()._get_train_sampler(train_dataset) if train_dataset is not None else super()._get_train_sampler()

        def create_optimizer(self):
            opt = make_zone_scaled_optimizer(self, config)
            return opt if opt is not None else super().create_optimizer()

        def _prepare_dpo_inputs(self, inputs: dict) -> dict:
            device = self.model.get_input_embeddings().weight.device
            out = {"row_kind": inputs.get("row_kind", "preference")}
            for key in ("chosen", "rejected"):
                if key in inputs and inputs[key] is not None:
                    out[key] = {k: v.to(device) for k, v in inputs[key].items()}
            for ref_key in ("ref_chosen", "ref_rejected"):
                if ref_key in inputs and inputs[ref_key] is not None:
                    out[ref_key] = inputs[ref_key].to(device=device, dtype=torch.float32)
            return out

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            prepared = self._prepare_dpo_inputs(inputs)
            if prepared["row_kind"] == "anchor":
                chosen = compute_branch_log_probability(model, prepared["chosen"], length_normalize=True)
                _assert_finite_tensor(chosen, "anchor_chosen_lp")
                loss = config.dpo.anchor_nll_weight * (-chosen)
                _assert_finite_tensor(loss, "anchor_loss")
                return (loss, {"anchor_nll": (-chosen).detach()}) if return_outputs else loss

            chosen = compute_branch_log_probability(
                model, prepared["chosen"], length_normalize=config.dpo.length_normalize
            )
            rejected = compute_branch_log_probability(
                model, prepared["rejected"], length_normalize=config.dpo.length_normalize
            )
            _assert_finite_tensor(chosen, "chosen_lp")
            _assert_finite_tensor(rejected, "rejected_lp")
            loss, margin = dpo_loss_from_scalars(
                chosen, rejected, prepared["ref_chosen"], prepared["ref_rejected"], config.dpo
            )
            _assert_finite_tensor(loss, "dpo_loss")
            return (loss, {"margin": margin.detach()}) if return_outputs else loss

        def training_step(self, model, inputs, num_items_in_batch=None):
            # Two-pass chain-rule backward so chosen and rejected activation graphs are never
            # co-resident in VRAM. Explicitly verifies finiteness on every scalar and gradient!
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            prepared = self._prepare_dpo_inputs(inputs)
            ga = max(1, int(getattr(self, "current_gradient_accumulation_steps", config.gradient_accumulation_steps)))

            if prepared["row_kind"] == "anchor":
                with self.compute_loss_context_manager():
                    c_live = compute_branch_log_probability(model, prepared["chosen"], length_normalize=True)
                _assert_finite_tensor(c_live, "anchor_live_lp")
                loss_scalar = config.dpo.anchor_nll_weight * (-c_live)
                _assert_finite_tensor(loss_scalar, "anchor_loss")
                scaled = loss_scalar / float(ga)
                self.accelerator.backward(scaled)
                if config.abort_on_nonfinite_grad:
                    h = inspect_grad_health(model)
                    if h["nonfinite"]:
                        raise RuntimeError(f"[dpo-guard] Nonfinite grad after anchor backward: {h['nonfinite'][0]}")
                return scaled.detach()

            # Preference pair: pass 1 computes detached scalar logprobs & exact scalar chain-rule weights
            with torch.no_grad(), self.compute_loss_context_manager():
                c_val = compute_branch_log_probability(
                    model, prepared["chosen"], length_normalize=config.dpo.length_normalize
                ).detach().float()
                r_val = compute_branch_log_probability(
                    model, prepared["rejected"], length_normalize=config.dpo.length_normalize
                ).detach().float()
            _assert_finite_tensor(c_val, "detached_chosen_lp")
            _assert_finite_tensor(r_val, "detached_rejected_lp")
            ref_c = prepared["ref_chosen"]
            ref_r = prepared["ref_rejected"]
            _assert_finite_tensor(ref_c, "ref_chosen_lp")
            _assert_finite_tensor(ref_r, "ref_rejected_lp")

            c_leaf = c_val.clone().requires_grad_(True)
            r_leaf = r_val.clone().requires_grad_(True)
            loss_scalar, _ = dpo_loss_from_scalars(c_leaf, r_leaf, ref_c, ref_r, config.dpo)
            _assert_finite_tensor(loss_scalar, "dpo_loss_scalar")
            g_c, g_r = torch.autograd.grad(loss_scalar / float(ga), (c_leaf, r_leaf))
            _assert_finite_tensor(g_c, "grad_coeff_chosen")
            _assert_finite_tensor(g_r, "grad_coeff_rejected")

            if float(g_c.abs().item()) > 0.0:
                with self.compute_loss_context_manager():
                    c_live = compute_branch_log_probability(
                        model, prepared["chosen"], length_normalize=config.dpo.length_normalize
                    )
                _assert_finite_tensor(c_live, "live_chosen_lp")
                self.accelerator.backward(c_live * g_c.detach().to(c_live.dtype))
                del c_live
                if config.abort_on_nonfinite_grad:
                    h = inspect_grad_health(model)
                    if h["nonfinite"]:
                        raise RuntimeError(f"[dpo-guard] Nonfinite grad after chosen backward: {h['nonfinite'][0]}")

            if float(g_r.abs().item()) > 0.0:
                with self.compute_loss_context_manager():
                    r_live = compute_branch_log_probability(
                        model, prepared["rejected"], length_normalize=config.dpo.length_normalize
                    )
                _assert_finite_tensor(r_live, "live_rejected_lp")
                self.accelerator.backward(r_live * g_r.detach().to(r_live.dtype))
                del r_live
                if config.abort_on_nonfinite_grad:
                    h = inspect_grad_health(model)
                    if h["nonfinite"]:
                        raise RuntimeError(f"[dpo-guard] Nonfinite grad after rejected backward: {h['nonfinite'][0]}")

            return (loss_scalar.detach() / float(ga))

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            with torch.no_grad(), self.compute_loss_context_manager():
                loss, out = self.compute_loss(model, inputs, return_outputs=True)
                loss = loss.detach()
                _assert_finite_tensor(loss, "eval_loss")
                if "margin" in out:
                    m = float(out["margin"].item())
                    self._eval_margins.append(m)
                return loss, None, None

        def evaluate(self, *e_args, **e_kwargs):
            self._eval_margins = []
            metrics = super().evaluate(*e_args, **e_kwargs)
            if self._eval_margins:
                n = len(self._eval_margins)
                acc = sum(1 for m in self._eval_margins if m > 0.0) / n
                mean_m = sum(self._eval_margins) / n
                print(
                    f"[dpo-eval] step={self.state.global_step} pref_acc={acc:.3f} "
                    f"({sum(1 for m in self._eval_margins if m > 0.0)}/{n}) mean_margin={mean_m:+.4f}",
                    flush=True,
                )
            return metrics

    return PreferenceTrainer(
        model=model,
        args=training_args(config, "dpo", output_dir, len(train_dataset), eval_dataset is not None),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_dpo_pairs,
        callbacks=[NonFiniteGradGuardCallback()],
    )


def cache_reference_dataset(model, tokenizer, rows: list[dict], config, split_name: str = "train"):
    """Encode all rows and cache frozen initial policy logprobs in eval mode before Step 1."""
    import torch
    from datasets import Dataset

    model.eval()
    device = model.get_input_embeddings().weight.device
    pairs: list[dict] = []
    row_kinds: list[str] = []
    skip_reasons: dict[str, int] = {}

    encoded: list[dict] = []
    for row in rows:
        try:
            pair = encode_and_validate_dpo_row(
                tokenizer, row, max_seq_length=config.max_seq_length, strict_effort=True
            )
        except ValueError as exc:
            if config.strict_no_skips:
                raise ValueError(
                    f"[dpo:{split_name}] strict_no_skips rejected {row.get('task_id')}: {exc}"
                ) from exc
            reason = str(exc)[:60]
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            continue
        encoded.append(pair)

    with torch.no_grad():
        # Warm up FlexAttention/TorchDynamo on up to 3 distinct sequence lengths so dynamic-shape
        # compilation settles before caching row 0 (eliminating static-vs-dynamic kernel drift).
        seen_lens: set[int] = set()
        for pair in encoded:
            if pair["row_kind"] != "preference":
                continue
            c_len = len(pair["chosen"]["input_ids"])
            if c_len not in seen_lens:
                batch = collate_dpo_pairs([pair])
                c_dev = {k: v.to(device) for k, v in batch["chosen"].items()}
                _ = compute_branch_log_probability(model, c_dev, length_normalize=config.dpo.length_normalize)
                seen_lens.add(c_len)
                if len(seen_lens) >= 3:
                    break

        for pair in encoded:
            if pair["row_kind"] == "preference":
                batch = collate_dpo_pairs([pair])
                c_dev = {k: v.to(device) for k, v in batch["chosen"].items()}
                r_dev = {k: v.to(device) for k, v in batch["rejected"].items()}
                ref_c = compute_branch_log_probability(
                    model, c_dev, length_normalize=config.dpo.length_normalize
                )
                ref_r = compute_branch_log_probability(
                    model, r_dev, length_normalize=config.dpo.length_normalize
                )
                _assert_finite_tensor(ref_c, f"ref_chosen:{pair['task_id']}")
                _assert_finite_tensor(ref_r, f"ref_rejected:{pair['task_id']}")
                pair["ref_chosen"] = float(ref_c.item())
                pair["ref_rejected"] = float(ref_r.item())
            else:
                pair["ref_chosen"] = None
                pair["ref_rejected"] = None

            pairs.append(pair)
            row_kinds.append(pair["row_kind"])

    skipped = sum(skip_reasons.values())
    if skipped:
        print(f"[dpo:{split_name}] Skipped {skipped}/{len(rows)} rows: {skip_reasons}", flush=True)
    if not pairs:
        raise ValueError(f"No DPO {split_name} rows fit within max_seq_length={config.max_seq_length}")
    return Dataset.from_list(pairs), row_kinds


def main():
    options = prepare("dpo")
    if not options:
        return
    config, train, val, output, args = options
    model, tokenizer = load_model(config, args.sft_adapter)

    import torch

    train_ds, train_kinds = cache_reference_dataset(model, tokenizer, train, config, "train")
    val_ds, _ = cache_reference_dataset(model, tokenizer, val, config, "val") if val else (None, [])
    torch.cuda.empty_cache()
    model.train()

    trainer = build_preference_trainer(
        model=model,
        config=config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        output_dir=output,
        row_kinds=train_kinds,
    )
    trainer.train()
    model.save_pretrained(output / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(output / "adapter")


if __name__ == "__main__":
    main()
