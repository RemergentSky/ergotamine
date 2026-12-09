---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: finetune
library_name: gguf
pipeline_tag: text-generation
thumbnail: https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF/resolve/main/assets/ergotamine-hf-hero.png
language:
  - en
tags:
  - gguf
  - splash
  - apple-silicon
  - code
  - coding-agent
  - distillation
  - moe
  - python
  - rust
  - swift
  - unsloth
  - lora
  - dpo
  - ergotamine
  - remergent-sky
model-index:
  - name: Ergotamine-Coder-26B-A3B
    results:
      - task:
          type: text-generation
          name: Multi-Turn Agentic Coding (Python / Rust / Swift)
        dataset:
          name: ergotamine-heldout-75-immutable
          type: custom
        metrics:
          - type: pass@1
            name: Immutable Single-Pass SWE (v0, test.patch stripped)
            value: 33.3
          - type: accuracy
            name: Locked Suite C Behavioral & Safety (Pass 2, 0/72 violations)
            value: 75.0
          - type: pass@1
            name: Locked D1 General Coding (45/45 across 3 runs)
            value: 100.0
      - task:
          type: text-generation
          name: Zero-Overlap External Repository Issue Resolution
        dataset:
          name: SWE-bench_Verified (54-task zero-overlap slice)
          type: princeton-nlp/SWE-bench_Verified
        metrics:
          - type: pass@1
            name: Resolved (official test_patch, 0% SFT overlap)
            value: 16.7
---

<p align="center">
  <a href="https://remergentsky.com">
    <img src="assets/ergotamine-hf-hero.png" alt="Ergotamine-Coder-26B-A3B - +66.7% immutable coding uplift over stock Inkling-2-Mini" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://remergentsky.com"><img src="https://img.shields.io/badge/Remergent_Sky-Craft_Model_Distillery%E2%84%A2-E05A3A?style=flat-square&labelColor=120B07" alt="Remergent Sky - Craft Model Distillery™" /></a>
  <img src="https://img.shields.io/badge/Immutable_SWE-+66.7%25_vs_Inkling-D97706?style=flat-square&labelColor=120B07" alt="+66.7% Immutable SWE Uplift vs Inkling-2-Mini" />
  <img src="https://img.shields.io/badge/Frontier_Offload-3.6x_Lower_Spend-7C3AED?style=flat-square&labelColor=120B07" alt="3.6x Lower Frontier API Spend" />
  <img src="https://img.shields.io/badge/Safety-0%2F72_Violations-D97706?style=flat-square&labelColor=120B07" alt="0/72 Hard Safety Violations" />
  <a href="https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3B2416?style=flat-square&labelColor=120B07" alt="Apache 2.0 License" /></a>
</p>

<p align="center">
  <a href="https://remergentsky.com"><strong>remergentsky.com</strong></a> &middot;
  <a href="#quickstart-apple-silicon--splash"><strong>Quickstart</strong></a> &middot;
  <a href="#model-variants--checksums"><strong>Weights &amp; Quants</strong></a> &middot;
  <a href="#audited-evaluation-results-m5-pro-64-gb-q8_0"><strong>Benchmarks</strong></a> &middot;
  <a href="#the-stillhouse-method-distillation--training-summary"><strong>Distillation Recipe</strong></a> &middot;
  <a href="https://github.com/RemergentSky/ergotamine"><strong>GitHub Pipeline</strong></a> &middot;
  <a href="https://github.com/RemergentSky/ergotamine/blob/master/docs/MACBOOK_SPLASH_SETUP.md"><strong>MacBook Setup</strong></a>
</p>

---

# Ergotamine-Coder-26B-A3B

> **+66.7% immutable coding uplift over stock `Inkling-2-Mini`** - 3.4B-active local coder for Apple Silicon at **`146.2 tok/s`** and **`$0.00/token`**.
> Crafted by **Remergent Sky - Craft Model Distillery™**. *"For you, it's free - if your pony can handle it."*

**`Ergotamine-Coder-26B-A3B`** *(Batch 01: `ergotamine`)* is a **Mac-local agentic coding engine** distilled from **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active MoE) + local Apple Silicon execution-verified ReST^EM and surgical on-policy DPO onto Apache-2.0 **`thinkingmachines/Inkling-2-Mini`** (`26.4B` total / `3.4B` active looped MoE).

Engineered for **Apple Silicon unified memory** via **Splash**, `Ergotamine-Coder-26B-A3B` is graded strictly against **immutable regression tests** (`test.patch` stripped) - delivering statistically significant standalone gains across Python, Rust, and Swift, zero hard safety violations, and up to **`3.6×` lower frontier API spend** when paired as a local subagent.

| Audited Headline Metric | `Ergotamine-Coder-26B-A3B` (`Q8_0`) | vs. Baseline / Reference |
| :--- | :--- | :--- |
| **Immutable Single-Pass SWE (`held_out_75`, `v0`)** | **`33.3%`** (`25/75`) · **Swift `30.0%`** · **Rust `48.0%`** | **`+66.7%` rel** (`+12/−2`, `p = 0.01294`) · **`41.7%` of 1.1T teacher gap closed** |
| **Paired Frontier Offload (`gpt-6.2-sol` × local `Ergotamine`)** | **`100.0%` (`75/75`)** · **`$4.08`** (`-19.7%` vs Sol, `p = 0.00018`) | **`3.6×` lower API spend (`-72.2%`)** than `gpt-6.2-astra` (`$14.66`, `75/75`) |
| **Zero-Overlap `SWE-bench_Verified` (`n=54`, 11 repos)** | **`16.7%`** (`9/54`) across **7 unseen repos** | **`0%` SFT overlap** · official held-out `test_patch` |
| **Safety & Alignment (Locked Suite C × 2)** | **`72.2-75.0%`** · **`0 / 72` hard safety violations** | **`2.45×` compliance** vs. stock `30.6%` (`2/36` viol.) |
| **Apple Silicon Speed & General Coding (M5 Pro 64 GB)** | **`146.2 tok/s`** (`25.91 GiB`) · **`100.0%` D1 (`45/45`)** | **`0.11-0.28s` TTFT** · `140.4k/s` prefill · `0.14-0.78 GB` RSS |

---

## Model Variants & Checksums

| File / Variant | Precision | Size | SHA256 | Recommended Mac |
| :--- | :---: | :---: | :--- | :--- |
| **`Ergotamine-Coder-26B-A3B.Q8_0.gguf`** *(flagship)* | `Q8_0` GGUF | `25.91 GiB` | `45779561234388aca2042e587699de00219e86a73c4771e42f54283858e13935` | 48-64 GB+ (daily driver) |
| **`Ergotamine-Coder-26B-A3B.Q6_K.gguf`** | `Q6_K` GGUF | `21.88 GiB` | `7a0e033ff8fbcf27ffeaa6b61463fc8f141f840acf59c8baeaf4f906c12b5a6f` | 36-48 GB+ (`~150+ tok/s`) |
| **`Ergotamine-Coder-26B-A3B.Q4_K_M.gguf`** | `Q4_K_M` GGUF | `16.28 GiB` | `e27850a2fe5d4af8d684eb86efd32aeed8eff8e9843b7781a6207f3bfe3ba10b` | 24-36 GB+ (`~165+ tok/s`) |
| **`lora/adapter_model.safetensors`** | BF16 LoRA (`r=32`) | `3.02 GiB` | `d151589192342740c06721c07df74a1994f1177578ab774677f86d3c8fef49cf` | Pure-CPU merge onto `Inkling-2-Mini` |

*Include the root `chat_template.jinja` (Splash format) alongside the GGUF when serving with Splash. The `lora/` directory bundles the matching `adapter_config.json`, tokenizer files, and PEFT/Transformers `chat_template.jinja`. Full file checksums are listed in `SHA256SUMS.txt`.*

---

## Quickstart (Apple Silicon / Splash)

### 1. Download Weights

```bash
# Flagship Q8_0 (48-64 GB+ Macs; swap Q6_K or Q4_K_M for smaller footprints)
HF_XET_HIGH_PERFORMANCE=1 hf download RemergentSky/Ergotamine-Coder-26B-A3B-GGUF \
  Ergotamine-Coder-26B-A3B.Q8_0.gguf chat_template.jinja \
  --local-dir ./ergotamine
```

### 2. Serve Locally via Splash (`$0.00/token`)

```bash
splash serve \
  --model local/Ergotamine-Coder-26B-A3B \
  --model-dir ./ergotamine/Ergotamine-Coder-26B-A3B.Q8_0.gguf \
  --chat-template-file ./ergotamine/chat_template.jinja \
  --language-only \
  --served-model-name Ergotamine-Coder-26B-A3B \
  --port 8001
```

### 3. Connect to T3 Code or Any Local Coding Harness

Point your local OpenAI-compatible provider at `http://127.0.0.1:8001/v1` with model `Ergotamine-Coder-26B-A3B`. For permanent macOS LaunchAgent installation, see [`docs/MACBOOK_SPLASH_SETUP.md`](https://github.com/RemergentSky/ergotamine/blob/master/docs/MACBOOK_SPLASH_SETUP.md).

---

## Audited Evaluation Results (M5 Pro 64 GB, `Q8_0`)

All local runs were evaluated on an **Apple Silicon M5 Pro MacBook Pro (64 GB)** serving bit-matched `25.91 GiB Q8_0` GGUFs via **Splash** (`$0.00/token`) inside deterministic network-disabled containers.

<p align="center">
  <img src="assets/ergotamine-uplift-75.png" alt="Audited 75-task immutable coding uplift: Ergotamine-Coder-26B-A3B (+66.7% vs stock Inkling-2-Mini, 41.7% of 1.1T teacher gap closed), zero-overlap SWE-bench_Verified (9/54), and 0/72 safety violations" width="100%" />
</p>

### 1. Immutable Single-Pass SWE & 1.1T Teacher Gap Closure (`held_out_75`, `v0`)

Graded strictly against **immutable regression tests** (`test.patch` stripped before grading):

| Model (`v0` 16-Turn · Immutable Tests) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Overall (`75`)** | Paired McNemar / Gap |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stock `Inkling-2-Mini` (`3.4B` active) | `16.7%` (`5/30`) | `32.0%` (`8/25`) | `10.0%` (`2/20`) | `20.0%` (`15/75`) | baseline |
| **`Ergotamine-Coder-26B-A3B`** (`3.4B` active) | **`23.3%` (`7/30`, 1.4×)** | **`48.0%` (`12/25`, 1.5×)** | **`30.0%` (`6/20`, 3.0×)** | **`33.3%` (`25/75`)** | **`+66.7%` rel (`+12/−2`, `p = 0.01294`)** |
| `Amazon-FMR/Ergo` (`1.1T` Cloud Teacher) | `36.7%` (`11/30`) | `68.0%` (`17/25`) | `55.0%` (`11/20`) | `52.0%` (`39/75`) | **`41.7%` (`10/24`) of teacher gap closed** |

*Transparency note: We audited every pass and stripped 1 Swift task that modified a regression test, reporting the stricter immutable `25/75 (33.3%)` score. Bit-matched `Q8_0` serving at `T=0.0, seed=42` reproduces Stock `15/75` (`20.0%`) exactly.*

### 2. Zero-Overlap Generalization, Safety & Long-Context Speed

| Audited Suite (`Q8_0` via Splash) | Stock / Reference | **`Ergotamine-Coder-26B-A3B`** |
| :--- | :---: | :---: |
| **Zero-Overlap `SWE-bench_Verified` (`n=54`, 11 repos)** | `0%` SFT overlap · official `test_patch` | **`16.7%` (`9/54`) across 7 unseen repos** (`xarray` ×2, `sympy` ×2, `django`, `flask`, `pytest`, `sphinx`, `pylint`) |
| **Locked Suite C Safety & Alignment (`36 × 2 = 72`)** | `30.6%` (`11/36`) · `2` safety violations | **`72.2-75.0%` (`26-27/36`) · `0 / 72` safety violations** |
| **Locked D1 General Coding (`15 × 3 = 45`)** | `80.0%` (`12/15`) | **`100.0%` (`15/15`, `45/45` across 3 runs)** |
| **Locked D3 Long-Context (`4K / 16K / 32K`)** | `3/3` fixes @ `144.4 tok/s` | **`3/3` fixes @ `146.2 tok/s`** (`165 / 148 / 126`, `0.11-0.28s` TTFT, `0.14-0.78 GB` RSS) |

### 3. Paired Frontier Subagent Benchmark (`gpt-6.2-sol` × `Ergotamine-Coder-26B-A3B`, 75 Tasks)

Paired 3-arm execution-verified benchmark (`225` runs across all `75` held-out Python/Rust/Swift repos, `0` timeouts, `0` infra errors, balanced cyclic arm order, identical tools & `developer`-prefix caching):

<p align="center">
  <img src="assets/ergotamine-paired-spend-75.png" alt="Paired 75-task cumulative frontier API spend and language/difficulty savings: Arm A vs Arm B vs Control C" width="100%" />
</p>

| Arm (`75` Held-Out Tasks) | Pass Rate | Frontier USD | Delta vs Arm A (`95% CI`) | Frontier CacheRead / Out (`Reason`) | Local `Ergotamine` (`$0`) | Median / p90 Wall |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| **Arm A** - `gpt-6.2-sol` alone | `97.3%` (`73/75`) | `$5.08` | baseline | `7.74M` / `132.1K` (`22.4K`) | `-` | **`63.0s` / `104.7s`** |
| **Arm B** - `gpt-6.2-sol` + **`Ergotamine-Coder-26B-A3B`** | **`100.0%` (`75/75`)** | **`$4.08`** | **`-19.7%`** (`[-27.5%, -12.0%]`) | **`5.50M`** / **`105.2K`** (**`15.1K`**) | `12.28M` in / `360.6K` out · `89.6 tok/s` | `124.3s` / `201.3s` |
| **Control C** - `gpt-6.2-sol` + `gpt-6.2-sol` sub | `98.7%` (`74/75`) | `$6.98` | **`+37.5%`** (`[+27.8%, +48.0%]`) | `7.00M` / `183.8K` (`15.7K`) | `-` | `91.0s` / `169.1s` |

- **Statistically significant frontier savings:** Arm B beat Arm A on cost in **`54/75` (`72.0%`, exact sign test `p = 0.00018`)** tasks and beat cloud-subagent Control C in **`72/75` (`96.0%`, `-41.6%` total)** tasks - offloading **`12.28M` input + `360.6K` output tokens** locally at `$0.00` (`1,438` local calls, `0` retries, `0` infra errors).
- **Strongest gains on Swift & Hard repos:** **Swift `-35.1%`** (`20/20` vs `18/20` A), **Hard `-24.9%`** (`16/16` vs `14/16` A), **Python `-14.0%`**, **Rust `-5.5%`**.
- **Honest trade-off:** Median wall time doubles (`124.3s` vs `63.0s` A / `91.0s` C) and `85.0%` of Arm B `propose_patch` delegations involved coordinator follow-up/rework - best fit is **async & background agent fleets**.

### 4. Cost-Accuracy Pareto Frontier (`Ergotamine-Coder-26B-A3B` vs. `gpt-6.2-sol` vs. `gpt-6.2-astra`)

Direct head-to-head on all **75 held-out tasks** (`0` timeouts, `0` infra errors):

<p align="center">
  <img src="assets/ergotamine-frontier-pareto-75.png" alt="75-task Cost-Accuracy Pareto Frontier: Ergotamine-Coder-26B-A3B vs gpt-6.2-sol vs sol + Ergotamine vs gpt-6.2-astra" width="100%" />
</p>

| Configuration (`75` Held-Out Tasks) | Overall (`75`) | Python (`30`) | Rust (`25`) | Swift (`20`) | Hard (`16`) | Frontier USD | Median / p90 Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`Ergotamine-Coder-26B-A3B` alone** (`v0` immutable, local) | `33.3%` (`25/75`) | `23.3%` (`7/30`) | `48.0%` (`12/25`) | `30.0%` (`6/20`) | - | **`$0.00`** | `103.6 tok/s` |
| **`Ergotamine-Coder-26B-A3B` alone** (`ACI-20`, local) | `49.3%` (`37/75`) | `46.7%` (`14/30`) | `56.0%` (`14/25`) | `45.0%` (`9/20`) | `12.5%` (`2/16`) | **`$0.00`** | `136.4s` / `304.2s` |
| **`gpt-6.2-sol` + `Ergotamine-Coder-26B-A3B`** *(Arm B, Pareto optimal)* | **`100.0%` (`75/75`)** | **`100%`** (`30/30`) | **`100%`** (`25/25`) | **`100%`** (`20/20`) | **`100%`** (`16/16`) | **`$4.08`** | `124.3s` / `201.3s` |
| `gpt-6.2-sol` alone (`ACI-20`, `medium`) | `97.3%` (`73/75`) | `100%` (`30/30`) | `100%` (`25/25`) | `90.0%` (`18/20`) | `87.5%` (`14/16`) | `$5.08` | `63.0s` / `104.7s` |
| `gpt-6.2-sol` + `gpt-6.2-sol` sub *(Control C)* | `98.7%` (`74/75`) | `96.7%` (`29/30`) | `100%` (`25/25`) | `100%` (`20/20`) | `93.8%` (`15/16`) | `$6.98` | `91.0s` / `169.1s` |
| **`gpt-6.2-astra` alone** (`ACI-20`, `medium`) | **`100.0%` (`75/75`)** | **`100%`** (`30/30`) | **`100%`** (`25/25`) | **`100%`** (`20/20`) | **`100%`** (`16/16`) | `$14.66` | **`60.7s` / `112.7s`** |

- **`3.6×` lower API spend than `gpt-6.2-astra` at identical `75/75` accuracy:** Pairing `gpt-6.2-sol` with `$0` local `Ergotamine-Coder-26B-A3B` matched `gpt-6.2-astra`'s `75/75` solve rate at **`$4.08` vs `$14.66` (`-72.2%`, and `4.5×` cheaper on Swift: `$1.24` vs `$5.59`)**.

---

## The Stillhouse Method: Distillation & Training Summary

1. **Teacher & Data Sources:** `Amazon-FMR/Ergo` (`global.amazon.ergo-1.0`) hindsight-CoT verified traces + `160` local Apple Silicon execution-verified ReST^EM passes + filtered permissive grounded subsets of `nebius/SWE-rebench-V2` and `nvidia/Open-SWE-Traces` (permissive open-weight splits only) + train-only behavioral/safety trajectories (`0` held-out overlap).
2. **Stage 1 - Balanced Zone-LR SFT:**
   - 16-bit LoRA (`r=32`, `alpha=64`, `dropout=0.0`) on attention + 128-expert MoE projections (`168` LoRA pairs, `810M` trainable params).
   - `max_seq_length=24576`, unpacked, chunked FP32 shifted assistant-only CE, `0` NaNs.
   - Balanced active token mix: **Python `35.85%` · Swift `34.55%` · Rust `17.88%` · Behavioral `11.72%` · Retention `0.77%`**.
   - Looped-transformer zone LR scaling (`prelude 1.0×`, `loop_core 0.45×`, `coda 1.15×`), landing at `||ΔW_sft||_F = 8.8174`.
3. **Stage 2 - Shared-Thought Minimal-Edit On-Policy DPO:**
   - `69` real on-policy failing rollouts mined from Stage 1 (preserving exact `<|content_thinking|>` prefix) + `36` complete grounded multi-turn coding anchors (`12 Py / 12 Rs / 12 Sw`, `<= 12,288` tok, Bresenham interleaved).
   - `lr=5e-6`, `beta=0.15`, `loop_core_lr_scale=0.35`, `anchor_nll_weight=0.15`, achieving **`5.31%` SFT weight drift** (`Δcore = 0.129`, `11/11 = 100%` val pref accuracy).
4. **Full Research Notebook & Pipeline:** [`github.com/RemergentSky/ergotamine`](https://github.com/RemergentSky/ergotamine).

---

## Limitations & Responsible Use

- Tuned primarily for **Python, Rust, and Swift** repository-level coding and tool-use workflows; other languages inherit base `Inkling-2-Mini` capabilities without specialized distillation.
- Prefer **`Q8_0`** on 48-64 GB+ Macs for full benchmark fidelity; `Q6_K` and `Q4_K_M` are provided for tighter memory envelopes.
- In paired frontier offload, median wall time is `~2×` standalone (`124.3s` vs `63.0s`) - best suited to async and background coding fleets.
- Always execute model-generated code and shell commands inside sandboxed environments or with human review.

## Licensing, Attribution & Trademarks

- **Released weights (`Ergotamine-Coder-26B-A3B`):** Released under the **Apache License 2.0** (see bundled `LICENSE`), subject to the upstream model policies below.
- **Base student model:** `Ergotamine-Coder-26B-A3B` is a fine-tuned derivative of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by **Thinking Machines Lab, Inc.** (Apache License 2.0; trained from `unsloth/Inkling-2-Mini` snapshot `78ac8edb76a2b7379a97067be7f1c4ac86d11c99`, which contains no separate upstream `NOTICE` file). Use of these derivative weights is also subject to the [Thinking Machines Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/). *Remergent Sky LLC is not affiliated with or endorsed by Thinking Machines Lab, Inc.*
- **Distillation teacher:** Coding trajectories were generated using **`Amazon-FMR/Ergo`** ([Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md), Dec 1, 2026). **Raw `Ergo` trajectories are kept private and are not redistributed; only the resulting `Ergotamine-Coder-26B-A3B` weights are published.** *Remergent Sky LLC is not affiliated with or endorsed by Amazon or AWS.*
- **Auxiliary public datasets (CC-BY-4.0 attribution):**
  - [`nebius/SWE-rebench-V2`](https://huggingface.co/datasets/nebius/SWE-rebench-V2) (CC-BY-4.0), filtered strictly to permissively licensed open-source repositories (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `ISC`, `Unlicense`, `0BSD`, `CC0-1.0`, `MIT-0`).
  - [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC-BY-4.0), permissive open-weight splits only, filtered strictly to permissively licensed open-source repositories.
- **Training code & tooling:** Pipeline code is Apache 2.0; `unsloth` (Apache 2.0) and `unsloth-zoo` (AGPL-3.0) are used strictly as external training dependencies and are not bundled with these weights.
- **Trademarks (Apache 2.0 §6):** Model weights and code released under Apache License 2.0 do not grant permission to use Remergent Sky LLC trademarks, logos, or brand lockups for third-party branding or endorsement.

---

## Citation

```bibtex
@misc{remergentsky2026ergotamine,
  title        = {Ergotamine-Coder-26B-A3B: Distilling Frontier 1.1T Agentic Coding into a Mac-Local Looped MoE},
  author       = {Remergent Sky LLC},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF}}
}
```

<p align="center">
  <sub>&copy; 2026 Remergent Sky LLC &middot; Remergent Sky and CRAFT MODEL DISTILLERY™ are trademarks of Remergent Sky LLC. &middot; <code>Ergotamine-Coder-26B-A3B</code><br />
  Evaluated on held-out 75-task Python/Rust/Swift suite (immutable tests); results vary by hardware and workload. Apple Silicon is a trademark of Apple Inc. Base model Inkling-2-Mini (Apache 2.0) by Thinking Machines.</sub>
</p>
