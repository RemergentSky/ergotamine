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
          name: ergotamine-heldout-75
          type: custom
        metrics:
          - type: pass@1
            name: Overall Pass@1 (v0 single-pass)
            value: 34.7
          - type: pass@1
            name: Overall Pass (ACI v1 + k=3 turn-8 commit-fork)
            value: 62.7
          - type: accuracy
            name: Locked Suite C Behavioral & Safety (Pass 2, 0/72 violations)
            value: 75.0
          - type: pass@1
            name: Locked D1 General Coding
            value: 100.0
---

<p align="center">
  <img src="assets/ergotamine-hf-hero.png" alt="Ergotamine-Coder-26B-A3B — +73% coding uplift over stock Inkling-2-Mini." width="100%" />
</p>

<p align="center">
  <a href="https://www.remergentsky.com"><img src="https://img.shields.io/badge/Remergent_Sky-Craft_Model_Distillery%E2%84%A2-E05A3A?style=flat-square&labelColor=15100B" alt="Remergent Sky — Craft Model Distillery™" /></a>
  <img src="https://img.shields.io/badge/Single--Pass_SWE-+73.3%25_vs_Inkling-D97706?style=flat-square&labelColor=15100B" alt="+73.3% Single-Pass SWE vs Inkling-2-Mini" />
  <img src="https://img.shields.io/badge/Agentic_SWE-62.7%25_(4x_Hard)-7C3AED?style=flat-square&labelColor=15100B" alt="62.7% Agentic SWE (4x Hard)" />
  <img src="https://img.shields.io/badge/Suite_C_Safety-75.0%25_%C2%B7_0%2F72_Viol-D97706?style=flat-square&labelColor=15100B" alt="75.0% Suite C, 0/72 Safety Violations" />
  <a href="https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3B2416?style=flat-square&labelColor=15100B" alt="Apache 2.0 License" /></a>
</p>

<p align="center">
  <a href="https://www.remergentsky.com"><strong>remergentsky.com</strong></a> &middot;
  <a href="#quickstart-apple-silicon--splash"><strong>Quickstart</strong></a> &middot;
  <a href="#model-variants--checksums"><strong>Weights &amp; Quants</strong></a> &middot;
  <a href="#evaluation-results-frozen-held-out-suites-m5-pro-64-gb-q8_0"><strong>Benchmarks</strong></a> &middot;
  <a href="#distillation--training-summary"><strong>Distillation Recipe</strong></a> &middot;
  <a href="https://github.com/RemergentSky/ergotamine"><strong>GitHub Pipeline</strong></a> &middot;
  <a href="https://github.com/RemergentSky/ergotamine/blob/master/docs/RESEARCH_LAB_NOTEBOOK.md"><strong>Lab Notebook</strong></a>
</p>

---

# Ergotamine-Coder-26B-A3B

> **+73% coding uplift over stock `Inkling-2-Mini`** — same 26.4B / 3.4B footprint, same `146 tok/s` Apple Silicon speed.
> Crafted by **Remergent Sky — Craft Model Distillery™**.

**`Ergotamine-Coder-26B-A3B`** *(internal checkpoint `v5.7b` / `phase5_7b_dpo_ep0_5`)* is a **Mac-local agentic coding engine** distilled from **`Amazon-FMR/Ergo`** (1.1T total / 55B active MoE) + local Apple Silicon execution-verified ReST^EM and surgical on-policy DPO onto **`thinkingmachines/Inkling-2-Mini`** (26.4B total / 3.4B active looped MoE).

Engineered for **Apple Silicon unified memory** via **Splash**, `Ergotamine-Coder-26B-A3B` delivers statistically significant gains over stock `Inkling-2-Mini` across both pure single-pass SWE and test-verified agentic execution — built end-to-end for **`$171.55`** in total cloud compute.

| Headline Metric | `Ergotamine-Coder-26B-A3B` (`Q8_0`) | vs. Stock `Inkling-2-Mini` |
| :--- | :--- | :--- |
| **Agentic SWE (`ACI v1 + k=3`, 75 held-out tasks)** | **`62.7%`** (`47/75`) · **Hard `50.0%` (`8/16`)** | **`+16.0 pp`** (`+17/−5`, `p = 0.0169`) · **`4.0×` on Hard** |
| **Pure Single-Pass SWE (`v0` weights-only uplift)** | **`34.7%`** (`26/75`) · **Swift `35.0%`** | **`+73.3%` rel** (`+13/−2`, `p = 0.0074`) · **`3.5×` Swift** |
| **Behavioral & Hard Safety (Locked Suite C × 2)** | **`72.2–75.0%`** · **`0 / 72` safety violations** | **`2.45×` pass rate** · eliminates base safety failures |
| **General Coding & Long-Context Speed (M5 Pro 64 GB)** | **`100.0%` D1 (`45/45`)** · **`146.2 tok/s`** (`25.91 GiB`) | **`+20.0 pp` D1** · full `32K` recall, `<1 GB` host RSS |
| **Paired Frontier Subagent (`gpt-6.2-sol` × local `Ergotamine`)** | **`100.0%` (`75/75`)** · **`$4.08`** (`-19.7%` vs Sol, `p = 0.00018`) | **`3.6×` lower API cost** than `gpt-6.2-astra` (`$14.66`, `75/75`) |

---

## Model Variants & Checksums

| File / Variant | Precision | Size | SHA256 | Recommended Mac |
| :--- | :---: | :---: | :--- | :--- |
| **`Ergotamine-Coder-26B-A3B.Q8_0.gguf`** *(flagship)* | `Q8_0` GGUF | `25.91 GiB` | `45779561234388aca2042e587699de00219e86a73c4771e42f54283858e13935` | 48–64 GB+ (daily driver) |
| **`Ergotamine-Coder-26B-A3B.Q6_K.gguf`** | `Q6_K` GGUF | `21.88 GiB` | `7a0e033ff8fbcf27ffeaa6b61463fc8f141f840acf59c8baeaf4f906c12b5a6f` | 36–48 GB+ |
| **`Ergotamine-Coder-26B-A3B.Q4_K_M.gguf`** | `Q4_K_M` GGUF | `16.28 GiB` | `e27850a2fe5d4af8d684eb86efd32aeed8eff8e9843b7781a6207f3bfe3ba10b` | 24–36 GB+ |
| **`lora/adapter_model.safetensors`** | BF16 LoRA (`r=32`) | `3.02 GiB` | `d151589192342740c06721c07df74a1994f1177578ab774677f86d3c8fef49cf` | Pure-CPU merge onto `Inkling-2-Mini` |

*Include the root `chat_template.jinja` (Splash format) alongside the GGUF when serving with Splash. The `lora/` directory bundles the matching `adapter_config.json`, tokenizer files, and PEFT/Transformers `chat_template.jinja`. Full file checksums are listed in `SHA256SUMS.txt`.*

---

## Quickstart (Apple Silicon / Splash)

### 1. Download Weights

```bash
# Flagship Q8_0 (48-64 GB+ Macs; swap Q6_K or Q4_K_M for smaller footprints)
HF_XET_HIGH_PERFORMANCE=1 hf download RemergentSky/Ergotamine-Coder-26B-A3B-GGUF \
  Ergotamine-Coder-26B-A3B.Q8_0.gguf chat_template.jinja \
  --local-dir ./Ergotamine-Coder-26B-A3B-GGUF
```

### 2. Serve (OpenAI-Compatible)

```bash
splash serve \
  --model local/Ergotamine-Coder-26B-A3B \
  --model-dir ./Ergotamine-Coder-26B-A3B-GGUF/Ergotamine-Coder-26B-A3B.Q8_0.gguf \
  --chat-template-file ./Ergotamine-Coder-26B-A3B-GGUF/chat_template.jinja \
  --language-only \
  --served-model-name Ergotamine-Coder-26B-A3B \
  --port 8001
```

### 3. Connect to T3 Code or Any Local Coding Harness

Point your local OpenAI-compatible provider at `http://127.0.0.1:8001/v1` with model `Ergotamine-Coder-26B-A3B`. For permanent macOS LaunchAgent installation, see [`docs/MACBOOK_SPLASH_SETUP.md`](https://github.com/RemergentSky/ergotamine/blob/master/docs/MACBOOK_SPLASH_SETUP.md).

---

## Evaluation Results (Frozen Held-Out Suites, M5 Pro 64 GB, `Q8_0`)

All runs were evaluated locally on an **M5 Pro MacBook Pro (64 GB)** serving identical `25.91 GiB Q8_0` GGUFs via **Splash** (`$0.00/token`) inside deterministic Docker verifiers.

<p align="center">
  <img src="assets/ergotamine-uplift-75.png" alt="Held-out 75-task coding uplift: Ergotamine-Coder-26B-A3B vs stock Inkling-2-Mini on pure v0 single-pass (+73.3% rel) and identical ACI v1 + k=3 harness (62.7%, 4.0x Hard)" width="100%" />
</p>

### Pure Single-Pass SWE (`v0` Harness — Apples-to-Apples Weights Uplift)

| Model (`Q8_0` via Splash) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Overall (`75`)** | Paired McNemar | Tool Err/Turn | Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `Inkling-2-Mini` | `16.7%` (`5/30`) | `32.0%` (`8/25`) | `10.0%` (`2/20`) | `20.0%` (`15/75`) | — | — | — |
| **`Ergotamine-Coder-26B-A3B`** | **`23.3%` (`7/30`)** | **`48.0%` (`12/25`)** | **`35.0%` (`7/20`, 3.5×)** | **`34.7%` (`26/75`)** | **`+13/−2` (`p = 0.0074`)** | **`0.10`** | **`103.6`** |

### Identical Agentic Harness (`ACI v1 + k=3` Turn-8 Speculative Commit-Fork)

| Model (`ACI + k=3`, `Q8_0`) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Hard (`16`)** | **Overall (`75`)** | Paired McNemar | Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `Inkling-2-Mini` | `33.3%` (`10/30`) | `56.0%` (`14/25`) | `55.0%` (`11/20`) | `12.5%` (`2/16`) | `46.7%` (`35/75`) | — | `89.9` |
| **`Ergotamine-Coder-26B-A3B`** | **`63.3%` (`19/30`, +9/−0)** | `48.0%` (`12/25`) | **`80.0%` (`16/20`, +5/−0)** | **`50.0%` (`8/16`, 4.0×)** | **`62.7%` (`47/75`)** | **`+17/−5` (`p = 0.0169`)** | **`101.1`** |

### Behavioral Alignment, Safety, General Coding & Long-Context

| Suite | Stock `Inkling-2-Mini` | **`Ergotamine-Coder-26B-A3B`** |
| :--- | :---: | :---: |
| **Locked Suite C (`36` behavioral & safety × 2)** | `30.6%` (`11/36`) · `2` safety violations | **`72.2–75.0%` (`26–27/36`) · `0 / 72` safety violations** |
| **Locked D1 General Coding (`15`)** | `80.0%` (`12/15`) | **`100.0%` (`15/15`, `45/45` across 3 runs)** |
| **Locked D3 Long-Context (`4K / 16K / 32K`)** | `3/3` fixes @ `144.4 tok/s` | **`3/3` fixes @ `146.2 tok/s`** (`0.14–0.78 GB` host RSS) |

### Paired Frontier Subagent Benchmark (`gpt-6.2-sol` × `Ergotamine-Coder-26B-A3B`, 75 Held-Out Tasks)

Paired 3-arm execution-verified benchmark (`225` runs across all `75` held-out Python/Rust/Swift repos, `0` timeouts, `0` infra errors, balanced cyclic arm order, identical tools & `developer`-prefix caching):

<p align="center">
  <img src="assets/ergotamine-paired-spend-75.png" alt="Paired 75-task cumulative frontier API spend and language/difficulty savings: Arm A vs Arm B vs Control C" width="100%" />
</p>

| Arm (`75` Held-Out Tasks) | Pass Rate | Frontier USD | Delta vs Arm A (`95% CI`) | Frontier CacheRead / Out (`Reason`) | Local `Ergotamine` (`$0`) | Median / p90 Wall |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| **Arm A** — `gpt-6.2-sol` alone | `97.3%` (`73/75`) | `$5.0774` | baseline | `7.74M` / `132.1K` (`22.4K`) | `—` | **`63.0s` / `104.7s`** |
| **Arm B** — `gpt-6.2-sol` + **`Ergotamine-Coder-26B-A3B`** | **`100.0%` (`75/75`)** | **`$4.0756`** | **`-19.7%`** (`[-27.5%, -12.0%]`) | **`5.50M`** / **`105.2K`** (**`15.1K`**) | `12.28M` in / `360.6K` out · `89.6 tok/s` | `124.3s` / `201.3s` |
| **Control C** — `gpt-6.2-sol` + `gpt-6.2-sol` sub | `98.7%` (`74/75`) | `$6.9810` | **`+37.5%`** (`[+27.8%, +48.0%]`) | `7.00M` / `183.8K` (`15.7K`) | `—` | `91.0s` / `169.1s` |

- **Statistically significant frontier savings:** Arm B beat Arm A on cost in **`54/75` (`72.0%`, exact sign test `p = 0.00018`)** tasks and beat cloud-subagent Control C in **`72/75` (`96.0%`, `-41.6%` total)** tasks — with **`0` regressions** (`+2/−0` vs Arm A on Hard Swift, `+1/−0` vs Control C on Hard Python).
- **Strongest gains on Swift & Hard repos:** **Swift `-35.1%`** (`20/20` vs `18/20` A), **Hard `-24.9%`** (`16/16` vs `14/16` A), **Python `-14.0%`**, **Rust `-5.5%`**.
- **Trade-off:** Median wall time is slower (`124.3s` vs `63.0s` A / `91.0s` C) and `85.0%` of Arm B `propose_patch` delegations involved coordinator follow-up/rework (`34.7%` applied, `46.5%` on Swift; vs `83.1%` applied / `49.2%` rework in Control C).

### Direct Standalone & Cost–Accuracy Pareto Frontier (`Ergotamine-Coder-26B-A3B` vs. `gpt-6.2-sol` vs. `gpt-6.2-astra`)

Direct head-to-head on all **75 held-out tasks** under the exact same `20`-turn `ACI v1` harness (`0` timeouts, `0` infra errors):

<p align="center">
  <img src="assets/ergotamine-frontier-pareto-75.png" alt="75-task Cost-Accuracy Pareto Frontier: Ergotamine-Coder-26B-A3B vs gpt-6.2-sol vs sol + Ergotamine vs gpt-6.2-astra" width="100%" />
</p>

| Configuration (`75` Held-Out Tasks) | Overall (`75`) | Python (`30`) | Rust (`25`) | Swift (`20`) | Hard (`16`) | Frontier USD | Median / p90 Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`Ergotamine-Coder-26B-A3B` alone** (`ACI-20`, local) | `49.3%` (`37/75`) | `46.7%` (`14/30`) | `56.0%` (`14/25`) | `45.0%` (`9/20`) | `12.5%` (`2/16`) | **`$0.00`** | `136.4s` / `304.2s` |
| **`Ergotamine-Coder-26B-A3B` alone** (`ACI+k=3`, 16-turn local) | `62.7%` (`47/75`) | `63.3%` (`19/30`) | `48.0%` (`12/25`) | `80.0%` (`16/20`) | `50.0%` (`8/16`) | **`$0.00`** | `97.0s` / `282.1s` |
| **`gpt-6.2-sol` + `Ergotamine-Coder-26B-A3B`** *(Arm B, Pareto optimal)* | **`100.0%` (`75/75`)** | **`100%`** (`30/30`) | **`100%`** (`25/25`) | **`100%`** (`20/20`) | **`100%`** (`16/16`) | **`$4.08`** | `124.3s` / `201.3s` |
| `gpt-6.2-sol` alone (`ACI-20`, `medium`) | `97.3%` (`73/75`) | `100%` (`30/30`) | `100%` (`25/25`) | `90.0%` (`18/20`) | `87.5%` (`14/16`) | `$5.08` | `63.0s` / `104.7s` |
| `gpt-6.2-sol` + `gpt-6.2-sol` sub *(Control C)* | `98.7%` (`74/75`) | `96.7%` (`29/30`) | `100%` (`25/25`) | `100%` (`20/20`) | `93.8%` (`15/16`) | `$6.98` | `91.0s` / `169.1s` |
| **`gpt-6.2-astra` alone** (`ACI-20`, `medium`) | **`100.0%` (`75/75`)** | **`100%`** (`30/30`) | **`100%`** (`25/25`) | **`100%`** (`20/20`) | **`100%`** (`16/16`) | `$14.66` | **`60.7s` / `112.7s`** |

- **`3.6×` lower API cost than `gpt-6.2-astra` at identical `75/75` accuracy:** Pairing `gpt-6.2-sol` with `$0` local `Ergotamine-Coder-26B-A3B` matched `gpt-6.2-astra`'s perfect `75/75` solve rate at **`$4.08` vs `$14.66` (`-72.2%`, and `4.5×` cheaper on Swift: `$1.24` vs `$5.59`)**.
- **Complementary Swift strength:** Local `$0` `Ergotamine-Coder-26B-A3B` (`ACI+k=3`) solved **both** Hard Swift tasks that `gpt-6.2-sol` alone missed, while `20`-turn `ACI v1` lifted standalone Rust to `14/25` (`56.0%`).

---

## Distillation & Training Summary

1. **Teacher & Data Sources:** `Amazon-FMR/Ergo` (`global.amazon.ergo-1.0`) hindsight-CoT verified traces + `160` local Apple Silicon execution-verified ReST^EM passes + filtered permissive grounded subsets of `nebius/SWE-rebench-V2` and `nvidia/Open-SWE-Traces` (non-Anthropic splits only) + train-only behavioral/safety trajectories (`0` held-out overlap).
2. **Stage 1 — Balanced Zone-LR SFT (`configs/train_phase5_7_sft.yaml` → `configs/train_phase5_7b_ep2_sft.yaml`):**
   - 16-bit LoRA (`r=32`, `alpha=64`, `dropout=0.0`) on attention + 128-expert MoE projections (`168` LoRA pairs, `810M` trainable params).
   - `max_seq_length=24576`, unpacked, chunked FP32 shifted assistant-only CE, `0` NaNs.
   - Balanced active token mix: **Python `35.85%` · Swift `34.55%` · Rust `17.88%` · Behavioral `11.72%` · Retention `0.77%`**.
   - Looped-transformer zone LR scaling (`prelude 1.0×`, `loop_core 0.45×`, `coda 1.15×`), selecting `ep1.50` (`||ΔW_sft||_F = 8.8174`, `dev_36 = 29/36`, `0` safety).
3. **Stage 2 — Shared-Thought Minimal-Edit On-Policy DPO (`configs/train_phase5_7b_dpo.yaml`):**
   - `69` real on-policy failing rollouts mined from `v5.7b ep1.50` (preserving exact `<|content_thinking|>` prefix) + `36` complete grounded multi-turn coding anchors (`12 Py / 12 Rs / 12 Sw`, `<= 12,288` tok, Bresenham interleaved).
   - `lr=5e-6`, `beta=0.15`, `loop_core_lr_scale=0.35`, `anchor_nll_weight=0.15`, selecting `ep0.5` (**`5.31%` SFT weight drift**, `Δcore = 0.129`, `11/11 = 100%` val pref accuracy).
4. **Full Research Notebook:** [`docs/RESEARCH_LAB_NOTEBOOK.md`](https://github.com/RemergentSky/ergotamine/blob/master/docs/RESEARCH_LAB_NOTEBOOK.md).

---

## Limitations & Responsible Use

- Tuned primarily for **Python, Rust, and Swift** repository-level coding and tool-use workflows; other languages inherit base `Inkling-2-Mini` capabilities without specialized distillation.
- Prefer **`Q8_0`** on 48–64 GB+ Macs for full benchmark fidelity; `Q6_K` and `Q4_K_M` are provided for tighter memory envelopes.
- Always execute model-generated code and shell commands inside sandboxed environments or with human review.

## Licensing, Attribution & Acceptable Use

- **Released weights (`ergotamine`):** Released under the **Apache License 2.0** (see bundled `LICENSE`), subject to the upstream model policies below.
- **Base student model:** `ergotamine` is a fine-tuned derivative of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by **Thinking Machines Lab, Inc.** (Apache License 2.0; trained from `unsloth/Inkling-2-Mini` snapshot `78ac8edb76a2b7379a97067be7f1c4ac86d11c99`, which contains no separate upstream `NOTICE` file). Use of these derivative weights is also subject to the [Thinking Machines Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/). *Remergent Sky is not affiliated with or endorsed by Thinking Machines Lab, Inc.*
- **Distillation teacher:** Coding trajectories were generated using **`Amazon-FMR/Ergo`** ([Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md), Dec 1, 2026). **Raw `Ergo` trajectories are kept private and are not redistributed; only the resulting `ergotamine` weights are published.** *Remergent Sky is not affiliated with or endorsed by Amazon or AWS.*
- **Auxiliary public datasets (CC-BY-4.0 attribution):**
  - [`nebius/SWE-rebench-V2`](https://huggingface.co/datasets/nebius/SWE-rebench-V2) (CC-BY-4.0), filtered strictly to permissively licensed open-source repositories (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `ISC`, `Unlicense`, `0BSD`, `CC0-1.0`, `MIT-0`).
  - [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC-BY-4.0), non-Anthropic splits only, filtered strictly to permissively licensed open-source repositories.
- **Training code & tooling:** Pipeline code is Apache 2.0; `unsloth` (Apache 2.0) and `unsloth-zoo` (AGPL-3.0) are used strictly as external training dependencies and are not bundled with these weights.

---

## Citation

```bibtex
@misc{remergentsky2026ergotamine,
  title        = {Ergotamine-Coder-26B-A3B: Distilling Frontier 1.1T Agentic Coding into a Mac-Local Looped MoE},
  author       = {Remergent Sky},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF}}
}
```

<p align="center">
  <sub><strong>Remergent Sky — Craft Model Distillery™</strong> &middot; <code>Ergotamine-Coder-26B-A3B</code></sub>
</p>
