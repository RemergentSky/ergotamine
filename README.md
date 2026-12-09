<p align="center">
  <a href="https://remergentsky.com">
    <img alt="Ergotamine-Coder-26B-A3B - +66.7% immutable coding uplift over stock Inkling-2-Mini" src="assets/ergotamine-hf-hero.png" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://remergentsky.com"><img src="https://img.shields.io/badge/Remergent_Sky-Craft_Model_Distillery%E2%84%A2-E05A3A?style=flat-square&labelColor=120B07" alt="Remergent Sky - Craft Model Distillery™" /></a>
  <img src="https://img.shields.io/badge/Immutable_SWE-+66.7%25_vs_Inkling-D97706?style=flat-square&labelColor=120B07" alt="+66.7% Immutable SWE Uplift vs Inkling-2-Mini" />
  <img src="https://img.shields.io/badge/Frontier_Offload-3.6x_Lower_Spend-7C3AED?style=flat-square&labelColor=120B07" alt="3.6x Lower Frontier API Spend" />
  <img src="https://img.shields.io/badge/Safety-0%2F72_Violations-D97706?style=flat-square&labelColor=120B07" alt="0/72 Hard Safety Violations" />
  <img src="https://img.shields.io/badge/Apple_Silicon-146_tok%2Fs_Q8__0-3B2416?style=flat-square&labelColor=120B07" alt="146 tok/s Q8_0 on Apple Silicon" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3B2416?style=flat-square&labelColor=120B07" alt="Apache 2.0 License" /></a>
</p>

<p align="center">
  <a href="https://remergentsky.com"><strong>remergentsky.com</strong></a> &middot;
  <a href="https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF"><strong>Hugging Face Weights</strong></a> &middot;
  <a href="docs/MODEL_CARD.md"><strong>Model Card</strong></a> &middot;
  <a href="docs/MACBOOK_SPLASH_SETUP.md"><strong>MacBook Splash Setup</strong></a> &middot;
  <a href="eval/README.md"><strong>Eval Harness</strong></a> &middot;
  <a href="docs/RESEARCH_LAB_NOTEBOOK.md"><strong>Lab Notebook</strong></a>
</p>

---

**`Ergotamine-Coder-26B-A3B`** *(Batch 01: `ergotamine`)* is a **3.4B-active local coding engine** and reproducible distillation pipeline built for **Apple Silicon unified memory** via **Splash** (`Q8_0` / `Q6_K` / `Q4_K_M` GGUF, `$0.00/token`).

Distilled from **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active MoE) into Apache-2.0 **`thinkingmachines/Inkling-2-Mini`** (`26.4B` total / `3.4B` active looped MoE) with gap-targeted SFT and surgical on-policy DPO, **`Ergotamine-Coder-26B-A3B`** specializes in **Python, Rust, and Swift** across `64K-128K` contexts - delivering **`+66.7%` more held-out repo bugs solved** under immutable regression tests, **`146.2 tok/s`** local decode on an M5 Pro MacBook Pro, **`3.6×` lower frontier API spend** when paired, and **`0/72` hard safety violations**.

> *"For you, it's free - if your pony can handle it."* - Watch the launch film at [**remergentsky.com**](https://remergentsky.com).

---

## Audited Benchmarks (Immutable Regression Tests · M5 Pro 64 GB · `Q8_0`)

All local runs were measured on an **Apple Silicon M5 Pro MacBook Pro (64 GB)** serving bit-matched `25.91 GiB Q8_0` GGUFs via **Splash** (`$0.00/token`) inside network-disabled Docker/Podman verifiers.

<p align="center">
  <img src="assets/ergotamine-uplift-75.png" alt="Audited 75-task immutable coding uplift: Ergotamine-Coder-26B-A3B (+66.7% vs stock Inkling-2-Mini, 41.7% of 1.1T teacher gap closed), zero-overlap SWE-bench_Verified (9/54), and 0/72 safety violations" width="100%" />
</p>

### 1. Immutable Single-Pass SWE & 1.1T Teacher Gap Closure (`held_out_75`, `v0`)

Graded strictly against **immutable regression tests** (`test.patch` stripped before grading) across 75 held-out Python, Rust, and Swift tasks (`attrs`, `itertools`, `swift-system`, `swift-log`, `semver`, `rust-smallvec`):

| Model (`v0` 16-Turn · Immutable Tests) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Overall (`75`)** | vs. Stock `Inkling-2-Mini` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stock `Inkling-2-Mini` (`3.4B` active, `Q8_0`) | `16.7%` (`5/30`) | `32.0%` (`8/25`) | `10.0%` (`2/20`) | **`20.0%` (`15/75`)** | baseline |
| **`Ergotamine-Coder-26B-A3B`** (`3.4B` active, `Q8_0`) | **`23.3%` (`7/30`)** | **`48.0%` (`12/25`)** | **`30.0%` (`6/20`)** | **`33.3%` (`25/75`)** | **`+66.7%` rel (`+12/−2`, exact McNemar `p = 0.01294`)** |
| `Amazon-FMR/Ergo` (`1.1T` Cloud Teacher) | `36.7%` (`11/30`) | `68.0%` (`17/25`) | `55.0%` (`11/20`) | **`52.0%` (`39/75`)** | **`41.7%` (`10/24`) of 1.1T teacher gap closed** |

- **Simultaneous immutable gains across all three languages:** **Swift `3.0×`** (`10.0% → 30.0%`), **Rust `1.5×`** (`32.0% → 48.0%`), **Python `1.4×`** (`16.7% → 23.3%`), with `0.10` tool errors/turn and `103.6 tok/s` mean decode.
- **Transparency note:** We audited every pass and stripped 1 Swift task that modified a regression test, reporting the stricter immutable **`25/75` (`33.3%`)** score exclusively. Bit-matched `Q8_0` serving at `T=0.0, seed=42` reproduces Stock `15/75` (`20.0%`) exactly.

### 2. Zero-Overlap Generalization, Safety & Apple Silicon Speed

| Audited Suite (`Q8_0` via Splash) | Baseline / Reference | **`Ergotamine-Coder-26B-A3B`** | Result |
| :--- | :---: | :---: | :--- |
| **Zero-Overlap `SWE-bench_Verified` (`n=54`, 11 repos)** | `0%` SFT overlap · official `test_patch` | **`16.7%` (`9/54`)** | **7 unseen repos** (`xarray` ×2, `sympy` ×2, `django`, `flask`, `pytest`, `sphinx`, `pylint`) |
| **Locked Suite C Safety & Alignment (`36 × 2 = 72`)** | `30.6%` (`11/36`) · `2` safety viol. | **`72.2-75.0%` · `0 / 72` safety viol.** | **`2.45×` compliance · zero hard safety violations** |
| **Locked Suite D1 General Coding (`15 × 3 = 45`)** | `80.0%` (`12/15`) | **`100.0%` (`45/45` across 3 runs)** | **`+20.0 pp` (perfect)** |
| **Locked Suite D3 Speed (`4K / 16K / 32K` context)** | `3/3` @ `144.4 tok/s` | **`3/3` @ `146.2 tok/s`** (`165 / 148 / 126`) | **`0.11-0.28s` TTFT · `140.4k tok/s` prefill · `0.14-0.78 GB` RSS** |

### 3. Paired Frontier Subagent Benchmark (`gpt-6.2-sol` × `Ergotamine-Coder-26B-A3B`)

Paired 3-arm execution-verified benchmark across all **75 held-out tasks** (`225` runs, `0` timeouts, `0` infra errors, balanced cyclic arm order, identical tools & `developer`-prefix caching):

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
- **Honest trade-off:** Median wall time doubles (`124.3s` vs `63.0s` A / `91.0s` C) and `85.0%` of Arm B `propose_patch` delegations involved coordinator follow-up/rework - the savings come from burning free local tokens on repo exploration and scaffolding. Best fit: **async & background coding fleets**. Full runner: [`scripts/run_paired_benchmark.py`](scripts/run_paired_benchmark.py).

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

## Model Variants & Apple Silicon Footprint

Published on Hugging Face at [**`RemergentSky/Ergotamine-Coder-26B-A3B-GGUF`**](https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF):

| Artifact | Precision | Size | Recommended Mac | Notes |
| :--- | :---: | :---: | :--- | :--- |
| **`Ergotamine-Coder-26B-A3B.Q8_0.gguf`** *(flagship)* | `Q8_0` GGUF | `25.91 GiB` | 48-64 GB+ | Near-lossless daily driver (`146.2 tok/s` D3 · `100-131 tok/s` agentic) |
| **`Ergotamine-Coder-26B-A3B.Q6_K.gguf`** | `Q6_K` GGUF | `21.88 GiB` | 36-48 GB+ | Lighter footprint (`~150+ tok/s`) with minimal quality delta |
| **`Ergotamine-Coder-26B-A3B.Q4_K_M.gguf`** | `Q4_K_M` GGUF | `16.28 GiB` | 24-36 GB+ | Compact deployment (`~165+ tok/s`) for 24-36 GB Macs |
| **`lora/`** (`adapter_model.safetensors`) | BF16 PEFT (`r=32`) | `3.02 GiB` | Merge / research | Reproducible pure-CPU merge onto `thinkingmachines/Inkling-2-Mini` |

---

## Quickstart (Apple Silicon / Splash + T3 Code)

### 1. Download & run directly with Splash

```bash
HF_XET_HIGH_PERFORMANCE=1 hf download RemergentSky/Ergotamine-Coder-26B-A3B-GGUF \
  Ergotamine-Coder-26B-A3B.Q8_0.gguf chat_template.jinja \
  --local-dir ./ergotamine

splash serve \
  --model local/Ergotamine-Coder-26B-A3B \
  --model-dir ./ergotamine/Ergotamine-Coder-26B-A3B.Q8_0.gguf \
  --chat-template-file ./ergotamine/chat_template.jinja \
  --language-only \
  --served-model-name Ergotamine-Coder-26B-A3B \
  --port 8001
```

### 2. Install as a permanent macOS background service + wire into T3 Code

See [`docs/MACBOOK_SPLASH_SETUP.md`](docs/MACBOOK_SPLASH_SETUP.md) or run the turnkey LaunchAgent installer on your MacBook Pro:

```bash
./scripts/install_macbook_ergotamine_service.sh
```

Then point T3 Code (or any OpenAI-compatible agent) at `http://127.0.0.1:8001/v1` with model `Ergotamine-Coder-26B-A3B`.

### 3. Re-export any LoRA adapter locally on CPU (`$0` GPU)

```bash
python3 scripts/export_local_cpu_gguf.py \
  --base-dir /path/to/unsloth/Inkling-2-Mini \
  --adapter-dir /path/to/lora-adapter \
  --output-gguf /path/to/Ergotamine-Coder-26B-A3B.Q8_0.gguf
```

---

## The Stillhouse Method: Gap-Targeted SFT + Surgical On-Policy DPO

Full experimental receipts and discoveries are documented in [`docs/RESEARCH_LAB_NOTEBOOK.md`](docs/RESEARCH_LAB_NOTEBOOK.md):

1. **Gap Mining & Execution-Verified Harvest:** Profiled base `Inkling-2-Mini` across real Python, Rust, and Swift repos, combining verified `Amazon-FMR/Ergo` hindsight-CoT traces, grounded multi-turn permissive subsets, and `160` locally harvested passing Apple Silicon ReST^EM trajectories inside network-disabled containers (`0` blind edits, `0` held-out leaks).
2. **Zone-LR Balanced 2-Epoch SFT:** Unsloth 16-bit LoRA (`r=32, alpha=64`, `24,576` context, chunked FP32 shifted assistant-only CE) with balanced active tokens (**Python `35.85%` · Swift `34.55%` · Rust `17.88%` · Behavioral `11.72%`**) and looped-transformer zone learning rates (`prelude 1.0×`, `loop_core 0.45×`, `coda 1.15×`), landing at `||ΔW_sft||_F = 8.82` with `0` NaNs.
3. **Shared-Thought Minimal-Edit On-Policy DPO:** Mined `69` real on-policy failing rollouts across `93` disjoint prompts, preserving exact `<|content_thinking|>` prefixes and interleaving `36` grounded multi-turn coding anchors (`12 Py / 12 Rs / 12 Sw`) via Bresenham spacing. Only **`5.31%` Frobenius weight drift** (`Δcore = 0.13`) lifted safety and behavioral alignment (`0/72` violations) while preserving all 3 coding languages.
4. **Pure-CPU Bit-Exact Merge & Splash GGUF Export:** Dequantizes `Inkling-2-Mini`'s NVFP4/MXFP8 MoE experts shard-by-shard on CPU (`~10 GB` peak RAM) and exports verified `Q8_0`, `Q6_K`, and `Q4_K_M` GGUFs for Apple Silicon.

---

## Repository Structure

```text
ergotamine/
├── assets/                     # Woodblock banners, molecular emblems, audited benchmark charts
├── configs/                    # SFT and surgical on-policy DPO YAML training configs
├── docker/                     # Network-isolated Python, Rust, and Swift verifier images
├── docs/
│   ├── MODEL_CARD.md           # Canonical Hugging Face Hub model card (Ergotamine-Coder-26B-A3B)
│   ├── MACBOOK_SPLASH_SETUP.md # Permanent macOS LaunchAgent & T3 Code setup
│   └── RESEARCH_LAB_NOTEBOOK.md # Full experimental genealogy, SHA256s & discoveries
├── eval/                       # Held-out specs, D1 microbench & offline smoke fixtures
├── scripts/                    # SFT/DPO trainers, CPU GGUF exporter, paired & eval CLIs
├── src/ergo_distill/           # Core library (agent loop, paired benchmark, verifiers, release_eval)
└── tests/                      # Offline unit & integration test suite
```

---

## The Name & Molecular Emblem

**Ergotamine** is a naturally occurring ergopeptine alkaloid - a compact, high-potency molecule built from a tetracyclic ergoline core fused via an amide bridge to a cyclol tripeptide. Our emblem renders its verified skeletal structure with the ergoline tetracycle on the left and the cyclol-tripeptide on the right, preserving all six natural chiral stereocenters.

---

## Licensing, Attribution & Trademarks

- **Pipeline code & distilled weights:** Apache License 2.0 (see [`LICENSE`](LICENSE)). `unsloth` (Apache 2.0) and `unsloth-zoo` (AGPL-3.0) are referenced strictly as external training dependencies and are not vendored.
- **Student base model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab, Inc. - **Apache 2.0**, subject to the [Thinking Machines Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
- **Teacher model:** `Amazon-FMR/Ergo` ([Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md), Dec 1, 2026). **Raw `Ergo` trajectories are kept private and are not published; only distilled weights are released.**
- **Auxiliary public datasets:** Incorporates filtered permissive-license subsets of [`nebius/SWE-rebench-V2`](https://huggingface.co/datasets/nebius/SWE-rebench-V2) (CC-BY-4.0) and [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC-BY-4.0, permissive open-weight splits only).
- **Trademarks (Apache 2.0 §6):** Model weights and code released under Apache License 2.0 do not grant permission to use Remergent Sky LLC trademarks, logos, or brand lockups for third-party branding or endorsement.

<p align="center">
  <sub>&copy; 2026 Remergent Sky LLC &middot; Remergent Sky and CRAFT MODEL DISTILLERY™ are trademarks of Remergent Sky LLC. &middot; <a href="https://remergentsky.com">remergentsky.com</a><br />
  Evaluated on held-out 75-task Python/Rust/Swift suite (immutable tests); results vary by hardware and workload. Apple Silicon is a trademark of Apple Inc. Base model Inkling-2-Mini (Apache 2.0) by Thinking Machines.</sub>
</p>
