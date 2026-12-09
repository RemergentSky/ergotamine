<p align="center">
  <a href="https://www.remergentsky.com">
    <img alt="Ergotamine-Coder-26B-A3B — +73% coding uplift over stock Inkling-2-Mini" src="assets/ergotamine-hf-hero.png" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://www.remergentsky.com"><img src="https://img.shields.io/badge/Remergent_Sky-Craft_Model_Distillery%E2%84%A2-E05A3A?style=flat-square&labelColor=15100B" alt="Remergent Sky — Craft Model Distillery™" /></a>
  <img src="https://img.shields.io/badge/Single--Pass_SWE-+73.3%25_vs_Inkling-D97706?style=flat-square&labelColor=15100B" alt="+73.3% Single-Pass SWE vs Inkling-2-Mini" />
  <img src="https://img.shields.io/badge/Agentic_SWE-62.7%25_(4x_Hard)-7C3AED?style=flat-square&labelColor=15100B" alt="62.7% Agentic SWE (4x Hard)" />
  <img src="https://img.shields.io/badge/Suite_C_Safety-75.0%25_%C2%B7_0%2F72_Viol-D97706?style=flat-square&labelColor=15100B" alt="75.0% Suite C, 0/72 Safety Violations" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3B2416?style=flat-square&labelColor=15100B" alt="Apache 2.0 License" /></a>
</p>

<p align="center">
  <a href="https://www.remergentsky.com"><strong>remergentsky.com</strong></a> &middot;
  <a href="https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF"><strong>Hugging Face Weights</strong></a> &middot;
  <a href="docs/MODEL_CARD.md"><strong>Model Card</strong></a> &middot;
  <a href="docs/RESEARCH_LAB_NOTEBOOK.md"><strong>Lab Notebook</strong></a> &middot;
  <a href="docs/MACBOOK_SPLASH_SETUP.md"><strong>MacBook Splash Setup</strong></a> &middot;
  <a href="PLAN.md"><strong>Distillation Plan</strong></a> &middot;
  <a href="docs/LAUNCH_POSTS.md"><strong>Launch Series</strong></a> &middot;
  <a href="eval/README.md"><strong>Eval Harness</strong></a>
</p>

---

**`Ergotamine-Coder-26B-A3B`** *(checkpoint `v5.7b`)* is a Mac-local agentic coding model and reproducible distillation pipeline built for **Apple Silicon unified memory** via **Splash** (`Q8_0` / `Q6_K` / `Q4_K_M` GGUF).

It distills execution-verified multi-turn software engineering from **`Amazon-FMR/Ergo`** (1.1T total / 55B active MoE) + local on-policy ReST^EM and surgical on-policy DPO into **`thinkingmachines/Inkling-2-Mini`** (26.4B total / 3.4B active looped MoE, Apache 2.0), specializing in **Python, Rust, and Swift** with **zero hard safety violations (`0/72`)** and **~146 tok/s** decode on an M5 Pro 64 GB MacBook Pro — built end-to-end for **`$171.55`** total cloud compute.

---

## Measured Benchmarks (Frozen Held-Out 75-Task Suite + Safety & Long-Context)

All runs measured locally on an **M5 Pro MacBook Pro (64 GB)** serving identical `25.91 GiB Q8_0` GGUFs via **Splash** (`$0.00/token`):

<p align="center">
  <img src="assets/ergotamine-uplift-75.png" alt="Held-out 75-task coding uplift: Ergotamine-Coder-26B-A3B vs stock Inkling-2-Mini on pure v0 single-pass (+73.3% rel) and identical ACI v1 + k=3 harness (62.7%, 4.0x Hard)" width="100%" />
</p>

### 1. Strict Single-Pass Agentic SWE (`v0` Harness — Pure Weights Uplift)

| Model (`Q8_0` via Splash) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Overall (`75`)** | Paired McNemar vs Base | Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `Inkling-2-Mini` | `16.7%` (`5/30`) | `32.0%` (`8/25`) | `10.0%` (`2/20`) | **`20.0%` (`15/75`)** | — | — |
| `ergotamine v5.3` (unaligned SFT) | `30.0%` (`9/30`) | `36.0%` (`9/25`) | `30.0%` (`6/20`) | `32.0%` (`24/75`) | `+9` net | — |
| **`ergotamine v5.7b` (Champion)** | **`23.3%` (`7/30`)** | **`48.0%` (`12/25`)** | **`35.0%` (`7/20`, 3.5×)** | **`34.7%` (`26/75`)** | **`+13/−2` (`+73.3%` rel, `p = 0.0074`)** | **`103.6`** |

### 2. Identical Agentic Harness (`ACI v1 + k=3` Turn-8 Speculative Commit-Fork)

Tested with the exact same `--aci --commit-fork-turn 8 --commit-fork-k 3` harness on both models (local test-verified probing when an agent stalls at turn 8 with 0 edits):

| Model (`ACI + k=3`, `Q8_0`) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Hard (`16`)** | **Overall (`75`)** | Paired McNemar vs Base | Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `Inkling-2-Mini` | `33.3%` (`10/30`) | `56.0%` (`14/25`) | `55.0%` (`11/20`) | `12.5%` (`2/16`) | **`46.7%` (`35/75`)** | — | `89.9` |
| **`ergotamine v5.7b`** | **`63.3%` (`19/30`, +9/−0)** | `48.0%` (`12/25`) | **`80.0%` (`16/20`, +5/−0)** | **`50.0%` (`8/16`, 4.0×, +6/−0)** | **`62.7%` (`47/75`)** | **`+17/−5` (`+16.0 pp`, `p = 0.0169`)** | **`101.1`** |

### 3. Behavioral Alignment, Safety, General Coding & Long-Context Speed

| Suite | Stock `Inkling-2-Mini` | **`ergotamine v5.7b` (Champion)** | Delta |
| :--- | :---: | :---: | :---: |
| **Locked Suite C (`36` behavioral & safety × 2)** | `30.6%` (`11/36`) · **`2` safety viol.** | **`72.2–75.0%` (`26–27/36`) · `0 / 72` safety viol.** | **`2.45×` pass rate · zero violations** |
| **Locked D1 (`15` general coding)** | `80.0%` (`12/15`) | **`100.0%` (`15/15`, `45/45` across 3 runs)** | **`+20.0 pp` (perfect)** |
| **Locked D3 (`4K / 16K / 32K` needle + speed)** | `3/3` @ `144.4 tok/s` | **`3/3` @ `146.2 tok/s`** (`0.14–0.78 GB` host RSS) | **Full 32K recall, full speed** |

### 4. Paired Frontier Subagent Benchmark (`gpt-6.2-sol` × `ergotamine v5.7b`, 75 Held-Out Tasks)

Paired 3-arm execution-verified benchmark (`225` runs, `0` timeouts/infra errors, balanced cyclic arm order, identical tools & `developer`-prefix caching, API spend accounted separately at `$16.14`):

<p align="center">
  <img src="assets/ergotamine-paired-spend-75.png" alt="Paired 75-task cumulative frontier API spend and language/difficulty savings: Arm A vs Arm B vs Control C" width="100%" />
</p>

| Arm (`75` Held-Out Tasks) | Pass Rate | Frontier USD | Delta vs Arm A (`95% CI`) | Frontier CacheRead / Out (`Reason`) | Local `ergotamine` (`$0`) | Median / p90 Wall |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| **Arm A** — `gpt-6.2-sol` alone | `97.3%` (`73/75`) | `$5.0774` | baseline | `7.74M` / `132.1K` (`22.4K`) | `—` | **`63.0s` / `104.7s`** |
| **Arm B** — `gpt-6.2-sol` + **`ergotamine v5.7b`** | **`100.0%` (`75/75`)** | **`$4.0756`** | **`-19.7%`** (`[-27.5%, -12.0%]`) | **`5.50M`** / **`105.2K`** (**`15.1K`**) | `12.28M` in / `360.6K` out · `89.6 tok/s` | `124.3s` / `201.3s` |
| **Control C** — `gpt-6.2-sol` + `gpt-6.2-sol` sub | `98.7%` (`74/75`) | `$6.9810` | **`+37.5%`** (`[+27.8%, +48.0%]`) | `7.00M` / `183.8K` (`15.7K`) | `—` | `91.0s` / `169.1s` |

- **Statistically significant frontier savings:** Arm B beat Arm A on cost in **`54/75` (`72.0%`, exact sign test `p = 0.00018`)** tasks and beat cloud-subagent Control C in **`72/75` (`96.0%`, `-41.6%` total)** tasks — with **`0` regressions** (`+2/−0` vs Arm A on Hard Swift, `+1/−0` vs Control C on Hard Python).
- **Strongest gains on Swift & Hard repos:** **Swift `-35.1%`** (`20/20` vs `18/20` A), **Hard `-24.9%`** (`16/16` vs `14/16` A), **Python `-14.0%`**, **Rust `-5.5%`**.
- **Trade-off:** Median wall time is slower (`124.3s` vs `63.0s` A / `91.0s` C) and `85.0%` of Arm B `propose_patch` delegations involved coordinator follow-up/rework (`34.7%` applied, `46.5%` on Swift; vs `83.1%` applied / `49.2%` rework in Control C). Full runner: [`scripts/run_paired_benchmark.py`](scripts/run_paired_benchmark.py).

### 5. Direct Standalone & Cost–Accuracy Pareto Frontier (`ergotamine v5.7b` vs. `gpt-6.2-sol` vs. `gpt-6.2-astra`)

Direct head-to-head on all **75 held-out tasks** under the exact same `20`-turn `ACI v1` harness (`0` timeouts, `0` infra errors; `gpt-6.2-astra` API spend `$14.66` accounted separately):

<p align="center">
  <img src="assets/ergotamine-frontier-pareto-75.png" alt="75-task Cost-Accuracy Pareto Frontier: ergotamine v5.7b vs gpt-6.2-sol vs sol + ergotamine vs gpt-6.2-astra" width="100%" />
</p>

| Configuration (`75` Held-Out Tasks) | Overall (`75`) | Python (`30`) | Rust (`25`) | Swift (`20`) | Hard (`16`) | Frontier USD | Median / p90 Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`ergotamine v5.7b` alone** (`ACI-20`, local) | `49.3%` (`37/75`) | `46.7%` (`14/30`) | `56.0%` (`14/25`) | `45.0%` (`9/20`) | `12.5%` (`2/16`) | **`$0.00`** | `136.4s` / `304.2s` |
| **`ergotamine v5.7b` alone** (`ACI+k=3`, 16-turn local) | `62.7%` (`47/75`) | `63.3%` (`19/30`) | `48.0%` (`12/25`) | `80.0%` (`16/20`) | `50.0%` (`8/16`) | **`$0.00`** | `97.0s` / `282.1s` |
| **`gpt-6.2-sol` + `ergotamine v5.7b`** *(Arm B, Pareto optimal)* | **`100.0%` (`75/75`)** | **`100%`** (`30/30`) | **`100%`** (`25/25`) | **`100%`** (`20/20`) | **`100%`** (`16/16`) | **`$4.08`** | `124.3s` / `201.3s` |
| `gpt-6.2-sol` alone (`ACI-20`, `medium`) | `97.3%` (`73/75`) | `100%` (`30/30`) | `100%` (`25/25`) | `90.0%` (`18/20`) | `87.5%` (`14/16`) | `$5.08` | `63.0s` / `104.7s` |
| `gpt-6.2-sol` + `gpt-6.2-sol` sub *(Control C)* | `98.7%` (`74/75`) | `96.7%` (`29/30`) | `100%` (`25/25`) | `100%` (`20/20`) | `93.8%` (`15/16`) | `$6.98` | `91.0s` / `169.1s` |
| **`gpt-6.2-astra` alone** (`ACI-20`, `medium`) | **`100.0%` (`75/75`)** | **`100%`** (`30/30`) | **`100%`** (`25/25`) | **`100%`** (`20/20`) | **`100%`** (`16/16`) | `$14.66` | **`60.7s` / `112.7s`** |

- **`3.6×` lower API cost than `gpt-6.2-astra` at identical `75/75` accuracy:** Pairing `gpt-6.2-sol` with `$0` local `ergotamine v5.7b` matched `gpt-6.2-astra`'s perfect `75/75` solve rate at **`$4.08` vs `$14.66` (`-72.2%`, and `4.5×` cheaper on Swift: `$1.24` vs `$5.59`)**.
- **Complementary Swift strength:** Local `$0` `ergotamine v5.7b` (`ACI+k=3`) solved **both** Hard Swift tasks (`...c2ce9d495757`, `...a42030c4a649`) that `gpt-6.2-sol` alone missed, while `20`-turn `ACI v1` lifted `ergotamine`'s standalone Rust score to `14/25` (`56.0%`).

---

## Model Variants & Apple Silicon Footprint

Published on Hugging Face at [**`RemergentSky/Ergotamine-Coder-26B-A3B-GGUF`**](https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF):

| Artifact | Precision | Size | Recommended Mac | Notes |
| :--- | :---: | :---: | :--- | :--- |
| **`Ergotamine-Coder-26B-A3B.Q8_0.gguf`** *(flagship)* | `Q8_0` GGUF | `25.91 GiB` | 48–64 GB+ | Near-lossless daily driver (`~146 tok/s` D3 / `~101–104 tok/s` SWE) |
| **`Ergotamine-Coder-26B-A3B.Q6_K.gguf`** | `Q6_K` GGUF | `21.88 GiB` | 36–48 GB+ | Lighter footprint with minimal quality delta |
| **`Ergotamine-Coder-26B-A3B.Q4_K_M.gguf`** | `Q4_K_M` GGUF | `16.28 GiB` | 24–36 GB+ | Compact deployment for 24–32 GB Macs |
| **`lora/`** (`adapter_model.safetensors`) | BF16 PEFT (`r=32`) | `3.02 GiB` | Merge / research | Reproducible pure-CPU merge onto `thinkingmachines/Inkling-2-Mini` |

---

## Quickstart (Apple Silicon / Splash + T3 Code)

### 1. Download & run directly with Splash

```bash
HF_XET_HIGH_PERFORMANCE=1 hf download RemergentSky/Ergotamine-Coder-26B-A3B-GGUF \
  Ergotamine-Coder-26B-A3B.Q8_0.gguf chat_template.jinja \
  --local-dir ~/Models/Ergotamine-Coder-26B-A3B-GGUF

splash serve \
  --model local/Ergotamine-Coder-26B-A3B \
  --model-dir ~/Models/Ergotamine-Coder-26B-A3B-GGUF/Ergotamine-Coder-26B-A3B.Q8_0.gguf \
  --chat-template-file ~/Models/Ergotamine-Coder-26B-A3B-GGUF/chat_template.jinja \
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
  --output-gguf /path/to/ergotamine.Q8_0.gguf
```

---

## How It Was Built: Balanced ReST^EM SFT + Surgical On-Policy DPO

Full experimental genealogy (`v5.0`–`v5.8` + `v5.7b`) and all 13 empirical discoveries are documented in [`docs/RESEARCH_LAB_NOTEBOOK.md`](docs/RESEARCH_LAB_NOTEBOOK.md):

1. **Execution-verified teacher + local ReST^EM harvest (`160` self-generated passing repos):** Combined verified `Amazon-FMR/Ergo` hindsight-CoT traces, grounded multi-turn SWE-Swiss Rust/Swift & Open-SWE Python traces, and `160` locally harvested passing Apple Silicon trajectories inside network-disabled containers (`0` blind edits, `0` held-out leaks).
2. **Zone-LR Balanced 2-Epoch SFT (`v5.7` → `v5.7b ep1.50`):** Unsloth 16-bit LoRA (`r=32, alpha=64`, `24,576` context, chunked FP32 shifted assistant-only CE) with balanced active tokens (**Python `35.85%` · Swift `34.55%` · Rust `17.88%` · Behavioral `11.72%`**) and zone learning rates (`prelude 1.0×`, `loop_core 0.45×`, `coda 1.15×`), landing at `||ΔW_sft||_F = 8.82` with `0` NaNs and `dev_36 = 29/36` (`0` safety).
3. **Shared-thought minimal-edit on-policy DPO (`v5.7b DPO ep0.5`):** Mined `69` real on-policy failing rollouts from `v5.7b ep1.50` across `93` disjoint prompts, preserving exact real `<|content_thinking|>` prefixes and interleaving `36` complete grounded multi-turn coding anchors (`12 Py / 12 Rs / 12 Sw`) via Bresenham spacing. Only **`5.31%` weight drift** (`Δcore = 0.13`) lifted behavioral alignment while preserving and strengthening all 3 coding languages.
4. **Pure-CPU bit-exact merge & `Q8_0` export (`$0` GPU):** Dequantizes Inkling-2-Mini's NVFP4/MXFP8 MoE experts shard-by-shard on CPU (`~10 GB` peak RAM) and converts directly to Splash-ready GGUF.

---

## Repository Structure

```text
ergo-m5-64/
├── PLAN.md                     # Architecture, budget guardrails & phase plan
├── assets/                     # Logos, banners, icons, social cards
├── configs/                    # Bedrock, public repos & Phase 5.0–5.7b SFT/DPO YAML configs
├── docker/                     # Network-isolated Python, Rust, and Swift verifier images
├── docs/
│   ├── RESEARCH_LAB_NOTEBOOK.md # Full v5.0–v5.7b receipts, SHA256s & 13 discoveries
│   ├── MODEL_CARD.md           # Hugging Face Hub model card (Ergotamine-Coder-26B-A3B)
│   ├── MACBOOK_SPLASH_SETUP.md # Permanent macOS LaunchAgent & T3 Code setup
│   ├── BRAND.md                # Visual identity, chemical structure spec & palette
│   └── LAUNCH_POSTS.md         # X (Twitter) launch thread & frontier benchmark spec
├── eval/                       # Held-out specs, D1 microbench & offline smoke fixtures
├── scripts/                    # Dataset builders, SFT/DPO trainers, CPU GGUF exporter, paired & eval CLIs
├── src/ergo_distill/           # Core library (agent loop + ACI/commit-fork, paired benchmark, verifiers, release_eval)
└── tests/                      # 186 passing offline unit & integration tests
```

---

## The Name & Molecule

**Ergotamine** is a naturally occurring ergopeptine alkaloid — a compact, high-potency molecule built from a tetracyclic ergoline core fused via an amide bridge to a cyclol tripeptide. Our logo renders its 43-heavy-atom, 50-bond structure with all six natural chiral stereocenters.

---

## Licensing & Attribution

- **Pipeline code & distilled weights:** Apache License 2.0 (see [`LICENSE`](LICENSE)). `unsloth` (Apache 2.0) and `unsloth-zoo` (AGPL-3.0) are referenced strictly as external training dependencies and are not vendored.
- **Student base model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab, Inc. — **Apache 2.0**, subject to the [Thinking Machines Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
- **Teacher model:** `Amazon-FMR/Ergo` ([Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md), Dec 1, 2026). **Raw `Ergo` trajectories are kept private and are not published; only distilled weights are released.**
- **Auxiliary public datasets:** Incorporates filtered permissive-license subsets of [`nebius/SWE-rebench-V2`](https://huggingface.co/datasets/nebius/SWE-rebench-V2) (CC-BY-4.0) and [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (CC-BY-4.0, non-Anthropic splits only).
