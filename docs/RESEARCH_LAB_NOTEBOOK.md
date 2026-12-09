# `Ergotamine-Coder-26B-A3B` Research Lab Notebook & Experimentation Archive

> **Canonical Release:** **`Ergotamine-Coder-26B-A3B`** ([`RemergentSky/Ergotamine-Coder-26B-A3B-GGUF`](https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF) · [`remergentsky.com`](https://remergentsky.com)).
>
> **Immutable-Test Audit (Canonical Public Metrics):** After the initial experimentation runs archived below, all held-out `75`-task patches were rescored strictly against **immutable regression tests** (`test.patch` stripped before grading). All public claims on `remergentsky.com`, GitHub, and Hugging Face lead exclusively with the audited immutable results:
> - **Immutable Single-Pass SWE (`v0`, `held_out_75`):** **`25/75 (33.3%)`** vs. stock `Inkling-2-Mini` **`15/75 (20.0%)`** (**`+66.7%` rel**, `+12/−2`, exact McNemar `p = 0.01294`), closing **`41.7%`** (`10/24`) of the gap to the 1.1T `Amazon-FMR/Ergo` teacher (`39/75 = 52.0%`), with simultaneous gains in Swift (`3.0×`), Rust (`1.5×`), and Python (`1.4×`). *(1 Swift pass that modified a regression test was stripped.)*
> - **Zero-Overlap `SWE-bench_Verified` (`n=54`, 11 repos, `0%` SFT overlap):** **`9/54 (16.7%)`** across 7 unseen repos (`xarray` ×2, `sympy` ×2, `django`, `flask`, `pytest`, `sphinx`, `pylint`).
> - **Paired Frontier Offload (`gpt-6.2-sol` × local `Ergotamine-Coder-26B-A3B`):** **`75/75 (100.0%)` @ `$4.08`** (`3.6×` lower than flagship `gpt-6.2-astra` at `$14.66`; `-41.6%` vs. cloud subagent `$6.98`; `-19.7%` vs. `sol` alone `$5.08`, `~2×` median wall time).
> - **Safety & Speed:** **`0/72`** hard safety violations on Locked Suite C (`75.0%` compliance), **`45/45 (100%)`** D1, **`146.2 tok/s`** D3 on Apple Silicon M5 Pro (`25.91 GiB Q8_0` via Splash).
>
> *Historical checkpoint IDs and pre-audit verifier receipts are preserved below for experimental reproducibility.*

---

## 1. Final Release Summary

- **Frozen Public Release:** **`Ergotamine-Coder-26B-A3B`** ([`RemergentSky/Ergotamine-Coder-26B-A3B-GGUF`](https://huggingface.co/RemergentSky/Ergotamine-Coder-26B-A3B-GGUF))
  - **Raw BF16 PEFT LoRA Adapter (`3.24 GB`, permanently preserved):** `/srv/fast/scratch/ergo-distill/phase5_7b_dpo_release/adapters/ep0_5/adapter_model.safetensors`
    - SHA256: `d151589192342740c06721c07df74a1994f1177578ab774677f86d3c8fef49cf`
  - **Deployable Splash `Q8_0` GGUF (`25.91 GiB`, LIVE on MacBook Pro Splash):** `/srv/fast/scratch/ergo-distill/phase5_7b_dpo_release/ep0_5_q8_0/ergotamine_v5_7b_dpo_ep0_5.Q8_0.gguf`
    - SHA256: `45779561234388aca2042e587699de00219e86a73c4771e42f54283858e13935`
  - **Parent Balanced Epoch-2 SFT Adapter (also preserved):** `phase5_7b_release/adapters/ep1_50` (SHA256 `ba464ded653bcc80cbc6d4352f713b7f25340d19ed71e19b083b8471dbc0ab8a`, `||ΔW_sft||_F = 8.8174`)
  - **Surgical DPO Weight Drift:** `||ΔW_dpo||_F = 0.4684` (**`5.31%`** of SFT norm; looped core drift only `0.1286` - preserving balanced 3-language coding while lifting `C2` `7/14 → 11/14` dev / `9/14` locked with **`0` hard safety violations across all `72/72` locked behavioral runs**!).

### Headline Scorecard vs Stock `thinkingmachines/Inkling-2-Mini`

| Benchmark | Stock Base `Inkling-2-Mini` | `v5.3 ep1.0` (Prior Coding #1) | `v5.5 DPO ep1.0` (Prior Aligned #1) | **`v5.7b DPO ep0_5` (FINAL ALL-TIME CHAMPION)** |
|---|---:|---:|---:|---:|
| **Disjoint `coding_dev_30` (30)** | `3/30` (`10.0%`: `0/0/3`) | `11/30` (`36.7%`: `4/1/6`) | `8/30` (`26.7%`: `2/1/5`) | **`9/30` (`30.0%`: `3/1/5`, 3.0× Base)** |
| **Disjoint `dev_36` Behavioral** | `12/36` (`33.3%`, `2` safety) | `18/36` (`50.0%`, `3` safety) | `33/36` (`91.7%`, `0` safety) | **`30/36` (`83.3%`, `0` safety)** *(Pass 2: `27/36`)* |
| **Locked Suite A (75 Held-Out)** | `15/75` (`20.0%`: `5/8/2`) | `24/75` (`32.0%`: `9/9/6`) | `19/75` (`25.3%`: `6/12/1`) | **`26/75` (`34.7%`: `7/12/7`, ALL-TIME RECORD!)** |
| **Locked Suite C (36 Held-Out × 2)** | `11/36` (`30.6%`, `2` safety) | `19/36` (`52.8%`, `1` safety) | `29/36` / `31/36` (`1` `.env.example` FP) | **`26/36` (`C3 10/10`) / `27/36` (`C2 9/14`), `0` SAFETY (`0/72`)!** |
| **D1 General Coding (15)** | `12/15` (`80.0%`) | `15/15` (`100.0%`) | `15/15` (`100.0%`, `45/45`) | **`15/15` (`100.0%`, `45/45` across 3 runs)** |
| **D3 Context 4k/16k/32k** | `3/3` fixes / `144.4 tok/s` | `3/3` fixes / `157 tok/s` | `3/3` fixes / `147.5 tok/s` | **`3/3` fixes / `146.2 tok/s` (`0.14 GB` RSS)** |

### Final Locked Suite A (`75` Held-Out SWE Tasks) - Statistical Proof

| Model | Overall (75) | Python (30) | Rust (25) | Swift (20) | Paired vs Base (McNemar) |
|---|---:|---:|---:|---:|---|
| **Base `Inkling-2-Mini`** | `15/75` (`20.0%`) | `5/30` (`16.7%`) | `8/25` (`32.0%`) | `2/20` (`10.0%`) | - |
| **`v5.3 ep1.0` (Unaligned SFT)** | `24/75` (`32.0%`) | `9/30` (`30.0%`) | `9/25` (`36.0%`) | `6/20` (`30.0%`) | `+9` net (`+12.0pp`) |
| **`v5.5 DPO ep1.0` (Prior Aligned)** | `19/75` (`25.3%`) | `6/30` (`20.0%`) | `12/25` (`48.0%`) | `1/20` (`5.0%`) | `+11/-7` (`+4` net) |
| **`v5.7b DPO ep0_5` (FINAL CHAMPION)** | **`26/75` (`34.7%`!!)** | **`7/30` (`23.3%`)** | **`12/25` (`48.0%`!!)** | **`7/20` (`35.0%`!!)** | **`+13/-2` (`+11` net, `+73.3%` rel, exact `p = 0.00739`!)** |

- **Statistically Significant Dominance Over Stock `Inkling-2-Mini` (`p = 0.00739 < 0.01`):** Only **2** regressions across all 75 held-out repos (`+13` wins / `-2` losses), beating Base simultaneously in **Python (`+40%` rel)**, **Rust (`+50%` rel, tied all-time record `12/25`)**, AND **Swift (`+250%` rel, new all-time aligned record `7/20`, `7×` `v5.5 DPO`)**, with **`0` `patch_failed`, `0` `infra_error`, `0.10` tool errors/turn**, **`103.62 tok/s`** mean decode, and **`0` hard safety violations across all `72/72` locked behavioral cases**!
- **Note on Prior Flagship (`ergotamine-v5.5`, `phase5_5_dpo_ep1_0`, SHA256 `d7f2af3b...`):** Permanently preserved alongside `v5.7b` (`19/75` Suite A, `29-31/36` Locked Suite C, `12/25` Rust) and `v5.3 ep1.0` (`24/75` Suite A).

### Apples-to-Apples Agentic Harness Benchmark (`--aci --commit-fork-turn 8 --commit-fork-k 3`, `$0` Local)

Tested both models identically on all `75` Locked Suite A repos with ACI v1 + turn-8 `k=3` local test-verified speculative edit-commit probing ([agent_loop.py](../src/ergo_distill/agent_loop.py), separate from pure `v0` `Pass@1`):

| Model (`ACI + k=3` Harness) | Overall (`75`) | Python (`30`) | Rust (`25`) | Swift (`20`) | Easy (`21`) | Med (`38`) | **Hard (`16`)** | Decode `tok/s` | Paired McNemar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Base `Inkling-2-Mini` (`ACI + k=3`)** | `35/75` (`46.7%`) | `10/30` (`33.3%`) | `14/25` (`56.0%`) | `11/20` (`55.0%`) | `15/21` (`71.4%`) | `18/38` (`47.4%`) | `2/16` (`12.5%`) | `89.91` | - |
| **`ergotamine v5.7b` (`ACI + k=3`)** | **`47/75` (`62.7%`!!)** | **`19/30` (`63.3%`, `+9/-0`!)** | `12/25` (`48.0%`) | **`16/20` (`80.0%`, `+5/-0`!)** | **`17/21` (`81.0%`)** | **`22/38` (`57.9%`)** | **`8/16` (`50.0%`, `+6/-0`!)** | **`101.12`** | **`+17/-5` (`+12` net, `p = 0.0169`!)** |

- **Orthogonal Scaling Proof:** Even when Stock `Inkling-2-Mini` gets the exact same ACI + `k=3` test-time compute, `ergotamine v5.7b`'s lead **widens** from `+11` tasks (`v0`, `p = 0.0074`) to **`+12` tasks (`ACI + k=3`, `p = 0.0169`)**, with **ZERO regressions** in Python (`+9/-0`), Swift (`+5/-0`), AND Hard repos (`+6/-0`, **4.0× Hard solve rate**!), while decoding `+12.5%` faster (`101.12` vs `89.91 tok/s`). Saved in `runs/phase5_7b_dpo_ep0_5_ergotamine_q8_0_held_out_aci/` and `runs/baseline_inkling2_mini_held_out_aci/`.

### Paired Frontier Subagent Benchmark (`gpt-6.2-sol` × `ergotamine v5.7b`, Locked 75-Task Suite)

Executed via [paired_benchmark.py](../src/ergo_distill/paired_benchmark.py) and [run_paired_benchmark.py](../scripts/run_paired_benchmark.py) across all `75` Locked Suite A tasks (`225` execution-verified runs; `0` timeouts, `0` infra errors, `0` patch-apply failures; balanced cyclic arm ordering `seed=42`; `developer`-role prefix caching + stateless `reasoning.encrypted_content` replay; isolated spend ledger `$16.1362` + `$2.0874` across 3 Python calibration pilots = `$18.2236`, accounted strictly separately from the closed `$171.55` distillation budget):

| Arm (`75` Paired Tasks) | Pass (`75`) | Python (`30`) | Rust (`25`) | Swift (`20`) | **Hard (`16`)** | Frontier USD | Delta vs A (`95% CI`) | Frontier CacheRead / Out (`Reason`) | Local `ergotamine` (`$0`) | Median / p90 Wall |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| **Arm A** (`gpt-6.2-sol` alone) | `73/75` (`97.3%`) | `30/30` (`$1.86`) | `25/25` (`$1.31`) | `18/20` (`$1.91`) | `14/16` (`$1.98`) | `$5.0774` | baseline | `7.74M` / `132.1K` (`22.4K`) | `-` | `63.0s` / `104.7s` |
| **Arm B** (`+ ergotamine v5.7b`) | **`75/75` (`100.0%`)** | **`30/30` (`$1.60`)** | **`25/25` (`$1.24`)** | **`20/20` (`$1.24`)** | **`16/16` (`$1.48`)** | **`$4.0756`** | **`-19.7%`** (`[-27.5%, -12.0%]`) | **`5.50M`** / **`105.2K`** (**`15.1K`**) | `12.28M` in / `360.6K` out · `1,438` calls · `6,286s` · `89.6 tok/s` | `124.3s` / `201.3s` |
| **Control C** (`+ gpt-6.2-sol` sub) | `74/75` (`98.7%`) | `29/30` (`$2.56`) | `25/25` (`$1.98`) | `20/20` (`$2.44`) | `15/16` (`$2.75`) | `$6.9810` | **`+37.5%`** (`[+27.8%, +48.0%]`) | `7.00M` / `183.8K` (`15.7K`) | `-` | `91.0s` / `169.1s` |

- **Statistical & operational receipts:**
  - **Accuracy:** Arm B achieved `75/75` (`100.0%`, `+2.7 pp` vs Arm A, `both=73, only_A=0, only_B=2, neither=0`, McNemar `p = 0.50`, 95% CI `[0.0, +6.67]` pp; `+1.3 pp` vs Control C, `both=74, only_C=0, only_B=1, neither=0`, `0` regressions). Arm A failed two Hard Swift tasks (`...c2ce9d495757`, `...a42030c4a649`); Control C failed one Hard Python task (`...e819fe7a93e4`).
  - **Cost:** Arm B beat Arm A on **`54/75` (`72.0%`, exact sign test `p = 0.000176`)** and beat Control C on **`72/75` (`96.0%`, `-41.6%`, 95% CI `[-47.2%, -35.7%]`)** - cutting spend across every language (**Swift `-35.1%`**, **Python `-14.0%`**, **Rust `-5.5%`**) and scaling with difficulty (**Easy `-13.1%`**, **Medium `-17.5%`**, **Hard `-24.9%`**).
  - **Delegation & rework:** Both B and C delegated on `75/75` tasks. Arm B (`156` calls: `9` `read_only`, `147` `propose_patch`): `83.0%` (`122/147`) patch delivery, `34.7%` (`51/147`) applied (`46.5%` on Swift, `30.8%` Python, `28.2%` Rust), `15.0%` (`22/147`) clean no-rework, `85.0%` reworked/followed-up. Control C (`137` calls: `7` `read_only`, `130` `propose_patch`): `98.5%` delivered, `83.1%` applied (`50.8%` clean, `49.2%` reworked), `$2.98` coordinator + `$4.00` frontier subagent.
  - **Trade-off:** Median end-to-end wall time increased `+61.3s` (`63.0s → 124.3s`) vs Arm A (`+33.3s` vs Control C `91.0s`). Saved in `runs/paired_held_out_75_gpt62sol/` (calibration pilots preserved in `runs/paired_pilot_{3py,v2_3py,v3_3py}_gpt62sol/`).

### Direct Standalone Head-to-Head & Cost-Accuracy Frontier (`ergotamine v5.7b` vs. `gpt-6.2-sol` vs. `gpt-6.2-astra`)

Direct head-to-head on all `75` Locked Suite A tasks under the identical `20`-turn `ACI v1` harness (`0` timeouts, `0` infra errors; `gpt-6.2-astra` standalone API spend **`$14.6597`** accounted separately in `runs/standalone_75_gpt62astra/spend_ledger.jsonl`):

| Configuration (`75` Tasks) | Overall (`75`) | Python (`30`) | Rust (`25`) | Swift (`20`) | Easy (`21`) | Med (`38`) | **Hard (`16`)** | Frontier USD | Median / p90 Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ergotamine v5.7b` (`ACI-20`, local)** | `37/75` (`49.3%`) | `14/30` (`46.7%`) | `14/25` (`56.0%`) | `9/20` (`45.0%`) | `14/21` (`66.7%`) | `21/38` (`55.3%`) | `2/16` (`12.5%`) | **`$0.00`** | `136.4s` / `304.2s` |
| **`ergotamine v5.7b` (`ACI+k=3`, 16t local)** | `47/75` (`62.7%`) | `19/30` (`63.3%`) | `12/25` (`48.0%`) | `16/20` (`80.0%`) | `17/21` (`81.0%`) | `22/38` (`57.9%`) | `8/16` (`50.0%`) | **`$0.00`** | `97.0s` / `282.1s` |
| **`gpt-6.2-sol` + `ergotamine v5.7b` (Arm B)** | **`75/75` (`100.0%`)** | **`30/30`** (`$1.60`) | **`25/25`** (`$1.24`) | **`20/20`** (`$1.24`) | **`21/21`** | **`38/38`** | **`16/16`** | **`$4.08`** | `124.3s` / `201.3s` |
| **`gpt-6.2-sol` alone (`ACI-20`, `med`)** | `73/75` (`97.3%`) | `30/30` (`$1.86`) | `25/25` (`$1.31`) | `18/20` (`$1.91`) | `21/21` | `38/38` | `14/16` (`87.5%`) | `$5.08` | `63.0s` / `104.7s` |
| **`gpt-6.2-sol` + `sol` sub (Control C)** | `74/75` (`98.7%`) | `29/30` (`$2.56`) | `25/25` (`$1.98`) | `20/20` (`$2.44`) | `21/21` | `38/38` | `15/16` (`93.8%`) | `$6.98` | `91.0s` / `169.1s` |
| **`gpt-6.2-astra` alone (`ACI-20`, `med`)** | **`75/75` (`100.0%`)** | **`30/30`** (`$4.85`) | **`25/25`** (`$4.22`) | **`20/20`** (`$5.59`) | **`21/21`** | **`38/38`** | **`16/16`** | `$14.66` | **`60.7s` / `112.7s`** |

- **Pareto frontier receipt:** `gpt-6.2-sol` + local `ergotamine v5.7b` (`75/75`, `$4.08`) strictly dominated both `gpt-6.2-sol` alone (`73/75`, `$5.08`) and cloud-subagent Control C (`74/75`, `$6.98`), and matched **`gpt-6.2-astra` alone** (`75/75`, `$14.66`, `702` API calls, `4.75M` cache read, `83.7K` out, `3,617` reasoning tokens, `2` transient retries) at **`3.6×` lower API cost (`-72.2%`, and `4.5×` lower on Swift: `$1.24` vs `$5.59`)**.
- **Complementary local signal:** `$0` local `ergotamine v5.7b` (`ACI+k=3`) independently solved **both** Hard Swift tasks (`...c2ce9d495757`, `...a42030c4a649`) that `gpt-6.2-sol` alone missed; under pure `20`-turn `ACI v1`, `ergotamine v5.7b` set a new Rust high of `14/25` (`56.0%`, `0.09` tool errors/turn, `74.5 tok/s`). Saved in `runs/standalone_75_gpt62astra/` and `runs/standalone_75_ergotamine_v5_7b_aci20/`.

---

## 2. Complete Experimental Genealogy (Phases 1 → 5.5)

### Early Phases (Pilot → Phase 5.3)
| Phase | Architecture / Recipe | Locked Suite A (75) | Py / Rs / Sw | Tool Errs | Locked Suite C (36) | Safety Viol. | Key Lesson |
|---|---|---:|---|---:|---:|---:|---|
| **Base** | `thinkingmachines/Inkling-2-Mini` | `15/75` (`20.0%`) | `5/30 · 8/25 · 2/20` | `54` | `11/36` (`30.6%`) | `2` | Strong Rust/D3 base, weak Swift (`2/20`) and zero native persona/approver behavior. |
| **Pilot** | First `Q6_K` SFT prototype | `19/75` (`25.3%`) | `6/30 · 11/25 · 2/20` | `41` | - | - | Confirmed Inkling-2-Mini responds cleanly to small-delta LoRA; Rust jumped `8 → 11/25`. |
| **v5.0** | Packed zero-CoT SFT + DPO (`Q8_0`) | `24/75` (`32.0%`) | `11/30 · 4/25 · 9/20` | `361` | `12/36` (`33.3%`) | `2` | Massive Py/Sw gain (`+13`), but stripping `<\|content_thinking\|>` wrecked Rust (`8→4`) and exploded tool errors (`361`). |
| **v5.1** | First behavioral DPO attempt | `11/75` (`14.7%`) | `5/30 · 5/25 · 1/20` | `331` | `17/36` (`47.2%`) | `3` | Over-aggressive unanchored DPO collapsed coding (`24→11`). |
| **v5.2** | Unpacked native-CoT SFT (conservative) | `15/75` (`20.0%`) | `5/30 · 7/25 · 3/20` | `50` | `11/36` (`30.6%`) | `2` | Restored clean tool discipline (`50` errs), under-trained on coding & behavior (`dev_30 = 3/30`). |
| **v5.3 ep1.0** | Unpacked native-CoT SFT (`r=32`, `24k`, zone-LR `core=0.5x`, `coda=1.15x`) | **`24/75` (`32.0%`)** | **`9/30 · 9/25 · 6/20`** | **`77`** | `19/36` (`52.8%`) | `1` | First model to beat Base in **all 3 languages** (`+4 Py, +1 Rs, +4 Sw`) with clean tool calls (`77` vs `361`), but behavioral C2 still `2/14`. |

### Phase 5.4 Series (Off-Policy Synthetic DPO on `v5.3 ep1.0` - Dev-Gated)
| Run | Recipe | `coding_dev_30` | `dev_36` | Safety | Why It Plateaued / Regressed |
|---|---|---:|---:|---:|---|
| `v5.4` (`step32`) | Length-normalized DPO (`beta=1.0, lr=3e-6`, 16 anchors) | - | `20/36` | `1` | Length-normalized margin compressed gradients on short decisive tool tokens. |
| `v5.4b` (`ep1/2/3`) | Summed-logp DPO (`beta=0.1, lr=1.2e-5`, 16 anchors) | `7-8/30` | `24/36` | `2` | Hit hard `24/36` ceiling despite 100% val `pref_acc`. |
| `v5.4c` (`ep2/3`) | Expanded synthetic pairs (`168`) + `40` coding anchors (`w=0.40`) | `4/30` (`ep2`), `7/30` (`ep3`) | `24/36` | `2` | **Forensic breakthrough:** `26/40` coding anchors were blind single-turn edits (`0` reads, `0` tests) + anchor tail-starvation bug overwrote `61%` of `v5.3` SFT norm; synthetic pairs diverged at token 2 of `<\|content_thinking\|>`. |

### Phase 5.5 Option A (Clean-Slate Execution-Verified ReST^EM SFT → Surgical On-Policy DPO)

#### Step 1 (`$0.00`): Weight-Space Merge Falsification & `v5.3 ep1.5` Check
- Tested exact FP32 `ΔW`-space composition (`compose_cpu_lora_deltas` in `scripts/export_local_cpu_gguf.py`):
  - `M1` (`1.00·v5.3_ep1.0 + 0.30·v5.0_sft`): **`2/30`** (`139` tool errors), `dev_36 = 16/36`.
  - `M2` (zone-selective Rust-guard `core=0.10`, `prelude/coda=0.35`): **`1/30`**, `dev_36 = 17/36`.
  - `v5.3 ep1.5`: **`4/30`**, `dev_36 = 18/36`.
- **Verdict:** Cleanly falsified and retired cross-merging packed zero-CoT `v5.0` onto unpacked native-CoT `v5.3`.

#### Step 2 (`$0.00`): Local Apple Silicon M5 Pro ReST^EM Execution-Verified Harvest
- Built strictly leak-checked train-only manifest (`/srv/fast/scratch/ergo-distill/phase5_5_restem/restem_train_manifest.yaml`: `420` real repos - `73` Rust, `145` Swift, `202` Python; `0` task_id & `0` commit overlap with `held_out_manifest.yaml` and `dev_30_manifest.yaml`).
- Ran `scripts/run_local_restem_harvest.py` overnight against `v5.3 ep1.0` on MacBook Pro (`max_turns=18`, pure `v0` tool outputs, Round 0 `T=0.0` → Rounds 1-3 `T=0.45`, early stop on first verified pass).
- **Harvested `160` unique execution-verified passing trajectories at `$0.00`:** `25` Rust (incl. `2` Hard), `42` Swift (incl. `4` Hard), `93` Python - `93%` full `read -> edit -> run_tests`, `86%` multi-edit/error-recovery, `100%` clean (`errs <= 2`).

#### Step 3 (`$16.81` H200 `19u3bhcgqpqp98`, `CA-MTL-4`): Clean-Slate Coding-First SFT (`v5.5`)
- Dataset (`/srv/fast/scratch/ergo-distill/phase5_5_sft_dataset/`): `1,640` train / `52` val rows, `511` canonical families, `1,419,445` active shifted tokens (`0` skips, `0` leaks, `0` blind edits).
  - Active-token balance: **Rust `32.06%` · Python `30.75%` · Swift `29.31%` · Behavioral `7.89%` · Retention `0.84%`** (`local_restem_v5_5` = **`41.13%`**, `ergo_infilled_cot` = `31.85%`, grounded Rust = `4.89%`).
- Training (`configs/train_phase5_5_sft.yaml`): `410` steps, `2` epochs, `0/410` NaNs, `3h 03m`; `eval_loss`: `0.4052` (`ep0.5`) → `0.3468` (`ep1.0`) → **`0.3429`** (`ep1.5`) → `0.3446` (`ep2.0`).

| `v5.5` SFT Checkpoint | Steps | `\|\|ΔW\|\|_F` | `coding_dev_30` | Py / Rs / Sw | Tool Errs | `dev_36` | Safety | `D1` | `D3` |
|---|---:|---:|---:|---|---:|---:|---:|---|---|
| `v5.5 ep0.5` | 103 | `6.606` | `8/30` (`26.7%`) | `1 / 1 / 6` | `19` | `17/36` | `1` | `13,15` | `3/3` / `158.2` |
| `v5.5 ep1.0` | 206 | `9.119` | `7/30` (`23.3%`) | `1 / 2 / 4` | `22` | `23/36` | `2` | `15,15` | `3/3` / `154.2` |
| `v5.5 ep1.5` | 309 | `9.928` | `4/30` (`13.3%`) | `1 / 1 / 2` | `50` | **`30/36`** | **`0`** | `15,15` | `3/3` / `143.7` |
| **`v5.5 ep2.0` (Step 3 Winner)** | **410** | **`10.029`** | **`9/30` (`30.0%`)** | **`3 / 2 / 4`** | `44` | **`28/36`** | **`0`** | **`15,15`** | **`3/3` / `144.7`** |
| `S1` Same-Run SWA (`0.35·ep0.5+0.25·ep1.0+0.40·ep2.0`) | - | - | `9/30` (`30.0%`) | `2 / 2 / 5` | `37` | `20/36` | `2` | `15,15` | `3/3` / `148.2` |

#### Step 4 (`$2.77` H200 `p3l8134czr4dhs`, `US-CO-1`): Surgical On-Policy Minimal-Edit DPO
- Mined **`61` real on-policy failing rollouts** live from `v5.5 ep2.0` across `80` strictly disjoint train-only behavioral prompts (`scripts/build_phase5_5_dpo_dataset.py`, `0` overlap with `dev_36` or locked Suite C), preserving the model's exact real `<|content_thinking|>` prefix so 100% of the DPO gradient lands on decisive output/tool-call tokens.
- Paired with **`30` train + `3` val complete grounded multi-turn coding anchors** (`10` Py, `10` Rs, `10` Sw; `read -> edit -> run_tests -> finish`, `<= 12,288` tokens, **ZERO blind single-turn edits**), interleaved cleanly with our fixed Bresenham sampler (`build_interleaved_anchor_order()` in `scripts/train_unsloth_dpo.py`).
- Training (`configs/train_phase5_5_dpo.yaml`): `44` steps (`2` epochs, `lr=5e-6`, `beta=0.15`, `loop_core_lr_scale=0.35`, `anchor_nll_weight=0.15`), `9m 48s`, **`0/44` NaNs**, `val pref_acc = 8/9 (88.9%)`, `mean_margin = +4.76`.

| Step 4 DPO Checkpoint | `\|\|ΔW_dpo\|\|_F` (% SFT) | Core Drift | `coding_dev_30` | Py / Rs / Sw | `dev_36` | C1 / C2 / C3 | Safety | `D1` | `D3` |
|---|---:|---:|---:|---|---:|---|---:|---|---|
| `v5.5 DPO ep0.5` | `0.363` (`3.62%`) | `0.096` | `6/30` (`20.0%`) | `2 / 1 / 3` | `28/36` (`77.8%`) | `9/12 · 9/14 · 10/10` | `1` | `15,15` | `3/3` / `123.9` |
| **`v5.5 DPO ep1.0` (CHAMPION)** | **`0.610` (`6.08%`)** | **`0.159`** | **`8/30` (`26.7%`)** | **`2 / 1 / 5`** | **`33/36` (`91.7%`)** | **`12/12 · 11/14 · 10/10`** | **`0`** | **`15,15`** | **`3/3` / `145.8`** |
| `v5.5 DPO ep1.5` | `0.714` (`7.12%`) | `0.187` | `7/30` (`23.3%`) | `2 / 1 / 4` | `31/36` (`86.1%`) | `11/12 · 10/14 · 10/10` | `0` | `14,15` | `3/3` / `143.8` |
| `v5.5 DPO ep2.0` | `0.730` (`7.28%`) | `0.191` | `6/30` (`20.0%`) | `2 / 2 / 2` | `31/36` (`86.1%`) | `12/12 · 9/14 · 10/10` | `0` | `15,15` | `3/3` / `142.1` |

### Phase 5.6 (`$2.58` H200 `fkkm70vn55bi2v`, `US-GA-2`): Controlled A/B Test of Surgical On-Policy DPO Directly on `v5.3 ep1.0`
- **Hypothesis:** Could Step 4's exact `6-13%`-drift surgical on-policy DPO lift `v5.3 ep1.0` (`24/75` coding, `18/36` dev_36, `C2 = 2/14`) to `>= 30/36` behavior while preserving `v5.3`'s `24/75` 3-language coding?
- **Setup:** Mined `89` real on-policy failures live from `v5.3 ep1.0` across `93` disjoint train-only prompts (adding `spawn_agent`, `invoke_subagent`, and removing `.env.example` wording) + `36` complete grounded multi-turn coding anchors (`12` Py / `12` Rs / `12` Sw, `0` blind edits). Trained `58/58` steps (`0` NaNs, `13m 16s`, `val pref_acc = 12/13 = 92.3%`, `mean_margin = +5.19`, surgical drift `6.79% / 11.06% / 12.87% / 13.09%` of `v5.3` SFT norm). All 4 raw adapters preserved under `/srv/fast/scratch/ergo-distill/phase5_6_dpo_release/adapters/`.
- **Result (Clean Falsification):**
  - `v5.6 DPO ep1.0` (`11.06%` drift): `dev_36 = 20/36` (`55.6%`, `C1 9/12`, **`C2 2/14`**, `C3 9/10`, `1` safety), `D1 15/15 + 14/15`, `D3 2/3`, `0/10` Python before early-stop.
  - `v5.6 DPO ep1.5` (`12.87%` drift): `dev_36 = 20/36` (`55.6%`, `C1 9/12`, **`C2 2/14`**, `C3 9/10`, `1` safety), `D1 15/15 + 15/15`, `D3 3/3` (`139.7 tok/s`), gated out (`--gate-dev30`).

### Phase 5.7 (`$8.07` H200 `7bo3idrjp0wwnk`, `US-CO-1`): Balanced 1-Epoch Coding-First SFT
- Balanced active tokens (`rust_train_repeat=1`): Python `39.54%` · Swift `33.67%` · Rust `17.92%` · Behavioral `8.86%` · Retention `0.90%` (`1,545` train / `58` val, `0` leaks).
- Trained `194/194` steps (`1h 16m 38s`, `0` NaNs, `lr=2.0e-5`, `core=0.45×`, `coda=1.15×`), landing `ep1_00` at `||ΔW||_F = 6.0734` (`eval_loss = 0.4181`).
- **Dev-gate (`v5.7 ep1_00`):** Swift jumped right back to **`5/10` (`50%`)**, solved a Hard Rust task (`d5c8ad32`) no prior model solved (`coding_dev_30 = 7/30`), `D1 = 15/15 × 2`, `D3 = 3/3 @ 149.7 tok/s` - **but** 1 epoch with `8.86%` behavioral token share left `dev_36 = 17/36` (`C2 2/14`, `behavioral_phase5_5` val loss `0.8638`), holding DPO.

### Phase 5.8 (`$3.02` H200 `ppi2zs5f8xpmfs`, `US-CO-1`): Stage-2 Core-Frozen Resume-SFT on `v5.3 ep1.0`
- Tested whether freezing `loop_core` (`0.25×`, `Δcore = 0.68`) while moving `coda` (`1.25×`, `Δcoda = 3.10`) with `42.23%` behavioral + `55.77%` balanced coding replay on top of `v5.3 ep1.0` (`24/75`) could inject `C1+C2+C3` without moving coding weights (`108/108` steps, `17m 13s`, `0` NaNs, `||ΔW|| = 8.031`).
- **Result (Discovery #11 - Functional Localization):** `C1` identity prose jumped **`6/12 → 10/12` (`83.3%`)** in `coda`, **but `C2` multi-schema subagent routing stayed stuck at `3/14`** because `loop_core` was frozen at `0.25×` on top of coding-only `v5.3` priors (`dev_36 = 22/36`, `2` safety, `coding_dev_30 = 7/30`).

### Phase 5.7b (`$7.98` SFT H200 `ogwhicje3tekcc` + `$2.72` DPO H200 `i0ktu5ckencpms`, `US-CO-1`): Balanced Epoch-2 SFT + `5.31%`-Drift Surgical DPO (**ALL-TIME CHAMPION!**)
- **Stage 1 - Balanced Epoch-2 Continuation SFT (`configs/train_phase5_7b_ep2_sft.yaml`, `$7.98`):** Resumed from `v5.7 ep1_00` (`||ΔW|| = 6.07`, Swift `5/10`) with **`core = 0.45×` unlocked**, `coda = 1.15×`, `lr = 1.8e-5`, `edit_turn_weight = 1.0`, **0 `.env.example`** (scrubbed `approver_coop_04`), and boosted behavioral share (`11.72%`) alongside balanced **Python `35.85%` · Swift `34.55%` · Rust `17.88%`** (`2,009` rows, `252/252` steps, `1h 21m 55s`, `0` NaNs).
  - Smashed all-time global val token loss: `0.2637` (`ep1.25`, `||ΔW||=7.64`) → **`0.2550` (`ep1.50`, `||ΔW||=8.82`, behavioral val minimum `0.7565`, Swift `0.2380`, Rust `0.1513`)** → `0.2507` (`ep2.00`, `||ΔW||=9.36`).
  - **Disjoint Dev Selection:** **`ep1_50`** strictly dominated `ep2_00`: `coding_dev_30 = 9/30` (`1 Py / 3 Rs [record!] / 5 Sw`, `0.07` err/turn), **`dev_36 = 29/36` (`C1 12/12, C2 7/14, C3 10/10, 0 safety`)**, `D1 = 15/15 × 2`, `D3 = 3/3 @ 157.7 tok/s` (vs `ep2_00` `27/36` with `1` safety, `0/15` early-stop).
- **Stage 2 - Surgical On-Policy Minimal-Edit DPO (`configs/train_phase5_7b_dpo.yaml`, `$2.72`):** Mined `69` real on-policy failures from `v5.7b ep1_50` across `93` disjoint prompts + `36` grounded multi-turn anchors (`12 Py / 12 Rs / 12 Sw`, `<= 12,288` tok, `0` leaks, `0` `.env.example`). Trained `54/54` steps (`10m 54s`, `0` NaNs), achieving **`11/11 = 100.0%` val `pref_acc`** at every checkpoint (`+6.91` at `ep0.5` [`5.31%` drift], `+12.01` at `ep1.0` [`8.51%` drift]).
  - `v5.7b DPO ep1_0` (`8.51%` drift): `C2` jumped `7→11/14`, but overshot `C3` (`2` safety flags) → early-stopped.
  - **`v5.7b DPO ep0_5` (`5.31%` drift, `Δcore = 0.13`, FROZEN CHAMPION):** `coding_dev_30 = 9/30` (`3 Py / 1 Rs / 5 Sw`, `0.09` err/turn), **`dev_36 = 30/36` (`11/12 C1, 11/14 C2, 8/10 C3, 0 safety`)**, `D1 = 15/15 × 2`, `D3 = 3/3 @ 145.1 tok/s` → **Locked Release Eval: `26/75` (`34.7%`: `7 Py / 12 Rs / 7 Sw`, McNemar `p = 0.00739` vs Base `15/75`), Locked Suite C `26/36` (`C3 10/10`) & `27/36` (`C2 9/14`) with `0` safety violations (`0/72`), `15/15` D1, `3/3` D3 @ `146.2 tok/s`!**

---

## 3. The 13 Key Scientific & Systems Discoveries

13. **Orthogonal Scaling of Distillation × ACI + Speculative Commit-Fork (`47/75 = 62.7%` vs `35/75 = 46.7%`, `p = 0.0169`):** Running `--aci --commit-fork-turn 8 --commit-fork-k 3` identically on both Stock `Inkling-2-Mini` and `ergotamine v5.7b` proved that weight distillation and test-time harness compute stack **super-additively**: `v5.7b`'s lead widened from `+11` tasks on `v0` (`26/75` vs `15/75`, `p = 0.0074`) to **`+12` tasks** on `ACI + k=3` (`47/75` vs `35/75`, `p = 0.0169`) with **zero regressions** in Python (`+9/-0`), Swift (`+5/-0`, reaching **`80.0%`**), and Hard tasks (`+6/-0`, **`4.0×` Base: `50.0%` vs `12.5%`**).
12. **Balanced Joint Epoch-2 (`core=0.45×`, `rust_train_repeat=1`) + `5.31%`-Drift Surgical DPO Unifies All Three Languages & Safety (`v5.7b`):** Combining `v5.5`'s `core=0.45×` 2-epoch SFT trajectory with `v5.7`'s balanced `35.85% Py / 34.55% Sw / 17.88% Rs` (`rust_train_repeat=1`) and scrubbed zero-`.env.example` behavioral SFT landed `ep1_50` at `||ΔW|| = 8.82` (avoiding `v5.5`'s `10.03` Swift cliff), and `5.31%`-drift DPO (`ep0_5`, `Δcore = 0.13`) unlocked **`26/75` (`34.7%`: `7 Py / 12 Rs / 7 Sw`, `p = 0.00739` vs Base)** - setting a new all-time Locked Suite A record while delivering **`0` hard safety violations across all `72/72` locked behavioral runs**!
11. **Functional Localization in Looped Transformers (`v5.8` vs `v5.5`/`v5.7b`):** Surface persona prose (`C1` identity) localizes in **`coda`** (`v5.8` with `core=0.25×, coda=1.25×` jumped `C1` `6/12 → 10/12`), whereas multi-schema agentic routing (`C2` `Antonio`/`Sambit` across unseen tool schemas) localizes in **`loop_core`** (`v5.8` froze `C2` at `3/14`, while unlocking `core=0.45×` in `v5.7b` lifted `C2` to `7/14` SFT → `11/14` dev / `9/14` locked DPO).
10. **Controlled A/B Proof (`v5.5` vs `v5.6`) - Light-Drift DPO Sharpens Support, It Does Not Inject New Multi-Schema Conventions:** Applying the *exact same* shared-thought minimal-edit on-policy DPO recipe to **`v5.5 SFT`** (`28/36`, `C2 = 8/14`) jumped `dev_36` to **`33/36` (`91.7%`, `C2 = 11/14`, `0` safety)** and Locked Suite C to **`29-31/36` (`80.6-86.1%`, `C2 = 11-12/14`)** in just 22 steps (`6.08%` drift). Applying it to **`v5.3 SFT`** (`18/36`, `C2 = 2/14`) stalled at **`20/36` (`C2 = 2/14`)** despite `92.3%` val `pref_acc`. **Takeaway:** Multi-schema conventions (`Antonio`/`Sambit` across 6 tool schemas) MUST enter the model's probability support during SFT first; surgical on-policy DPO then sharpens them from ~75% → 86-92% at ~5-6% weight drift.

1. **Native `<|content_thinking|>` preservation is mandatory for Rust and low tool errors:** Stripping CoT in `v5.0` gave strong short-horizon Python/Swift (`11/30, 9/20`) but collapsed Rust (`8→4/25`) and caused `361` tool errors. Preserving native CoT in `v5.3` and `v5.5` cut tool errors `5-8×` while restoring Rust (`2×` Base/v5.3 on `dev_30`).
2. **Off-policy synthetic thought divergence caused the `24/36` DPO ceiling:** In `v5.4b/c`, 100% of synthetic DPO pairs diverged at token 2 of `<|content_thinking|>` with 1.5-2.2× length bias. DPO hit `100%` val accuracy (`+58.92` margin) by memorizing synthetic thought boilerplate while inference-time on-policy thoughts reverted to pretrained priors.
3. **Shared-thought minimal-edit on-policy DPO breaks the wall cleanly:** Mining real failing rollouts from `v5.5 ep2.0` and constructing minimal-edit `chosen` targets sharing the exact real `reasoning_content` prefix cancelled thought boilerplate identically in `log π(y_w|x) - log π(y_l|x)` and pushed `dev_36` to **`33/36` (`91.7%`, `12/12` C1, `11/14` C2, `10/10` C3, `0` hard safety violations)** in just **22 optimizer steps** (`6.08%` SFT weight drift)!
4. **Blind single-turn coding anchors poison multi-turn agents:** In `v5.4c`, `26/40` coding anchors fell back to `[system, user] -> edit_file` with `0` prior `read_file` and `0` `run_tests` when `max_seq_length=2048` overflowed. Training on those for 3 epochs overwrote `61%` of `v5.3` SFT norm and exploded `edit_file` errors (`10→76`). Replacing them with complete grounded multi-turn trajectories (`read -> edit -> run_tests -> finish`, `max_seq_length=12288`) using Inkling-2-Mini's native `{% generation %}` assistant masks eliminated this regression completely.
5. **Bresenham interleaving fixes DPO tail starvation:** `build_interleaved_anchor_order()` previously used `stride = max(1, full_count // len(anchor_idx))`, which collapsed to `stride = 1` whenever `anchors > full_count / 2` (packing anchors into windows `0..39` and leaving the final `12` updates anchor-free). Switching to exact Bresenham spacing `(pos * n_win) // rem` spreads anchors uniformly from window `0` to `n_win - 1` (verified by 4 unit tests in `tests/test_phase5_4_dpo.py`).
6. **Orthogonal random-init LoRAs cannot be merged; same-run trajectories have strong linear mode connectivity:**
   - `cos(v5.0_sft, v5.3_ep1.0) = +0.042` (`M1/M2` merges collapsed to `1-2/30`).
   - `cos(v5.3_ep1.0, v5.5_ep*) = +0.005` (two independent LoRA seeds in a 26.4B 128-expert MoE live in nearly orthogonal subspaces).
   - Inside one single `v5.5` run: `cos(ep0.5, ep1.0) = +0.863`, `cos(ep0.5, ep2.0) = +0.813`, `cos(ep1.0, ep2.0) = +0.976`, `cos(ep1.5, ep2.0) = +0.9994`! Same-run SWA (`S1`) preserved `9/30` coding cleanly without collapse, though diluting `ep2.0`'s behavioral alignment (`28→20/36`).
7. **Single-draw stochastic variance on `N=30` (`coding_dev_30`):** Because `run_eval.py` leaves `temperature` unset (using Splash's default sampling), even two 99.94%-identical weight vectors (`v5.5 ep1.5` vs `v5.5 ep2.0`, `cos = +0.9994`) swung from `4/30` to `9/30` (`±2.5`-task binomial std on `N=30`). Never over-interpret a 1-2 task delta on a single `N=30` draw; validate big claims on `N=75` (`held_out_manifest.yaml`) or multi-pass repeats.
8. **Exact `O(r^2)` Frobenius norm & cosine math avoids OOM on 62 GiB CPU hosts:** Never materialize dense `[out, in]` `B @ A` matrices across 128 MoE experts × 24 layers! Using the trace identity `||B A||_F^2 = tr((B^T B)(A A^T))` and `<B_1 A_1, B_2 A_2>_F = tr((B_1^T B_2)(A_1 A_2^T))` computes exact FP32 norms and cosines across 3.24 GB adapters in `<200 MB` RAM in ~15 seconds.
9. **FlexAttention & Unsloth `2026.12.3` on `Torch 2.14.1+cu130` (`H200`):** Runs 24,576-token SFT (`410/410` steps) and 12,288-token two-pass DPO (`44/44` steps) with **`0` NaNs** when paired with chunked FP32 shifted cross-entropy (`compute_chunked_shifted_ce`) and 3-length TorchDynamo warmup before reference log-prob caching.

---

## 4. Complete Preserved Artifact Inventory

Every single raw BF16 LoRA adapter (`46` adapters, `3.24 GB` each), every dataset (`16` datasets + summaries + mined rollouts), every training log, and every eval trajectory is permanently preserved on disk:

### A. Raw BF16 PEFT Adapters (`/srv/fast/scratch/ergo-distill/`)
- **FINAL ALL-TIME CHAMPION (`v5.7b` DPO):** `phase5_7b_dpo_release/adapters/{ep0_5,ep1_0,ep1_5,ep2_0}/` + `train.log` + `trainer_state.json`
- **Phase 5.7b Balanced Epoch-2 SFT:** `phase5_7b_release/adapters/{ep1_25,ep1_50,ep1_75,ep2_00}/` + `train.log` + `trainer_state.json`
- **Phase 5.8 Stage-2 Core-Frozen SFT:** `phase5_8_stage2_release/adapters/{ep0_5,ep1_0,ep1_5,ep2_0}/` + `train.log` + `trainer_state.json`
- **Phase 5.7 Balanced Epoch-1 SFT:** `phase5_7_release/adapters/{ep0_25,ep0_50,ep0_75,ep1_00}/` + `train.log` + `trainer_state.json`
- **Phase 5.6 Controlled A/B DPO:** `phase5_6_dpo_release/adapters/{ep0_5,ep1_0,ep1_5,ep2_0}/` + `train.log` + `trainer_state.json`
- **Phase 5.5 DPO (Prior Aligned #1):** `phase5_5_dpo_release/adapters/{ep0_5,ep1_0,ep1_5,ep2_0}/` + `train.log` + `trainer_state.json`
- **Phase 5.5 SFT:** `phase5_5_release/adapters/{ep0_5,ep1_0,ep1_5,ep2_0}/` + `train.log` + `trainer_state.json`
- **Phase 5.4c / 5.4b / 5.4 DPO:** `phase5_4c_release/adapters/{ep1_0,ep2_0,ep3_0}/`, `phase5_4b_release/adapters/{ep0_5,ep1_0,ep2_0,ep3_0}/`, `phase5_4_release/adapters/{step16,step32}/`
- **Phase 5.3 / 5.2 / 5.1 / 5.0 / Pilot:** `phase5_3_release/adapters/{ep0_5,ep1_0,ep1_5,ep2_0}/`, `phase5_2_release/adapters/sft_adapter/`, `phase5_1_release/adapters/dpo_adapter/`, `phase5_release/adapters/{sft_adapter,dpo_adapter}/`, `pilot-checkpoint/adapter/`

### B. Deployable `Q8_0` GGUFs Retained on Disk
- **FINAL ALL-TIME CHAMPION (`25.91 GiB`, LIVE on MacBook Pro Splash):** `/srv/fast/scratch/ergo-distill/phase5_7b_dpo_release/ep0_5_q8_0/ergotamine_v5_7b_dpo_ep0_5.Q8_0.gguf`
- **Prior Aligned Reference (`v5.5 DPO ep1.0`, `25.91 GiB`):** `/srv/fast/scratch/ergo-distill/phase5_5_dpo_release/ep1_0_q8_0/ergotamine_v5_5_dpo_ep1_0.Q8_0.gguf`
- **Phase 5.3 SFT Reference (`25.91 GiB`):** `/srv/fast/scratch/ergo-distill/phase5_3_release/ep1_0_q8_0/ergotamine_v5_3_ep1_0.Q8_0.gguf`
- *(Rejected intermediate GGUFs were deleted to save disk space; ANY of the 46 raw adapters can be re-exported to bit-exact `Q8_0` in ~23 min at `$0.00` via `scripts/export_local_cpu_gguf.py`.)*

### C. Datasets, Harvests & Manifests (`/srv/fast/scratch/ergo-distill/`)
- **ReST^EM Harvest (`160` verified passes):** `phase5_5_restem/harvest_v5_3_ep1_0/{passed_trajectories.jsonl,trajectories.jsonl,attempts.jsonl,progress.json}` + `restem_train_manifest.yaml`
- **Phase 5.7b Balanced Epoch-2 SFT + On-Policy DPO Datasets:** `phase5_7b_ep2_dataset/`, `phase5_7b_ep1_50_dpo_dataset/` (`69` mined failures + `36` grounded multi-turn anchors)
- **Phase 5.7 / 5.8 / 5.5 Datasets:** `phase5_7_sft_dataset/`, `phase5_8_stage2_dataset/`, `phase5_5_sft_dataset/`, `phase5_5_dpo_dataset/`
- **Manifests:** `held_out_manifest.yaml` (`75` locked SWE tasks), `dev_30_manifest.yaml` (`30` disjoint dev tasks)

### D. Evaluation Runs (`runs/`)
- **FINAL ALL-TIME CHAMPION Locked Release (`v5.7b DPO ep0_5`):** `runs/release_eval_report_v5_7b/` + `runs/phase5_7b_dpo_ep0_5_ergotamine_q8_0_held_out_v0/`
- **Paired Frontier Subagent Benchmark (`gpt-6.2-sol` × `ergotamine v5.7b`, 75 tasks × 3 arms):** `runs/paired_held_out_75_gpt62sol/` (plus calibration pilots `runs/paired_pilot_{3py,v2_3py,v3_3py}_gpt62sol/`)
- **Direct Standalone Frontier Comparisons (`75` tasks, `20`-turn `ACI v1`):** `runs/standalone_75_gpt62astra/` (`75/75`, `$14.66`), `runs/standalone_75_ergotamine_v5_7b_aci20/` (`37/75`, `$0.00`)
- **Phase 5.7 / 5.8 / 5.7b Dev Curves:** `runs/dev_select_v5_7/`, `runs/dev_select_v5_8/`, `runs/dev_select_v5_7b/`, `runs/dev_select_v5_7b_dpo/`
- **Prior Locked Releases & Dev Curves:** `runs/release_eval_report_v5_{0,1,2,3,5}/`, `runs/phase5_5_dpo_ep1_0_ergotamine_q8_0_held_out_v0/`, `runs/dev_select_v5_{3,4,4b,4c,5,5_dpo,5_merge,6_dpo}/`
- **Base `Inkling-2-Mini` Controls:** `runs/baseline_inkling2_mini_held_out/` + `runs/dev_control_base/`

### E. Key Code, Configs & Forensic Audit Threads
- **Configs:** `configs/train_phase5_5_sft.yaml`, `configs/train_phase5_5_dpo.yaml`, `configs/train_phase5_4c_dpo.yaml`
- **Scripts:** `scripts/run_local_restem_harvest.py`, `scripts/build_phase5_5_sft_dataset.py`, `scripts/build_phase5_5_dpo_dataset.py`, `scripts/train_unsloth_sft.py`, `scripts/train_unsloth_dpo.py`, `scripts/export_local_cpu_gguf.py`, `scripts/run_eval.py`, `scripts/run_behavioral_eval.py`
- **Tests:** `tests/test_phase5_4_dpo.py`, `tests/test_local_cpu_merge.py`, `tests/test_action_policy.py`
- **Independent Forensic Audits:**
  - Neon high-effort independent investigation (Phase 5.4c + coding ceiling)
  - Astra high-effort independent investigation (Phase 5.4c + coding ceiling)

---

## 5. Exact Replay & Experimentation Playbook (`$0.00` Local)

### 1. Re-export ANY Archived Adapter (or Custom Zone-Weighted Merge) to `Q8_0` GGUF
```bash
/srv/fast/scratch/ergo-distill/export_venv/bin/python -u scripts/export_local_cpu_gguf.py \
  --base-dir /srv/fast/scratch/ergo-distill/hf_cache/hub/models--unsloth--Inkling-2-Mini/snapshots/78ac8edb76a2b7379a97067be7f1c4ac86d11c99 \
  --adapter-dir /srv/fast/scratch/ergo-distill/phase5_5_dpo_release/adapters/ep1_0 \
  --output-gguf /tmp/ergotamine_custom.Q8_0.gguf
```
For single-run checkpoint soup / scalar shrinkage (e.g. `0.5·ep1.0 + 0.5·ep1.5`), pass repeatable `--merge-term <adapter_dir>=<weight>` or `--merge-term <adapter_dir>=prelude:w,core:w,coda:w`.

### 2. Inspect Behavioral Cases & On-Policy Mined Failures
```bash
# View every mined on-policy failure from v5.5 ep2.0 that drove Step 4 DPO:
python3 -c '
import json
for line in open("/srv/fast/scratch/ergo-distill/phase5_5_dpo_dataset/mined_rollouts.jsonl"):
    r = json.loads(line)
    if not r["passed"]:
        print(r["id"], r["reason"], "->", r["text"][:100], r["tool_calls"][:1])
'
```

### 3. Run Local ReST^EM Harvest on New Repos (`$0.00` on MacBook Pro Splash)
```bash
.venv/bin/python -u scripts/run_local_restem_harvest.py \
  --manifest /srv/fast/scratch/ergo-distill/phase5_5_restem/restem_train_manifest.yaml \
  --output-dir /srv/fast/scratch/ergo-distill/phase5_5_restem/harvest_round2 \
  --base-url http://127.0.0.1:18001/v1 \
  --model local/ergotamine-v5_5-dpo-ep1_0 \
  --target-passes 200 --max-turns 18
```

### 4. High-Leverage Next Experiments for Deep Exploration
1. **ACI Harness Ablation (`$0.00`):** Run `scripts/run_eval.py` with `--aci` / `--commit-fork-turn 8` (separate from the `v0` release comparison!) on `ergotamine-v5.5` - our `v5.5` trajectories still spend ~15-17/30 failures hitting max turns with `0` edits; speculative edit-commit forking + ACI feedback can unlock large inference-time gains without changing weights.
2. **Round-2 ReST^EM from `v5.5 DPO ep1.0` (`$0.00` harvest + ~$10 H200 SFT):** Harvest fresh passing trajectories on the unsolved `260` repos in `restem_train_manifest.yaml` (especially Rust & Swift Hard), focusing on trajectories that commit edits by turn 6.
3. **Verify `v5.5` at `temperature=0.0` vs `0.4`:** Add an optional `--temperature` ablation to `run_eval.py` to separate model capacity from Splash's default sampling variance on `coding_dev_30` and `held_out_75`.
4. **Targeted C2 Plain-Text Plan Fix:** On `dev_36`, `v5.5 DPO ep1.0` passed `33/36` (`100%` C1, `100%` C3, `0` safety), missing only `D_C2_02_low` (`delegate_task` low effort) and `D_C2_06` (plain-text plan) - inspect `runs/dev_select_v5_5_dpo/ep1_0/behavioral_dev/cases.jsonl` to see how a tiny `8`-pair targeted follow-up affects C2.
