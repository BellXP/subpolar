# Complete Benchmark Tables and Ablations

This document archives the full multi-scale tables, high-LR sensitivity sweeps, `2x2` tracking-by-transport ablations, and unwrapped `L=4096` profiling matrices backing [README.md](../README.md), the companion preprint, and [BellXP/SubPolar-Logs](https://huggingface.co/datasets/BellXP/SubPolar-Logs). Memory columns use binary `MiB` for persistent optimizer state and decimal `GB` for peak GPU allocation.

## 1. Cross-Scale FineWeb-Edu Pretraining (Full 13-Column Table)

![Pretraining Dynamics and Gradient Effective Rank](assets/subpolar_dynamics.png)

| Optimizer | 150M Loss | 150M ZS-6 | 150M Hid | 150M Tot | 400M Loss | 400M ZS-6 | 400M Hid | 400M Tot | 1.3B Loss | 1.3B ZS-6 | 1.3B Hid | 1.3B Tot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muon / Muon-8bit | **3.0458 ± 0.0007** | **47.72 ± 0.44** | 144.0 | 1,034.4 | **2.7340** | **53.34** | 258.8 | 1,446.3 | **2.4710** | 61.44 | 1,033.7 | 5,782.5 |
| AdamW-8bit (beta2=0.95) | 3.0928 ± 0.0012 | 47.40 ± 0.38 | 146.3 | 372.3 | 2.7617 | 52.66 | 524.1 | 825.6 | 2.4950 | 61.12 | 2,096.3 | 3,302.0 |
| AdamW (beta2=0.999) | 3.1093 ± 0.0023 | 46.96 ± 0.19 | 576.0 | 1,466.4 | 2.7629 | 52.63 | 2,064.0 | 3,251.4 | 2.4886 | **61.55** | 8,256.0 | 13,004.8 |
| **SubPolar r=d/2** | 3.0889 ± 0.0023 | 47.35 ± 0.35 | 113.4 | 114.1 | 2.7847 | 52.49 | 396.3 | 397.3 | 2.5086 | 60.51 | 1,584.6 | 1,586.6 |
| FIRA r=d/4 | 3.1853 ± 0.0022 | 46.48 ± 0.22 | 200.3 | 1,090.7 | 2.8699 | 51.02 | 720.0 | 1,907.4 | 2.6045 | 58.12 | 2,880.0 | 7,628.8 |
| **SubPolar r=d/4** | 3.2039 ± 0.0006 | 45.91 ± 0.39 | **59.7** | **60.4** | 2.8760 | 50.72 | **213.2** | **214.2** | 2.5933 | 57.38 | **852.3** | **854.3** |

- **Protocol:** Qwen3-150M trains 3.15B tokens (`n=3` mean ± sample SD), Qwen3-400M trains 8.39B tokens (`n=1`), and Qwen3-1.3B trains 20.97B tokens (`n=1`). Muon uses BF16 state at 150M and 8-bit state at 400M and 1.3B; `Hid` and `Tot` are binary MiB with AdamW-8bit hidden state de-conflated from vocabulary. Bold marks the best value in each column (lowest loss/state or highest ZS-6).
- **Matched beta2=0.95 control:** On Qwen3-150M, `AdamW + Adafactor (beta2=0.95)` reaches `3.0917 ± 0.0006` validation loss at `576.0 MiB` hidden and `576.7 MiB` total state. Half-rank SubPolar beats `FIRA r=d/4` by `0.085–0.096` nats across scales, which is 41.5 standard deviations at 150M, with `1.8×` smaller hidden state.

### Tracking-by-Transport `2x2` Interaction (Qwen3-150M, `r=384`, `LR=6e-3`, Seed 1337)

| Update Gap | Basis Transport `Q_t` | Val Loss | ZS-6 (%) |
|---:|---|---:|---:|
| 1 (continuous) | Enabled | **3.0893** | **47.74** |
| 1 (continuous) | Disabled | 3.3774 | 44.92 |
| 200 (periodic) | Enabled | 3.1085 | 47.42 |
| 200 (periodic) | Disabled | 3.1096 | 47.28 |

- Continuous tracking and orthonormal basis transport exhibit a `-0.2870` nats sign-reversing interaction (`-0.2881` nats at `gap=1` vs. `-0.0011` nats at `gap=200`). Steady-state pretraining gradients span `55.22%–62.64%` effective rank, whereas post-training task gradients remain below `36%` (`13.9%` to `35.5%` on Qwen3-4B SFT vs. `51.9%` FineWeb-Edu control on the same base weights). Even `r=64` reaches `98.7%` of full cumulative trajectory rank by step 1,000, and on Qwen3-8B SFT `r=8` moving subspaces reach `270.4` bi-ULP `1.15×` MP signal modes (`33.8× r`, vs. `64.0` for `LoRA r=64`).

## 2. Post-Training SFT Across All Three Base Models and Suites

| Method | L3.1-8B Tulu-3 Gen-3 | Qwen3-4B Tulu-3 Gen-3 | Qwen3-8B Tulu-3 Gen-3 | Qwen3-4B OT Math-5 | Qwen3-8B OT Math-5 | Qwen3-4B CS-170k | Qwen3-8B State (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Checkpoint (Step 0) | 41.72 | 61.72 | 68.09 | 30.77 | 37.75 | 65.44 | 0.0 |
| AdamW | 46.25 ± 0.66 | **60.76 ± 0.40** | 64.00 ± 0.45 | 27.70 | 36.60 | **69.07 ± 0.22** | 62,490.4 |
| Muon | 42.14 | 59.50 ± 0.96 | 61.36 | 31.21 ± 0.87 | 23.17 | 64.68 | 22,746.4 |
| APOLLO r=64 | 47.92 | 59.84 | 62.14 | 31.79 | **42.37** | 65.78 | 10,632.4 |
| LoRA r=64 | **49.81** | 60.73 ± 0.44 | 62.96 | **32.17 ± 0.51** | 26.41 | 67.10 | 1,332.0 |
| **SubPolar r=8** | 47.61 ± 0.52 | 60.42 ± 0.28 | 62.94 ± 0.78 | 29.63 | 41.72 ± 0.60 | 66.32 ± 0.50 | **53.5** |
| **SubPolar r=64** | 46.07 | 59.68 | **64.46** | 31.31 ± 4.20 | 41.12 ± 0.40 | 65.57 | 373.5 |

- **Protocol:** 1,000 steps on Tulu-3 and OpenThoughts-114k; 1,300 steps on Commonsense-170k. Values with `±` denote `n=3` mean ± sample SD; single values denote seed 1337. Bold marks the best trained method in each column (excluding Step-0 base checkpoint).

## 3. Online Dr.GRPO RLVR and Multi-Stage SFT-to-RLVR Lifecycle (All 19 Rows)

| Regime and Optimizer | Seeds (0.6, 1.0) | Math-5 T=0.6 (%) | Math-5 T=1.0 (%) | H_term | Skips | State (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B R1-Zero, AdamW 1e-6 | 3, 3 | 36.40 ± 0.37 | 16.55 ± 6.65 | 0.259 | 1.0 | 30,689.0 |
| Qwen3-4B R1-Zero, Muon 3e-6 | 1, 1 | **38.48** | 13.42 | 7.212 | 10.0 | 9,899.0 |
| Qwen3-4B R1-Zero, Muon 1e-6 | 1, 1 | 37.82 | **22.86** | 0.172 | 0.0 | 9,899.0 |
| Qwen3-4B R1-Zero, LoRA r=64 1e-5 | 3, 3 | 36.04 ± 0.65 | 17.25 ± 3.32 | 0.264 | 1.7 | 1,008.0 |
| **Qwen3-4B R1-Zero, SubPolar r=8 1e-6** | 3, 3 | 35.93 ± 0.16 | 21.00 ± 0.97 | 0.191 | 0.0 | **37.7** |
| **Qwen3-4B R1-Zero, SubPolar r=8 3e-6** | 3, 2 | 36.47 ± 0.35 | 7.79 ± 0.52 | 0.702 | 1.0 | **37.7** |
| Qwen3-8B R1-Zero, AdamW-8bit 1e-6 | 1, 1 | 38.98 | 7.37 | 4.823 | 15.0 | 22,953.4 |
| Qwen3-8B R1-Zero, Muon 3e-6 | 1, 1 | 38.98 | 10.14 | 3.270 | 132.0 | 22,746.4 |
| Qwen3-8B R1-Zero, Muon 1e-6 | 1, 1 | 39.93 | 22.42 | 0.130 | 0.0 | 22,746.4 |
| Qwen3-8B R1-Zero, LoRA r=64 1e-5 | 1, 1 | 40.40 | 19.11 | 0.292 | 1.0 | 1,332.0 |
| **Qwen3-8B R1-Zero, SubPolar r=8 3e-6** | 1, 1 | 40.03 | 10.23 | 0.864 | 0.0 | **53.5** |
| **Qwen3-8B R1-Zero, SubPolar r=8 1e-6** | 1, 1 | 40.71 | **25.36** | 0.180 | 0.0 | **53.5** |
| **Qwen3-8B R1-Zero, SubPolar r=64 3e-6** | 1, 1 | **40.78** | 18.13 | 0.223 | 0.0 | 373.5 |
| Qwen3-4B SFT to RLVR, AdamW 1e-6 | 1, 1 | 31.69 | 28.71 | 0.095 | 0.0 | 30,689.0 |
| Qwen3-4B SFT to RLVR, LoRA r=64 1e-5 | 1, 1 | 31.82 | 29.08 | 0.232 | 1.0 | 1,008.0 |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=64 3e-6** | 1, 1 | 32.71 | 9.93 | 3.051 | 3.0 | 272.4 |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=64 1e-6** | 1, 1 | 33.53 | 28.10 | 0.311 | 1.0 | 272.4 |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=8 3e-6** | 1, 1 | 28.51 | 11.99 | 1.938 | 0.0 | **37.7** |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=8 1e-6** | 1, 1 | **34.02** | **29.42** | 0.233 | 1.0 | **37.7** |

- **Protocol:** 300 steps of online Dr.GRPO on DAPO-Math-17k with Step-0 baselines of `30.77%` on Qwen3-4B and `37.75%` on Qwen3-8B at `T=0.6`. Bold marks the best `T=0.6` accuracy, `T=1.0` accuracy, and smallest optimizer state within each of the three regime blocks. Across all `n=33` `T=1.0`-evaluated runs, terminal entropy `H_term` anti-correlates with `T=1.0` Math-5 accuracy with Spearman `ρ = -0.812` (`-0.8117`) and `p = 9.91e-9`. State values report single-GPU unsharded footprint (`22,746.4 MiB` for 8B Muon `1e-6`).

## 4. Complete Practical Footprint & Rollout Profiling Matrices

### Matched `L=2048` Full-Parameter Stack

| Optimizer (Matched L=2048 Stack) | Qwen3-8B Peak (GB) | Qwen3-8B tok/s | Qwen3-14B* Peak (GB) | Qwen3-14B* tok/s |
|---|---:|---:|---:|---:|
| AdamW-8bit + Stack | 34.98 | 989 | 62.05 | 591 |
| Muon-8bit + Stack | 27.82 | 792 | 48.43 | 406 |
| APOLLO r=64 + Stack | 22.06 | 715 | 36.98 | 476 |
| **SubPolar r=64** | 21.26 | 2,001 | 35.76 | 1,545 |
| **SubPolar r=8** | **20.92** | **2,264** | **35.28** | **1,858** |

### Unwrapped `L=4096` Single-GPU Matrix

| Optimizer (Unwrapped L=4096) | L3.1-8B Peak (GB) | Qwen3-8B Peak (GB) | Qwen3-8B tok/s | Qwen3-14B* Peak (GB) | Qwen3-14B* tok/s |
|---|---:|---:|---:|---:|---:|
| AdamW | 102.74 | 105.83 | 1,614 | OOM | OOM |
| AdamW-8bit | 61.08 | 64.37 | 1,538 | 107.77 | 1,114 |
| Muon-8bit | 53.89 | 57.21 | 1,286 | 94.15 | 700 |
| APOLLO r=64 | 48.06 | 51.45 | 1,135 | 82.70 | 764 |
| LoRA r=16 | **19.42** | **20.18** | **5,168** | **34.18** | **3,214** |
| LoRA r=256 | 28.49 | 29.22 | 3,434 | 48.14 | 2,190 |
| **SubPolar r=64, Voc64** | 20.90 | 21.96 | 3,090 | 36.73 | 2,282 |
| **SubPolar r=8, Voc16** | 20.58 | 21.63 | 3,508 | 36.25 | 2,491 |

### Online RL Serving Path (vLLM Rollout & Merge Drift)

| Online RL Serving Path | 4B vLLM Adapter Overhead (%) | 8B vLLM Adapter Overhead (%) | p99 IS-Ratio Drift (%) | Max IS-Ratio Drift (%) |
|---|---:|---:|---:|---:|
| LoRA r=16 (Punica + FP32-to-BF16 merge) | 19.9 | 17.6 | 17.17 | 42.95 |
| LoRA r=64 (Punica + FP32-to-BF16 merge) | 19.5 | 17.1 | 16.18 | 63.40 |
| **SubPolar (Native in-place updates)** | **0.0** | **0.0** | **0.00** | **0.00** |

- **Systems protocol:** Micro-batch 1 with gradient checkpointing and 1,024-token chunked cross-entropy on 144 GB data-center GPUs. Qwen3-14B* uses full 40-layer config-initialized profiling. On canonical training stacks, Qwen3-8B SubPolar peaks at `23.14–23.48 GB` for SFT and `43.60–43.93 GB` for Dr.GRPO RLVR. vLLM rollout throughput covers 262,144 generated tokens; merge drift records real 15-step 4B Dr.GRPO FP32-to-BF16 LoRA merges from `./runs/systems/probes/probes_summary.json`. Bold marks the lowest peak VRAM, highest throughput, lowest rollout overhead, and lowest drift in each column.

---

## 5. Post-`v1.0` Supplemental Evaluations: Catastrophic Forgetting & `Math → Code` Cascade RLVR

These supplemental evaluations run on frozen `v1.0` checkpoints and optimizer code (`7b2ee5c7`), verified independently against raw JSON artifacts (`0` NaN/Inf, `0` test-set overlap).

### 5A. General-Capability Retention (`MMLU 5-shot`, `IFEval`, `GSM8K 5-shot`) on Published `v1.0` Checkpoints

Step-0 base baselines: `Qwen3-8B-Base` scores `68.09%` (`76.78 / 45.47 / 82.03`); `Qwen3-4B-Base` scores `61.72%` (`73.05 / 38.26 / 73.84`).

| Checkpoint (`Qwen3-8B` OT-114k SFT & R1-Zero RLVR) | Regime | MMLU-5 (%) | IFEval (%) | GSM8K-5 (%) | General-3 (%) |
|---|---|---:|---:|---:|---:|
| **SubPolar r=64** | 8B OT-114k SFT | 76.54 | **50.46** | 82.03 | **69.68** |
| **SubPolar r=8** | 8B OT-114k SFT | **76.98** | 44.18 | 76.88 | 66.01 |
| APOLLO r=64 | 8B OT-114k SFT | 76.17 | 49.35 | 79.23 | 68.25 |
| AdamW (full) | 8B OT-114k SFT | 76.19 | 37.89 | 80.44 | 64.84 |
| Muon (BF16) | 8B OT-114k SFT | 75.54 | 34.75 | **84.76** | 65.02 |
| LoRA r=64 | 8B OT-114k SFT | 75.24 | 19.22 | 77.26 | 57.24 |
| **SubPolar r=8 (1e-6)** | 8B R1-Zero RLVR | 76.81 | 46.40 | **83.55** | 68.92 |
| **SubPolar r=64 (3e-6)** | 8B R1-Zero RLVR | 76.70 | 41.40 | 82.03 | 66.71 |
| Muon (1e-6) | 8B R1-Zero RLVR | **76.90** | **48.43** | 81.80 | **69.04** |
| LoRA r=64 (1e-5) | 8B R1-Zero RLVR | 76.86 | 42.33 | 83.17 | 67.45 |
| AdamW-8bit (1e-6) | 8B R1-Zero RLVR | 76.72 | 43.62 | 82.56 | 67.64 |

- Bold marks the best value in each metric column within each of the two 8B regime blocks. On `Qwen3-4B` OpenThoughts-114k SFT and SFT-to-RLVR, `SubPolar` also leads `MMLU-5` (`72.25%–72.57%` vs. `AdamW 71.76%–71.77%`, `LoRA 71.66%–71.73%`) and RLVR `IFEval` (`30.50%–31.79%` vs. `AdamW 29.76%`, `LoRA 26.62%`); non-chat 5-shot `GSM8K` is confounded on 4B OT models by long `<think>` trace truncation (`24.0%–28.0%` SubPolar, `57.3%–60.4%` AdamW, `12.5%–16.1%` LoRA).

### 5B. Shared-Start 8B `Math-RLVR → Code-RLVR` Cascade (Full Per-Benchmark Breakdown)

All four arms start from the identical `qwen3-8b/r1-zero/subpolar/r8-lr1e-6` checkpoint and train for 200 online `Dr.GRPO` steps (`kl_coef=0.0`, `seed=1337`, 2-GPU DDP) on `2,400` decontaminated `KodCode-Light-RL-10K` Python unit-test tasks (`0` overlap with `HumanEval`, `HumanEval+`, `MBPP`, and `MBPP+`).

| Arm (`8B Math → Code` RLVR) | HumanEval `avg@4` (%) | HumanEval+ `avg@4` (%) | MBPP `avg@4` (%) | MBPP+ `avg@4` (%) | Code-4 `pass@1` (%) | Code-4 `avg@4` (%) | Code-4 `pass@4` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step-0 Start (`8b_rlvr_subpolar_r8`) | 85.21 | 77.13 | 68.25 | 69.84 | 77.52 | 75.11 | 85.06 |
| **SubPolar r=8 (1e-6)** | 88.11 | 80.34 | 68.15 | 72.22 | 77.17 | 77.20 | **86.80** |
| LoRA r=64 (1e-5) | 84.45 | 77.59 | 67.95 | 70.30 | 76.76 | 75.07 | 85.17 |
| Muon (1e-6) | **88.41** | 80.34 | 68.35 | 70.83 | 77.32 | 76.98 | 85.80 |
| AdamW-8bit (1e-6) | 87.65 | **80.95** | **68.95** | **72.42** | **77.44** | **77.49** | 85.77 |

Step-0 shared baseline (`qwen3-8b/r1-zero/subpolar/r8-lr1e-6`): `HumanEval+ pass@4 = 86.59%`, `Math-5 = 40.71%` (`T=0.6`) / `25.36%` (`T=1.0`), `MMLU-5 = 76.81%`, `IFEval = 46.40%`, `GSM8K-5 = 83.55%` (`General-3 = 68.92%`).

| Arm (`8B Math → Code` RLVR) | HumanEval+ `pass@4` (%) | Math-5 `T=0.6` (%) | Math-5 `T=1.0` (%) | MMLU-5 (%) | IFEval (%) | GSM8K-5 (%) | State (MiB) | Peak (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SubPolar r=8 (1e-6)** | **90.24** | **41.66** | 34.51 | 76.87 | 46.40 | **82.71** | **53.5** | 41.0 |
| LoRA r=64 (1e-5) | 87.20 | 41.26 | 34.45 | **77.00** | **46.95** | 82.26 | 1,332.0 | **35.6** |
| Muon (1e-6) | 89.02 | 41.53 | **37.03** | 76.90 | 46.40 | 82.26 | 16,122.4 | 57.8 |
| AdamW-8bit (1e-6) | 88.41 | 41.36 | 33.91 | 76.92 | 46.21 | 82.49 | 22,953.4 | 65.0 |

- Bold marks the best value in each column (highest accuracy or smallest state/VRAM). `SubPolar r=8` also leads `pass@4` on `HumanEval` (`96.95%`), `MBPP` (`79.60%`), and `MBPP+` (`80.42%`), and achieves positive backward transfer on `Math-5` (`40.71% → 41.66%` at `T=0.6`) with `429×` smaller optimizer state than `AdamW-8bit` and `301×` smaller than `Muon`.

