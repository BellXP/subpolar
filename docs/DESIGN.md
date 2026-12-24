# SubPolar Design and Verified Boundaries

## 1. Core Algorithm

Implemented in `subpolar/optim/subpolar.py` and `subpolar/optim/ops.py`. For each hidden 2D weight matrix `W` of shape `[m, n]`, transposed internally when `m > n` so that `d_min = min(m, n) <= d_max = max(m, n)`, and effective rank `r_eff <= d_min`:

1. **Compact BF16 Row-Scaled State:**
   - Left orthonormal basis `P_t` of shape `[d_min, r_eff]` stored in BF16.
   - Row-normalized projected momentum `M_hat_t` of shape `[r_eff, d_max]` stored in BF16 plus per-row FP32 scales `s_M` of shape `[r_eff, 1]`.
   - Exact persistent byte count per matrix: `2 * r_eff * (d_min + d_max + 2)` bytes.
2. **Zero-cuSOLVER Subspace Tracking and Polar Collapse:**
   - **Conjugate 1-step Newton-Schulz realignment:** `ns1_realign_batched` restores BF16 basis orthonormality with 3 batched GEMMs and zero cuSOLVER host synchronizations.
   - **Warm-started subspace update:** `bchol_qr_batched` orthonormalizes the sketched subspace `V_m` with adaptive shifted CholeskyQR across 3 passes.
   - **Projected momentum transport:** `M_t = (1 - beta1) * P_t^T G_t + beta1 * (P_t^T P_{t-1}) M_{t-1}` naturally damps stale subspace directions by principal-angle cosines.
   - **Subspace polar collapse:** By left-orthogonal equivariance `Phi_alpha(P_t M_hat_t) = P_t Phi_alpha(M_hat_t)`, the 5-step BF16 Polar Express operator and optional soft spectral damping `sigma_i -> (sigma_i / sigma_max)^alpha` execute entirely inside the `[r_eff, d_max]` subspace.
   - **Spectral step scale:** Hidden 2D weights apply `gamma_t = eta_t * 0.2 * sqrt(d_max)`.
3. **Zero-HBM-Workspace Fused Triton Writeback:**
   - `triton_lowrank_wd_sr_writeback_` computes the update tile in SRAM with FP32 decoupled weight decay and Philox unbiased BF16 stochastic rounding, eliminating `O(mn)` temporary buffers and avoiding BF16 weight-decay underflow.

## 2. Unified Three-Partition Optimizer Architecture

`build_subpolar_optimizer` in `subpolar/optim/factory.py` returns a `MultiOpt` spanning 100% of trainable parameters with zero overlap for both tied and untied language-modeling heads:

1. **Hidden 2D linear weights** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`): managed by `SubPolar`.
2. **Vocabulary matrices** (`embed_tokens` and untied `lm_head`): managed via `--embed_opt` supporting `subpolar`, `adamw`, `adafactor`, `adafactor_nolr`, or `freeze`.
3. **1D normalization and bias parameters**: managed by auxiliary FP32/BF16 AdamW.

## 3. Layer-Wise Backward Hook Stepping

`LayerwiseStepController` supports three modes to reduce peak VRAM during post-training:

- **Mode 0:** Standard full-model backward followed by one optimizer step.
- **Mode 1 (synchronous):** Steps and frees each parameter gradient immediately upon completion of its backward hook when `grad_accum == 1`.
- **Mode 2 (async pinned-CPU ring buffer):** Accumulates micro-batch gradients in pinned CPU BF16 buffers across `grad_accum > 1` steps, then steps each layer on GPU during the final micro-batch.

## 4. Verified Gradient Effective-Rank Regimes

Exact FP32 singular-value probes over canonical attention and MLP projections measure normalized Roy-Vetterli effective rank `erank / d_min` and top-64 singular energy `E_64`, averaged over 3 steps per pretraining checkpoint and 4 steps on `Qwen3-4B-Base`:

| Regime | Model and Step | Mean erank / d_min (%) | Top-64 Energy E_64 (%) |
|---|---|---:|---:|
| OpenThoughts-114k SFT | Qwen3-4B-Base, 4-step probe | 18.67 | 95.62 |
| Early Pretraining Init | Qwen3-150M, step 0 | 20.57 | 97.78 |
| DAPO-Math-17k RLVR | Qwen3-4B-Base, 4-step probe | 21.00 | 89.32 |
| Early Pretraining Warmup | Qwen3-150M, step 500 | 22.32 | 96.82 |
| Steady Pretraining | Qwen3-400M, Muon step 16,000 | 55.22 | 72.51 |
| Steady Pretraining | Qwen3-400M, SubPolar r=512 step 16,000 | 57.48 | 68.35 |
| Steady Pretraining | Qwen3-1.3B, Muon-8bit step 40,000 | 60.62 | 61.14 |
| Steady Pretraining | Qwen3-1.3B, SubPolar r=1024 step 40,000 | 61.47 | 60.59 |
| Steady Pretraining | Qwen3-1.3B, AdamW FP32 step 40,000 | 61.62 | 47.49 |
| Steady Pretraining | Qwen3-150M, SubPolar r=384 step 6,000 | 61.95 | 72.24 |
| Steady Pretraining | Qwen3-150M, AdamW FP32 step 6,000 | 62.35 | 65.26 |
| Steady Pretraining | Qwen3-400M, AdamW FP32 step 16,000 | 62.64 | 59.02 |

- **Design takeaway:** Post-training and early pretraining gradients are spectrally concentrated, explaining why compact ranks `r=8` to `r=64` succeed in SFT and RLVR, whereas steady-state pretraining spreads across 55% to 63% of `d_min`, driving the asymptotic validation-loss gap relative to full-rank optimizers.
