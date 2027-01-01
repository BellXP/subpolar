# SubPolar Design and Verified Boundaries

Implemented in `subpolar/optim/subpolar.py` and `subpolar/optim/ops.py`. Each hidden 2D weight matrix `W` of shape `[m, n]` is transposed internally when `m > n` so that `d_min = min(m, n) <= d_max = max(m, n)`, with active effective rank `r_eff = min(r, d_min)`.

## 1. Left-Isometry Subspace Polar Collapse, Trajectory-Rank Decoupling, and Spectral Step Scaling

- **Left-isometry equivariance (Lemma 1):** Given any tall matrix `P_t ∈ R^{d_min × r_eff}` with orthonormal columns (`P_t^⊤ P_t = I`) and projected momentum `M_hat_t ∈ R^{r_eff × d_max}`, the Gram matrix satisfies `(P_t M_hat_t)^⊤ (P_t M_hat_t) = M_hat_t^⊤ M_hat_t`. Any odd matrix polynomial `p(X) = X q(X^⊤ X)` and Schatten-4 norm therefore commute exactly with `P_t`:
  - `Φ_α(P_t M_hat_t) = P_t Φ_α(M_hat_t)` in exact arithmetic.
  - This holds identically for the 5-step Schatten-4-normalized `PolarExpress_5` map (`α = 0`, output singular values in `[0.77, 1.12]`) and for soft spectral damping `σ_i → (σ_i / σ_max)^α` (`α > 0`).
  - Polar orthogonalization cost drops from `O(d_min^2 d_max)` in full matrix space to `O(r_eff^2 d_max)` inside the thin `r_eff × d_max` strip.
- **Instantaneous step rank vs. cumulative trajectory rank (Proposition 1):** Every single-step update `ΔW_t = -γ_t T(P_t U_t)` has rank `<= r_eff`, while integrating updates across continuously rotating Stiefel bases directly in native weights `W_t = (1 - η_t λ) W_{t-1} + ΔW_t` expands cumulative displacement span `rank(W_T - α_T W_0) <= min(T r_eff, d_min)`, escaping the fixed rank-`r` ceiling of static adapters.
- **Rank-invariant spectral step scaling (Proposition 2):** Hidden 2D weights apply the fixed operator-norm step `γ_t = 0.2 × η_t × sqrt(d_max)`.
  - For any contraction `||P_t||_2 <= 1` and polar output `||U_t||_2 <= 1`, the lifted update satisfies `||ΔW_tilde_t||_2 <= 0.2 × η_t × sqrt(d_max)` and RMS norm `||ΔW_tilde_t||_RMS <= 0.2 × η_t × sqrt(r_eff / d_min)`.
  - Unlike entrywise RMS matching, which inflates GQA `k/v` steps by `4.0×` and `q/o`/MLP steps by `6.32×` at `r = 64`, spectral scaling transfers a single learning rate cleanly across model widths, GQA shapes, and subspace ranks.

## 2. Continuous Subspace Tracking and Orthogonal Projection Transport

Instead of periodic cold SVD resets that shock optimizer momentum every `T` steps, SubPolar tracks a smooth Stiefel basis:

1. **Warm-started range sketch and shifted `CholQR_3`:** `bchol_qr_batched` orthonormalizes the sketched basis `V_m` across 3 CholeskyQR passes using relative diagonal shifts `(1e-5, 1e-7, 1e-10) × max_i (Y^⊤ Y)_ii` with a `1e-3` fallback, avoiding cuSOLVER host synchronizations. By construction, `R^⊤ R = Y^⊤ Y + δ I` enforces `P_t^⊤ P_t = I - δ (R^⊤ R)^{-1} <= I`, guaranteeing `||P_t||_2 <= 1` even on rank-deficient inputs.
2. **Orthogonal projection transport:** `M_t = (1 - β_1) P_t^⊤ G_t + β_1 Q_t M_{t-1}` with `Q_t = P_t^⊤ P_{t-1}` projects previous momentum orthogonally onto `span(P_t)`. This damps stale directions by principal-angle cosines and agrees with Grassmannian geodesic parallel transport to first order, eliminating periodic reset shocks (`+0.0192` nats at `gap = 200` with `Q_t`, and `+0.0203` nats without `Q_t`, on Qwen3-150M).

## 3. Low-Precision Realization, 3-Partition MultiOpt, and Layer-Wise Stepping

- **Row-scaled BF16 state:** Persistent buffers store BF16 basis `P_t` (`[d_min, r_eff]`), BF16 row-normalized projected momentum `M_hat_t` (`[r_eff, d_max]`), and FP32 row scales `s_M` (`[r_eff, 1]`). Exact byte count per matrix is `2 × r_eff × (d_min + d_max + 2)` bytes.
- **Product-invariant `NS1` realignment (Proposition 3):** `ns1_realign_batched` restores BF16 basis orthogonality in 3 batched GEMMs with zero cuSOLVER calls, achieving `O(ε^2)` residual orthogonality error and product drift bounded by `0.25 × ε^2 × sqrt(1 + ε) × ||M_0||_2`.
- **Zero-HBM-workspace Triton writeback:** `triton_lowrank_wd_sr_writeback_` computes `64 × 64 × 32` SRAM tiles with FP32 decoupled weight decay and 16-bit Philox unbiased BF16 stochastic rounding, eliminating `O(mn)` temporary buffers.
- **Unified 3-partition `MultiOpt` (`subpolar/optim/factory.py`):**
  1. Hidden 2D linear weights (`q/k/v/o/gate/up/down`): managed by `SubPolar`.
  2. Vocabulary matrices (`embed_tokens` and untied `lm_head`): managed by `--embed_opt` across `subpolar`, `adamw`, `adafactor`, `adafactor_nolr`, or `freeze`.
  3. 1D normalization and bias parameters: managed by auxiliary FP32/BF16 AdamW.
- **`LayerwiseStepController` stepping modes:**
  - **Mode 0:** Standard full-model backward followed by one optimizer step.
  - **Mode 1 (synchronous):** Steps and frees each parameter gradient upon completion of its backward hook when `grad_accum == 1`.
  - **Mode 2 (async pinned-CPU ring buffer):** Accumulates micro-batch gradients in pinned CPU BF16 buffers across `grad_accum > 1` steps, then steps each layer on GPU during the final micro-batch.

## 4. Cross-Stage Spectral Divide, Regularization Boundary, and RLVR Entropy Law

Exact FP32 singular-value probes over canonical attention and MLP projections measure Roy-Vetterli effective rank `erank / d_min` and cumulative top-`k` squared singular energy `E_k`, averaged over 3 steps per pretraining checkpoint and 4 steps for live `Qwen3-4B-Base` post-training probes (frozen rows evaluate static weights):

| Model / Checkpoint | Step | erank / d_min (%) | E_8 (%) | E_64 (%) | E_256 (%) |
|---|---:|---:|---:|---:|---:|
| Qwen3-150M Init | 0 | 20.57 | 91.31 | 97.78 | 99.73 |
| Qwen3-150M Warmup | 500 | 22.32 | 83.77 | 96.82 | 99.55 |
| Qwen3-4B FineWeb-Edu control | 0 (frozen) | 51.91 | 63.19 | 77.09 | 87.42 |
| Qwen3-4B OpenThoughts SFT | 0 (frozen) | 13.90 | 90.55 | 97.61 | 99.33 |
| Qwen3-4B OpenThoughts SFT | 0–3 (4-step) | 18.67 | 86.09 | 95.62 | 98.62 |
| Qwen3-4B SFT AdamW | 1k (frozen) | 27.57 | 64.12 | 83.94 | 94.80 |
| Qwen3-4B SFT SubPolar r=64 | 1k (frozen) | 35.19 | 56.78 | 78.71 | 92.17 |
| Qwen3-4B SFT LoRA r=64 | 1k (frozen) | 35.51 | 58.55 | 79.38 | 92.05 |
| Qwen3-4B DAPO RLVR | 0 (frozen) | 20.76 | 70.05 | 89.07 | 97.14 |
| Qwen3-4B DAPO RLVR | 0–3 (4-step) | 21.00 | 69.80 | 89.32 | 97.24 |
| Qwen3-4B RLVR SubPolar r=8 | 300 (frozen) | 23.38 | 70.82 | 87.88 | 96.41 |
| Qwen3-4B RLVR AdamW | 300 (frozen) | 24.72 | 62.07 | 84.96 | 95.85 |
| Qwen3-150M AdamW | 6k | 62.35 | 31.87 | 65.26 | 91.29 |
| Qwen3-150M SubPolar r=d/2 | 6k | 61.95 | 47.91 | 72.24 | 92.31 |
| Qwen3-400M AdamW | 16k | 62.64 | 28.92 | 59.02 | 86.31 |
| Qwen3-400M SubPolar r=d/2 | 16k | 57.48 | 44.45 | 68.35 | 89.01 |
| Qwen3-400M Muon | 16k | 55.22 | 49.12 | 72.51 | 90.30 |
| Qwen3-1.3B AdamW | 40k | 61.62 | 21.92 | 47.49 | 74.17 |
| Qwen3-1.3B SubPolar r=d/2 | 40k | 61.47 | 41.62 | 60.59 | 79.40 |
| Qwen3-1.3B Muon-8bit | 40k | 60.62 | 40.80 | 61.14 | 79.97 |

- **Pretraining horizon limit & 2x2 transport interaction:** Steady-state pretraining spreads across `55.2%–62.6%` of `d_min`, leaving `20%–26%` tail energy beyond `k = 256` at 1.3B. Half-rank SubPolar beats `FIRA r=d/4` by `0.085–0.096` nats (41.5 standard deviations at 150M) yet plateaus `+0.014` to `+0.023` nats above full-rank AdamW regardless of `β_2`. On Qwen3-150M (`r = 384, lr = 6e-3`, seed 1337), continuous tracking (`gap = 1`) with projection transport `Q_t` achieves `3.0893` (`47.74%` ZS-6) vs. `3.3774` (`44.92%`) without `Q_t`, while periodic refresh (`gap = 200`) gives `3.1085` (`47.42%`) with `Q_t` and `3.1096` (`47.28%`) without `Q_t` — a `-0.2870` nats sign-reversing interaction.
- **SFT regularization boundary & bi-ULP trajectory-rank escape:** Concentrated OpenThoughts gradients (`13.9%` to `35.5%` effective rank from start to finish vs. `51.9%` FineWeb-Edu control on Qwen3-4B-Base) allow `r = 8` and `r = 64` moving subspaces to escape fixed adapter ceilings (`270.4` bi-ULP `1.15×` MP signal modes on Qwen3-8B and `196.1` on Qwen3-4B at `r = 8`, vs. `64.0` for `LoRA r=64` with an `18.1×` cliff at mode 65 on 8B) and prevent post-warmup overfitting (`+15` to `+19` pp Math-5 over diverging Muon and LoRA on Qwen3-8B). Unfiltered full-rank AdamW and Muon inject trailing batch noise that inflates the bi-ULP MP bulk edge `sigma_MP_hat_T` by `3.9×` to `7.7×` on Qwen3-8B (`340.5` and `676.0` vs. `88.1` at `r = 8`; merged LoRA: `40.2`), leaving `167.0` and `165.0` modes above `1.15×` despite high denoised effective rank. On short 11-token rote templates in Commonsense-170k, diagonal AdamW leads SubPolar `r = 8` by 5.50 standard deviations because polar equalization suppresses repetitive token spikes.
- **RLVR terminal entropy law:** On 300-step Dr.GRPO across `n = 33` `T = 1.0`-evaluated checkpoints, terminal policy entropy `H_term` anti-correlates strongly with native `T = 1.0` Math-5 accuracy (`ρ = -0.8117, p = 9.91e-9`). Decoding at `T = 0.6` masks policy diffusion above an optimizer's stable learning-rate threshold.
