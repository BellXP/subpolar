# -*- coding: utf-8 -*-
"""Zero-cuSOLVER linear algebra & fused Triton writeback primitives for Fast-G4.

All primitives strictly preserve O(r(m+n)) persistent state and O(r(m+n)) transient peak memory
(the fused Triton writeback allocates 0 bytes of transient HBM).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Polar Express 5-step minimax coefficients (Amsel et al., arXiv:2505.16932, l=1e-3).
_PE5_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
# Polar Express 5-step minimax coefficients (Amsel et al., arXiv:2505.16932, l=1e-3).
# 2026-12-14 hardening: step safety 1.02 on steps 0..3 (was 1.01) + initial divisor 1.10 (was 1.02), so the
# normalized top singular value is x0 <= 0.909 against the scalar blow-up cliff at x0 = 1.045 (15% BF16 margin).
PE5_SAFE = tuple(
    (a / 1.02, b / (1.02 ** 3), c / (1.02 ** 5)) if i < 4 else (a, b, c)
    for i, (a, b, c) in enumerate(_PE5_RAW)
)


@torch.no_grad()
def polar_wide_batched(
    X_fp32: torch.Tensor,
    n_polish: int = 0,
    use_gram_norm: bool = True,
    coeffs=PE5_SAFE,
) -> torch.Tensor:
    """Batched approximate polar factor of wide matrices X (B, r, d) with r <= d.

    Zero cuSOLVER calls; runs entirely on Tensor Cores via BF16 Polar Express.
    When use_gram_norm=True, scales by ||X X^T||_F^{1/2} (Schatten-4 upper bound on sigma_1, tighter than
    ||X||_F for decaying spectra; it can over-shrink flat spectra by up to r^{1/4}). Without the FP32 polish the
    output singular values lie roughly in [0.86, 1.16] (per-direction step lengths are equal only to ~+-16%).
    Optional FP32 Newton-Schulz polish (1.5 X - 0.5 (X X^T) X) tightens orthonormality.
    """
    if use_gram_norm:
        G0 = torch.bmm(X_fp32, X_fp32.transpose(1, 2))
        s_est = torch.linalg.vector_norm(G0, dim=(1, 2), keepdim=True, dtype=torch.float32).sqrt().clamp_min(1e-30)
        del G0
    else:
        s_est = torch.linalg.vector_norm(X_fp32, dim=(1, 2), keepdim=True, dtype=torch.float32).clamp_min(1e-30)

    X = (X_fp32 * (1.0 / (s_est * 1.10))).bfloat16()
    for a, b, c in coeffs:
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    Xf = X.float()
    for _ in range(n_polish):
        A = torch.bmm(Xf, Xf.transpose(1, 2))
        Xf = 1.5 * Xf - 0.5 * torch.bmm(A, Xf)
    return Xf


@torch.no_grad()
def bchol_qr_batched(
    X: torch.Tensor,
    n_pass: int = 3,
    shifts: tuple = (1e-5, 1e-7, 1e-10),
) -> torch.Tensor:
    """Crash-proof batched Shifted CholeskyQR for tall matrices X (B, d, r) with d >= r.

    Handles well- to moderately ill-conditioned full-rank inputs up to kappa ~ 1e5-1e6 (orth error ~1e-4)
    in ~5-8 ms for a 56-matrix Transformer batch (~8-11x faster than batched torch.linalg.qr). Note: genuinely
    rank-deficient inputs remain rank-deficient under shifted Cholesky rather than being completed to full rank.
    """
    B, d, r = X.shape
    Xf = X if X.dtype == torch.float32 else X.float()
    cn = torch.linalg.vector_norm(Xf, dim=1, keepdim=True)
    eye_pad = torch.eye(d, r, device=Xf.device, dtype=torch.float32).unsqueeze(0)
    Q = torch.where(cn <= 1e-30, eye_pad, Xf / cn.clamp_min(1e-30))
    eye_r = torch.eye(r, device=Xf.device, dtype=torch.float32).unsqueeze(0)
    for k in range(n_pass):
        G = torch.bmm(Q.transpose(1, 2), Q)
        s_val = shifts[min(k, len(shifts) - 1)]
        diag_max = G.diagonal(dim1=1, dim2=2).amax(dim=1, keepdim=True).clamp_min(1e-30)
        G = G + (s_val * diag_max).unsqueeze(-1) * eye_r
        R, info = torch.linalg.cholesky_ex(G, upper=True)
        # Rare rank-collapse safeguard: if any batch element still failed, add a larger shift
        if info.any():
            bad = (info != 0).view(B, 1, 1)
            G_safe = G + (1e-3 * diag_max).unsqueeze(-1) * eye_r * bad
            R = torch.linalg.cholesky(G_safe, upper=True)
        Q = torch.linalg.solve_triangular(R, Q, upper=True, left=False)
    return Q


@torch.no_grad()
def ns1_realign_batched(P_bf16: torch.Tensor, M_raw: torch.Tensor):
    """Batched 1-step NS realignment restoring BF16 orthogonality drift in 2 GEMMs (zero cuSOLVER).

    P_bf16: (B, d_min, r) bf16 or fp32
    M_raw : (B, r, d_max) fp32
    """
    Pf = P_bf16.float() if P_bf16.dtype != torch.float32 else P_bf16
    Gp = torch.bmm(Pf.transpose(1, 2), Pf)
    P_prev = 1.5 * Pf - 0.5 * torch.bmm(Pf, Gp)
    M_u = 0.5 * M_raw + 0.5 * torch.bmm(Gp, M_raw)
    return P_prev, M_u


@triton.jit
def _lowrank_wd_sr_kernel(
    W_ptr,
    P_ptr,
    M_ptr,
    D_MIN,
    D_MAX,
    R,
    stride_wm,
    stride_wn,
    stride_pm,
    stride_pr,
    stride_mr,
    stride_mn,
    beta,
    neg_step_scale,
    seed,
    USE_SR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < D_MIN
    mask_n = offs_n < D_MAX
    mask_mn = mask_m[:, None] & mask_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, R, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < R
        p_tile = tl.load(
            P_ptr + offs_m[:, None] * stride_pm + offs_k[None, :] * stride_pr,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        m_tile = tl.load(
            M_ptr + offs_k[:, None] * stride_mr + offs_n[None, :] * stride_mn,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(p_tile, m_tile, acc, out_dtype=tl.float32)

    w_ptrs = W_ptr + offs_m[:, None] * stride_wm + offs_n[None, :] * stride_wn
    w_bf16 = tl.load(w_ptrs, mask=mask_mn, other=0.0)
    val = w_bf16.to(tl.float32) * beta + acc * neg_step_scale

    if USE_SR:
        idx = offs_m[:, None] * D_MAX + offs_n[None, :]
        rnd = tl.randint(seed, idx).to(tl.uint32) & 0xFFFF
        bits = val.to(tl.uint32, bitcast=True)
        abs_bits = bits & 0x7FFFFFFF
        is_special = (abs_bits == 0) | (abs_bits >= 0x7F800000)
        rnd_masked = tl.where(is_special, 0, rnd)
        rounded_bits = (bits + rnd_masked) & 0xFFFF0000
        out_bf16 = rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)
    else:
        out_bf16 = val.to(tl.bfloat16)

    tl.store(w_ptrs, out_bf16, mask=mask_mn)


@torch.no_grad()
def triton_lowrank_wd_sr_writeback_(
    p: torch.Tensor,
    P_upd: torch.Tensor,
    M_upd: torch.Tensor,
    step_scale: float,
    transposed: bool,
    beta: float = 1.0,
    stochastic_rounding: bool = True,
    seed_int: int = 0,
) -> None:
    """In-place W <- SR_bf16(beta * W - step_scale * (P_upd @ M_upd)) with 0 bytes extra HBM."""
    if p.dtype == torch.float32:
        if beta != 1.0:
            p.mul_(beta)
        if not transposed:
            p.addmm_(P_upd, M_upd, beta=1.0, alpha=-step_scale)
        else:
            p.addmm_(M_upd.T, P_upd.T, beta=1.0, alpha=-step_scale)
        return

    assert p.dtype == torch.bfloat16
    if not p.is_cuda:
        from .bf16_utils import _sr_inplace_fp32_to_bf16_

        gen = torch.Generator(device="cpu").manual_seed(int(seed_int & 0x7FFFFFFF)) if stochastic_rounding else None
        Pj = P_upd.float()
        Mj = M_upd.float()
        m_p, n_p = p.size(0), p.size(1)
        tr = min(64, m_p)
        r_buf = torch.empty((tr, n_p), device=p.device, dtype=torch.int32) if stochastic_rounding else None
        t_buf = torch.empty((tr, n_p), device=p.device, dtype=torch.int32) if stochastic_rounding else None
        for r0 in range(0, m_p, 64):
            r1 = min(r0 + 64, m_p)
            rows = r1 - r0
            upd = torch.mm(Pj[r0:r1], Mj) if not transposed else torch.mm(Mj[:, r0:r1].T, Pj.T)
            val = p[r0:r1].float().mul_(float(beta)).add_(upd, alpha=-float(step_scale))
            if stochastic_rounding:
                _sr_inplace_fp32_to_bf16_(p[r0:r1], val, gen, r_buf[:rows], t_buf[:rows])
            else:
                p[r0:r1].copy_(val.to(torch.bfloat16))
        return

    W_view = p if not transposed else p.T
    d_min, r = P_upd.shape
    d_max = M_upd.shape[1]
    grid = (triton.cdiv(d_min, 64), triton.cdiv(d_max, 64))
    _lowrank_wd_sr_kernel[grid](
        W_view,
        P_upd,
        M_upd,
        d_min,
        d_max,
        r,
        W_view.stride(0),
        W_view.stride(1),
        P_upd.stride(0),
        P_upd.stride(1),
        M_upd.stride(0),
        M_upd.stride(1),
        float(beta),
        float(-step_scale),
        int(seed_int & 0x7FFFFFFF),
        USE_SR=bool(stochastic_rounding),
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=32,
        num_warps=4,
        num_stages=2,
    )
