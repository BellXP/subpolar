# -*- coding: utf-8 -*-
"""SubPolar: Zero-cuSOLVER + Fused-Triton O(r(m+n)) Low-Rank Subspace Polar Optimizer.

Design principles (strict zero O(mn) persistent or transient FP32 buffers):
  1. BF16 row-scaled persistent state: P (d_min x r, BF16), M (r x d_max, BF16), M_scale (r x 1, FP32).
  2. Zero-cuSOLVER linear algebra: hardened 5-step BF16 Polar Express, 1-step NS basis realignment,
     batched adaptive Shifted CholeskyQR, and memory-budgeted micro-batching (auto B=1 on 7B+ matrices).
  3. Fused Triton writeback kernel: W <- SR_bf16(beta * W - step_scale * (P_upd @ M_upd)) in-place
     with FP32-tile decoupled weight decay, deterministic Philox unbiased stochastic rounding,
     and 0 bytes of extra HBM workspace.
  4. Opt-in soft spectral weighting (soft_spec_alpha in [0, 1], default 0.0): smoothly maps
     singular values sigma_i -> (sigma_i / sigma_max)^alpha via one batched (r x r) eigh.
     When soft_spec_alpha == 0.0 (default), executes the untouched Polar Express path.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer

from .bf16_utils import adamw_step as _adamw_step, fp32_wd_sr_update_, load_state_dict_preserve_dtypes
from .ops import (
    bchol_qr_batched,
    ns1_realign_batched,
    polar_wide_batched,
    triton_lowrank_wd_sr_writeback_,
)


def _resolve_rank(d_min: int, d_max: int, rank: int, rank_rule: str) -> int:
    if rank_rule == "parity":
        r_par = max(1, (d_min * d_max) // (d_min + d_max))
        return min(rank, d_min, r_par)
    return min(rank, d_min)


@torch.no_grad()
def soft_spectral_whiten(M_hat: torch.Tensor, alpha: float) -> torch.Tensor:
    """Map singular values sigma_i -> (sigma_i / sigma_max)^alpha for a batch (B, r, d).

    Equals U diag((sigma_i / sigma_max)^alpha) W^T for M_hat = U diag(sigma) W^T:
      - alpha = 0 recovers the polar factor U W^T (unit singular values on non-zero modes);
      - alpha = 1 recovers M_hat / sigma_max;
      - 0 < alpha < 1 smoothly attenuates weak/noisy singular modes while keeping top singular value = 1.
    Uses one batched (r x r) symmetric eigendecomposition; zero O(mn) buffers.
    """
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"soft_spec_alpha must be in [0.0, 1.0], got {alpha}")
    Gm = torch.bmm(M_hat, M_hat.transpose(1, 2))
    # Run the tiny (B, r, r) eigendecomposition in FP64 so CUDA r<=32 (cusolverDnSsyevjBatched)
    # avoids coarse single-precision Jacobi residuals on ill-conditioned spectra.
    nu, Vec = torch.linalg.eigh(Gm.to(torch.float64))
    del Gm
    nu = nu.clamp_min(0.0)
    nu_max = nu[:, -1:].clamp_min(1e-30)
    thresh = (nu_max * 1e-12).clamp_min(1e-30)
    safe_nu = nu.clamp_min(1e-30)
    coeff = safe_nu.pow(0.5 * (a - 1.0)) * nu_max.pow(-0.5 * a)
    coeff = torch.where(nu > thresh, coeff, torch.zeros_like(nu))
    W = torch.bmm(Vec * coeff.unsqueeze(1), Vec.transpose(1, 2)).to(M_hat.dtype)
    del nu, Vec, coeff
    return torch.bmm(W, M_hat)


class SubPolar(Optimizer):
    """SubPolar: Zero-cuSOLVER BF16-state O(r(m+n)) low-rank orthogonal optimizer.

    Intended parameter partition:
      - Hidden 2D Linear weights (q/k/v/o_proj, gate/up/down_proj): ``use_subpolar=True`` (default).
      - Auxiliary params (vocab ``embed_tokens`` / ``lm_head`` + 1D norms/biases): ``use_subpolar=False``
        (routed to decoupled AdamW with ``aux_adamw_lr``).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 6e-3,
        rank: int = 64,
        beta1: float = 0.9,
        exploration_alpha: float = 0.05,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rms_target: float = 0.2,
        scale_mode: str = "spectral",
        use_subpolar: bool = True,
        aux_adamw_lr: Optional[float] = None,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        seed: int = 1337,
        track_stats: bool = True,
        bf16_state: bool = True,
        stochastic_rounding: bool = True,
        workspace_budget_mib: float = 64.0,
        rank_rule: str = "fixed",
        wd_in_fp32: bool = True,
        soft_spec_alpha: float = 0.0,
        ortho_residual_beta: float = 0.0,
        enable_ns1_realign: bool = True,
        subspace_update_interval: int = 1,
        enable_subspace_transport: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if rank < 1:
            raise ValueError(f"Invalid rank: {rank}")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"Invalid beta1: {beta1}")
        if scale_mode not in ("spectral", "rms"):
            raise ValueError(f"scale_mode must be 'spectral' or 'rms', got {scale_mode!r}")
        if rank_rule not in ("fixed", "parity"):
            raise ValueError(f"rank_rule must be 'fixed' or 'parity', got {rank_rule!r}")
        if not (0.0 <= float(soft_spec_alpha) <= 1.0):
            raise ValueError(f"soft_spec_alpha must be in [0.0, 1.0], got {soft_spec_alpha}")
        if float(ortho_residual_beta) < 0.0:
            raise ValueError(f"ortho_residual_beta must be >= 0.0, got {ortho_residual_beta}")
        if int(subspace_update_interval) < 1:
            raise ValueError(f"subspace_update_interval must be >= 1, got {subspace_update_interval}")

        defaults = dict(
            lr=lr,
            rank=int(rank),
            beta1=float(beta1),
            eps=float(eps),
            weight_decay=float(weight_decay),
            rms_target=float(rms_target),
            scale_mode=str(scale_mode),
            bf16_state=bool(bf16_state),
            stochastic_rounding=bool(stochastic_rounding),
            exploration_alpha=float(exploration_alpha),
            use_subpolar=bool(use_subpolar),
            aux_adamw_lr=aux_adamw_lr,
            adamw_betas=tuple(adamw_betas),
            adamw_eps=float(adamw_eps),
            rank_rule=str(rank_rule),
            wd_in_fp32=bool(wd_in_fp32),
            workspace_budget_bytes=int(workspace_budget_mib * 1024 * 1024),
            soft_spec_alpha=float(soft_spec_alpha),
            ortho_residual_beta=float(ortho_residual_beta),
            enable_ns1_realign=bool(enable_ns1_realign),
            subspace_update_interval=int(subspace_update_interval),
            enable_subspace_transport=bool(enable_subspace_transport),
        )
        super().__init__(params, defaults)

        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        idx = 0
        for group in self.param_groups:
            if not (0.0 <= float(group.get("soft_spec_alpha", 0.0)) <= 1.0):
                raise ValueError(f"soft_spec_alpha must be in [0.0, 1.0], got {group.get('soft_spec_alpha')}")
            if int(group.get("subspace_update_interval", 1)) < 1:
                raise ValueError(
                    f"subspace_update_interval must be >= 1, got {group.get('subspace_update_interval')}"
                )
            if not group.get("use_subpolar", True) and aux_adamw_lr is not None:
                if group["lr"] == lr:
                    group["lr"] = aux_adamw_lr
            for p in group["params"]:
                self._param_index_map[id(p)] = idx
                self._param_to_group[id(p)] = group
                idx += 1

        self.seed = int(seed)
        self.track_stats = bool(track_stats)
        self.last_stats: Dict[str, float] = {}
        self._generators: Dict[torch.device, torch.Generator] = {}
        self._param_generators: Dict[Tuple[int, str], torch.Generator] = {}
        self._step_counter = 0

    def _get_device_gen(self, device: torch.device) -> torch.Generator:
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[device] = gen
        return gen

    def _get_param_gen(self, p: torch.Tensor) -> torch.Generator:
        idx = self._param_index_map.get(id(p), 0)
        key = (idx, str(p.device))
        gen = self._param_generators.get(key)
        if gen is None:
            gen = torch.Generator(device=p.device)
            gen.manual_seed(self.seed + (idx + 1) * 1_000_003)
            self._param_generators[key] = gen
        return gen

    @staticmethod
    def _matmul_G(
        out: torch.Tensor,
        chunk: List[Tuple[int, torch.Tensor, torch.Tensor, bool, Dict[str, Any]]],
        rhs: torch.Tensor,
        transpose_g: bool,
    ) -> None:
        """Compute out[j] = (G_j or G_j^T) @ rhs[j] without stacking O(mn) gradients."""
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            out[j].copy_((Gv.T @ rhs[j]) if transpose_g else (Gv @ rhs[j]))

    @torch.no_grad()
    def _apply_step_writeback(
        self,
        chunk,
        P_t: torch.Tensor,
        M_upd: torch.Tensor,
        P_store: torch.Tensor,
        M_store: torch.Tensor,
        s_m,
        t_step: int,
        r_eff: int,
        d_min: int,
        d_max: int,
        step_scale: float,
        lr: float,
        wd: float,
        beta_wd: float,
        wd_in_fp32: bool,
        use_bf16: bool,
        use_sr: bool,
        ortho_residual_beta: float,
        gen: torch.Generator,
        stat_acc,
        copy_state: bool,
    ) -> None:
        for j, (idx, p, grad, trans, st) in enumerate(chunk):
            st["step"] = t_step
            st["P_active_rank"] = r_eff
            if copy_state:
                st["P"].copy_(P_store[j])
                st["M"].copy_(M_store[j])
                if use_bf16:
                    st["M_scale"].copy_(s_m[j])
            else:
                st["P"] = P_store[j].clone()
                st["M"] = M_store[j].clone()
                if use_bf16:
                    st["M_scale"] = s_m[j].clone()
            if wd != 0.0 and not wd_in_fp32:
                p.mul_(1.0 - lr * wd)
            if self.track_stats and stat_acc is not None:
                upd_norm = torch.linalg.vector_norm(M_upd[j], dtype=torch.float32)
                stat_acc[2] += (abs(step_scale) * upd_norm) / math.sqrt(d_min * d_max)
            if ortho_residual_beta <= 0.0:
                triton_lowrank_wd_sr_writeback_(
                    p=p,
                    P_upd=P_t[j],
                    M_upd=M_upd[j],
                    step_scale=step_scale,
                    transposed=trans,
                    beta=beta_wd,
                    stochastic_rounding=use_sr,
                    seed_int=(self.seed + self._step_counter * 10007 + idx * 997),
                )
            else:
                Pj = P_t[j].float()
                Mj = M_upd[j].float()
                Pj_g = P_t[j].to(grad.dtype)
                proj = torch.mm(Pj_g.T, grad.T if trans else grad).float()
                phi = float(
                    (
                        torch.linalg.vector_norm(Mj, dtype=torch.float32)
                        / (torch.linalg.vector_norm(proj, dtype=torch.float32) + 1e-8)
                    ).item()
                )
                alpha_r = float(ortho_residual_beta) * phi
                M_eff = Mj.sub(proj, alpha=alpha_r)
                tile_rows = 64
                m_p = p.size(0)
                eff_wd = wd if wd_in_fp32 else 0.0
                for r0 in range(0, m_p, tile_rows):
                    r1 = min(r0 + tile_rows, m_p)
                    if not trans:
                        upd_tile = torch.mm(Pj[r0:r1], M_eff).add_(grad[r0:r1].float(), alpha=alpha_r)
                    else:
                        upd_tile = torch.mm(M_eff[:, r0:r1].T, Pj.T).add_(grad[r0:r1].float(), alpha=alpha_r)
                    fp32_wd_sr_update_(
                        p[r0:r1],
                        upd_tile,
                        step_size=step_scale,
                        lr=lr,
                        weight_decay=eff_wd,
                        stochastic_rounding=use_sr,
                        gen=gen if use_sr else None,
                    )
                del Pj, Mj, Pj_g, proj, M_eff

    @torch.no_grad()
    def _step_bucket_t1(
        self,
        chunk: List[Tuple[int, torch.Tensor, torch.Tensor, bool, Dict[str, Any]]],
        d_min: int,
        d_max: int,
        r_eff: int,
        group: Dict[str, Any],
        device: torch.device,
        gen: torch.Generator,
        stat_acc: Optional[torch.Tensor],
    ) -> int:
        """Step t=1 initialization via 1-step randomized range finder (zero cuSOLVER)."""
        B = len(chunk)
        beta1 = float(group["beta1"])
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        rms_target = float(group["rms_target"])
        scale_mode = str(group["scale_mode"])
        use_bf16 = bool(group["bf16_state"])
        use_sr = bool(group["stochastic_rounding"])
        wd_in_fp32 = bool(group["wd_in_fp32"])
        soft_spec_alpha = float(group["soft_spec_alpha"])
        g_dtype = chunk[0][2].dtype

        Omega0 = torch.randn((B, d_max, r_eff), generator=gen, device=device, dtype=torch.float32)
        Omega0_g = Omega0.to(g_dtype)
        del Omega0
        Y0 = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
        self._matmul_G(Y0, chunk, Omega0_g, transpose_g=False)
        del Omega0_g

        Q0 = bchol_qr_batched(Y0, n_pass=2)
        del Y0
        Q0_g = Q0.to(g_dtype)
        del Q0
        Z0 = torch.empty((B, d_max, r_eff), device=device, dtype=torch.float32)
        self._matmul_G(Z0, chunk, Q0_g, transpose_g=True)
        del Q0_g

        V0 = bchol_qr_batched(Z0, n_pass=2)
        del Z0
        V0_g = V0.to(g_dtype)
        del V0
        Y1 = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
        self._matmul_G(Y1, chunk, V0_g, transpose_g=False)
        del V0_g

        P_t = bchol_qr_batched(Y1, n_pass=3)
        del Y1

        P_g = P_t.to(g_dtype)
        M_t = torch.empty((B, r_eff, d_max), device=device, dtype=torch.float32)
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            M_t[j].copy_(P_g[j].T @ Gv)
        del P_g
        M_t.mul_(1.0 - beta1)

        P_store = P_t.bfloat16() if use_bf16 else P_t
        if use_bf16:
            s_m = M_t.abs().amax(dim=2, keepdim=True).clamp_min_(1e-30)
            M_store = (M_t / s_m).bfloat16()
        else:
            s_m = None
            M_store = M_t.clone()

        bc1 = 1.0 - beta1
        M_hat = M_t.div_(bc1)
        del M_t
        if soft_spec_alpha > 0.0:
            M_upd = soft_spectral_whiten(M_hat, soft_spec_alpha)
        else:
            M_upd = polar_wide_batched(M_hat, n_polish=0)
        del M_hat

        scale = (rms_target * math.sqrt(d_max)) if scale_mode == "spectral" else (
            rms_target * math.sqrt((d_min * d_max) / float(r_eff))
        )
        step_scale = lr * scale
        beta_wd = (1.0 - lr * wd) if (wd != 0.0 and wd_in_fp32) else 1.0

        ortho_beta = float(group.get("ortho_residual_beta", 0.0))
        self._apply_step_writeback(
            chunk, P_t, M_upd, P_store, M_store, s_m, 1, r_eff, d_min, d_max,
            step_scale, lr, wd, beta_wd, wd_in_fp32, use_bf16, use_sr, ortho_beta, gen, stat_acc, copy_state=False,
        )
        return 0

    @torch.no_grad()
    def _step_bucket_steady(
        self,
        chunk: List[Tuple[int, torch.Tensor, torch.Tensor, bool, Dict[str, Any]]],
        d_min: int,
        d_max: int,
        r_eff: int,
        t_step: int,
        group: Dict[str, Any],
        device: torch.device,
        gen: torch.Generator,
        stat_acc: Optional[torch.Tensor],
    ) -> int:
        """Steady-state step (t >= 2), zero cuSOLVER, zero O(mn) allocations."""
        B = len(chunk)
        beta1 = float(group["beta1"])
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        rms_target = float(group["rms_target"])
        scale_mode = str(group["scale_mode"])
        exploration_alpha = float(group["exploration_alpha"])
        use_bf16 = bool(group["bf16_state"])
        use_sr = bool(group["stochastic_rounding"])
        wd_in_fp32 = bool(group["wd_in_fp32"])
        soft_spec_alpha = float(group["soft_spec_alpha"])
        g_dtype = chunk[0][2].dtype

        P_st = torch.stack([c[4]["P"] for c in chunk], dim=0)
        M_st = torch.stack([c[4]["M"] for c in chunk], dim=0)
        if use_bf16:
            s_st = torch.stack([c[4]["M_scale"] for c in chunk], dim=0)
            M_raw = M_st.float().mul_(s_st)
            del s_st
        else:
            M_raw = M_st.float()
        del M_st

        enable_ns1 = bool(group.get("enable_ns1_realign", True))
        update_interval = int(group.get("subspace_update_interval", 1))
        enable_transport = bool(group.get("enable_subspace_transport", True))

        # 1. Realign BF16 drift of P_prev in 2 batched GEMMs (opt-out for ablation)
        if enable_ns1:
            P_prev, M_prev_u = ns1_realign_batched(P_st, M_raw)
        else:
            P_prev = P_st.float() if P_st.dtype != torch.float32 else P_st.clone()
            M_prev_u = M_raw

        overlap_cnt = 0
        if update_interval == 1:
            del P_st, M_raw
            # 2. Subspace update: sketch V_m = b1 P_prev M_prev_u + (1-b1) G by warm-started Omega
            V_prev = bchol_qr_batched(M_prev_u.transpose(1, 2), n_pass=2)
            Xi = torch.randn((B, d_max, r_eff), generator=gen, device=device, dtype=torch.float32)
            V_prev.add_(Xi, alpha=exploration_alpha / math.sqrt(d_max))
            del Xi
            Omega = V_prev

            M_omega = torch.bmm(M_prev_u, Omega)
            Om_g = Omega.to(g_dtype)
            del Omega
            G_omega = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
            self._matmul_G(G_omega, chunk, Om_g, transpose_g=False)
            del Om_g
            Y_t = G_omega.mul_(1.0 - beta1).baddbmm_(P_prev, M_omega, beta=1.0, alpha=beta1)
            del G_omega, M_omega

            P_t = bchol_qr_batched(Y_t, n_pass=3)
            del Y_t
            Q_t = torch.bmm(P_t.transpose(1, 2), P_prev) if enable_transport else None
            del P_prev

            # 3. Project gradient, transport momentum via Q_t = P_t^T P_prev, update M_t
            P_g = P_t.to(g_dtype)
            g_raw = torch.empty((B, r_eff, d_max), device=device, dtype=torch.float32)
            for j, (_, _, grad, trans, _) in enumerate(chunk):
                g_raw[j].copy_(P_g[j].T @ (grad.T if trans else grad))
            M_t = g_raw.mul_(1.0 - beta1)
            if Q_t is not None:
                M_t.baddbmm_(Q_t, M_prev_u, beta=1.0, alpha=beta1)
            else:
                M_t.add_(M_prev_u, alpha=beta1)

            if self.track_stats and stat_acc is not None and Q_t is not None:
                stat_acc[0] += torch.linalg.vector_norm(Q_t, dim=(1, 2), dtype=torch.float32).square().sum() / float(r_eff)
                overlap_cnt = B

            # 4. Persist BF16 / FP32 state (from un-bias-corrected M_t)
            P_store = P_g if (use_bf16 and g_dtype == torch.bfloat16) else (P_t.bfloat16() if use_bf16 else P_t)
            del P_g
        elif (t_step - 1) % update_interval != 0:
            # Periodic refresh (frozen basis step): reuse P_prev and keep exact P_st stored
            del M_raw
            P_t = P_prev
            Q_t = None
            del P_prev
            P_g = P_t.to(g_dtype)
            g_raw = torch.empty((B, r_eff, d_max), device=device, dtype=torch.float32)
            for j, (_, _, grad, trans, _) in enumerate(chunk):
                g_raw[j].copy_(P_g[j].T @ (grad.T if trans else grad))
            del P_g
            M_t = g_raw.mul_(1.0 - beta1).add_(M_prev_u, alpha=beta1)
            if self.track_stats and stat_acc is not None:
                stat_acc[0] += float(B)
                overlap_cnt = B
            P_store = P_st
            del P_st
        else:
            # Periodic refresh step: 1-step cold randomized range finder on G_t (matches _step_bucket_t1)
            del P_st, M_raw
            Omega0 = torch.randn((B, d_max, r_eff), generator=gen, device=device, dtype=torch.float32)
            Omega0_g = Omega0.to(g_dtype)
            del Omega0
            Y0 = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
            self._matmul_G(Y0, chunk, Omega0_g, transpose_g=False)
            del Omega0_g

            Q0 = bchol_qr_batched(Y0, n_pass=2)
            del Y0
            Q0_g = Q0.to(g_dtype)
            del Q0
            Z0 = torch.empty((B, d_max, r_eff), device=device, dtype=torch.float32)
            self._matmul_G(Z0, chunk, Q0_g, transpose_g=True)
            del Q0_g

            V0 = bchol_qr_batched(Z0, n_pass=2)
            del Z0
            V0_g = V0.to(g_dtype)
            del V0
            Y1 = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
            self._matmul_G(Y1, chunk, V0_g, transpose_g=False)
            del V0_g

            P_t = bchol_qr_batched(Y1, n_pass=3)
            del Y1
            Q_t = torch.bmm(P_t.transpose(1, 2), P_prev) if enable_transport else None
            del P_prev

            P_g = P_t.to(g_dtype)
            g_raw = torch.empty((B, r_eff, d_max), device=device, dtype=torch.float32)
            for j, (_, _, grad, trans, _) in enumerate(chunk):
                g_raw[j].copy_(P_g[j].T @ (grad.T if trans else grad))
            M_t = g_raw.mul_(1.0 - beta1)
            if Q_t is not None:
                M_t.baddbmm_(Q_t, M_prev_u, beta=1.0, alpha=beta1)
            else:
                M_t.add_(M_prev_u, alpha=beta1)

            if self.track_stats and stat_acc is not None and Q_t is not None:
                stat_acc[0] += torch.linalg.vector_norm(Q_t, dim=(1, 2), dtype=torch.float32).square().sum() / float(r_eff)
                overlap_cnt = B

            P_store = P_g if (use_bf16 and g_dtype == torch.bfloat16) else (P_t.bfloat16() if use_bf16 else P_t)
            del P_g
        if use_bf16:
            s_m = M_t.abs().amax(dim=2, keepdim=True).clamp_min_(1e-30)
            M_store = (M_t / s_m).bfloat16()
        else:
            s_m = None
            M_store = M_t.clone()

        bc1 = 1.0 - (beta1 ** t_step)
        M_hat = M_t.div_(bc1)
        del M_t, Q_t, M_prev_u

        # 5. Polar / opt-in soft spectral factor
        if soft_spec_alpha > 0.0:
            M_upd = soft_spectral_whiten(M_hat, soft_spec_alpha)
        else:
            M_upd = polar_wide_batched(M_hat, n_polish=0)
        del M_hat

        # 6. Fused Triton FP32-WD + Philox unbiased SR BF16 writeback (0 bytes extra HBM)
        scale = (rms_target * math.sqrt(d_max)) if scale_mode == "spectral" else (
            rms_target * math.sqrt((d_min * d_max) / float(r_eff))
        )
        step_scale = lr * scale
        beta_wd = (1.0 - lr * wd) if (wd != 0.0 and wd_in_fp32) else 1.0

        ortho_beta = float(group.get("ortho_residual_beta", 0.0))
        self._apply_step_writeback(
            chunk, P_t, M_upd, P_store, M_store, s_m, t_step, r_eff, d_min, d_max,
            step_scale, lr, wd, beta_wd, wd_in_fp32, use_bf16, use_sr, ortho_beta, gen, stat_acc, copy_state=True,
        )
        return overlap_cnt

    def _step_fallback_param(self, p: torch.Tensor, grad: torch.Tensor, group: Dict[str, Any]) -> None:
        st = self.state[p]
        lr = float(group["lr"])
        use_subpolar_group = bool(group.get("use_subpolar", True))
        aux_adamw_lr_opt = group.get("aux_adamw_lr", None)
        if not use_subpolar_group:
            fb_lr = lr
        elif aux_adamw_lr_opt is not None:
            init_lr = float(group.get("initial_lr", 0.0))
            scale_ratio = (lr / init_lr) if init_lr > 0.0 else 1.0
            fb_lr = float(aux_adamw_lr_opt) * scale_ratio
        else:
            fb_lr = lr
        _adamw_step(
            p,
            grad,
            st,
            fb_lr,
            tuple(group["adamw_betas"]),
            float(group["adamw_eps"]),
            float(group["weight_decay"]),
        )

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        """Update a single parameter in-place (used by opt-in LayerwiseStepController)."""
        group = self._param_to_group.get(id(p))
        if group is None:
            return
        grad = p.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("SubPolar does not support sparse gradients")

        use_subpolar_group = bool(group.get("use_subpolar", True))
        if (not use_subpolar_group) or (p.ndim != 2):
            self._step_fallback_param(p, grad, group)
            return

        st = self.state[p]
        m, n = p.shape
        trans = m > n
        d_min, d_max = (n, m) if trans else (m, n)
        r_eff = _resolve_rank(d_min, d_max, int(group["rank"]), str(group.get("rank_rule", "fixed")))
        next_t = int(st.get("step", 0)) + 1
        idx = self._param_index_map.get(id(p), 0)
        chunk = [(idx, p, grad, trans, st)]
        p_gen = self._get_param_gen(p)
        prev_cnt = self._step_counter
        self._step_counter = next_t
        try:
            if next_t == 1:
                self._step_bucket_t1(chunk, d_min, d_max, r_eff, group, p.device, p_gen, None)
            else:
                self._step_bucket_steady(chunk, d_min, d_max, r_eff, next_t, group, p.device, p_gen, None)
        finally:
            self._step_counter = max(prev_cnt, next_t)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if not any(p.grad is not None for g in self.param_groups for p in g["params"]):
            return loss

        self._step_counter += 1
        stat_acc: Optional[torch.Tensor] = None
        overlap_count = 0
        subpolar_count = 0

        for group in self.param_groups:
            use_subpolar_group = bool(group.get("use_subpolar", True))
            rank = int(group["rank"])
            rank_rule = str(group.get("rank_rule", "fixed"))
            budget_bytes = int(group.get("workspace_budget_bytes", 64 * 1024 * 1024))

            buckets: Dict[
                Tuple[torch.device, int, int, int, int],
                List[Tuple[int, torch.Tensor, torch.Tensor, bool, Dict[str, Any]]],
            ] = {}

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("SubPolar does not support sparse gradients")

                st = self.state[p]
                if (not use_subpolar_group) or (p.ndim != 2):
                    self._step_fallback_param(p, grad, group)
                    continue

                m, n = p.shape
                trans = m > n
                d_min, d_max = (n, m) if trans else (m, n)
                r_eff = _resolve_rank(d_min, d_max, rank, rank_rule)
                next_t = int(st.get("step", 0)) + 1
                idx = self._param_index_map.get(id(p), 0)
                key = (p.device, d_min, d_max, r_eff, next_t)
                buckets.setdefault(key, []).append((idx, p, grad, trans, st))

            for (device, d_min, d_max, r_eff, next_t), lst in buckets.items():
                if self.track_stats and stat_acc is None:
                    stat_acc = torch.zeros(3, device=device, dtype=torch.float32)
                gen = self._get_device_gen(device)
                per_mat_bytes = max(1, r_eff * (d_min + d_max) * 4 * 6)
                max_chunk = max(1, min(16, budget_bytes // per_mat_bytes))

                for off in range(0, len(lst), max_chunk):
                    chunk = lst[off : off + max_chunk]
                    if next_t == 1:
                        overlap_count += self._step_bucket_t1(chunk, d_min, d_max, r_eff, group, device, gen, stat_acc)
                    else:
                        overlap_count += self._step_bucket_steady(
                            chunk, d_min, d_max, r_eff, next_t, group, device, gen, stat_acc
                        )
                    subpolar_count += len(chunk)

        if self.track_stats and subpolar_count > 0 and stat_acc is not None:
            vals = stat_acc.tolist()
            self.last_stats = {
                "mean_grassmann_overlap": (vals[0] / overlap_count) if overlap_count > 0 else 1.0,
                "mean_update_rms": vals[2] / subpolar_count,
            }

        return loss

    def get_2d_state_bytes(self) -> int:
        total = 0
        for group in self.param_groups:
            if not group.get("use_subpolar", True):
                continue
            for p in group["params"]:
                if p.ndim != 2:
                    continue
                state = self.state.get(p)
                if not state:
                    continue
                for v in state.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
        return total

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        sd["_subpolar_meta"] = {
            "step_counter": int(self._step_counter),
            "generators": {str(dev): g.get_state().cpu() for dev, g in self._generators.items()},
            "param_generators": {k: g.get_state().cpu() for k, g in self._param_generators.items()},
        }
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        sd = dict(state_dict)
        meta = sd.pop("_subpolar_meta", None)
        load_state_dict_preserve_dtypes(self, sd)
        if isinstance(meta, dict):
            self._step_counter = int(meta.get("step_counter", self._step_counter))
            gens = meta.get("generators")
            if isinstance(gens, dict):
                self._generators = {}
                for dev_str, g_state in gens.items():
                    dev = torch.device(dev_str)
                    gen = torch.Generator(device=dev)
                    gen.set_state(g_state.cpu())
                    self._generators[dev] = gen
            pgens = meta.get("param_generators")
            if isinstance(pgens, dict):
                self._param_generators = {}
                for (idx, dev_str), g_state in pgens.items():
                    gen = torch.Generator(device=torch.device(dev_str))
                    gen.set_state(g_state.cpu())
                    self._param_generators[(int(idx), str(dev_str))] = gen
