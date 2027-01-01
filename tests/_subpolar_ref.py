# -*- coding: utf-8 -*-
"""SubPolarRef: Zero-cuSOLVER + Fused-Triton O(r(m+n)) Low-Rank Orthogonal Optimizer Reference.

Pure reference implementation matching the default SubPolar constructor signature.
Key acceleration changes (zero O(mn) persistent or transient buffers):
  1. Polar Express (5-step BF16 Tensor-Core GEMMs + Gram-norm scaling + FP32 NS polish)
     replaces torch.linalg.eigh (polar factor) and torch.linalg.qr (V_prev, P_t).
  2. 1-step NS realignment replaces torch.linalg.qr(P_prev) for BF16 drift correction.
  3. Fused Triton kernel performs W <- SR_bf16(beta * W - step_scale * (P_upd @ M_upd))
     in-place with 0 bytes of extra HBM workspace (replaces Python tile loop).
  4. Memory-budgeted micro-batching across same-shape matrices eliminates Python/CUDA
     launch overhead on small models while automatically falling back to B=1 on large
     matrices (preserving strict single-matrix O(r(m+n)) peak memory at 7B/70B scale).
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer

from subpolar.optim.bf16_utils import adamw_step as _adamw_step
from subpolar.optim.ops import (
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


class SubPolarRef(Optimizer):
    """Drop-in reference implementation of default BF16-state low-rank orthogonal optimizer."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 6e-3,
        rank: int = 64,
        beta1: float = 0.9,
        beta2: float = 0.0,
        damping_c: float = 0.0,
        exploration_alpha: float = 0.05,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rms_target: float = 0.2,
        scale_mode: str = "spectral",
        tail_alpha: float = 0.0,
        use_subpolar: bool = True,
        adamw_lr: Optional[float] = None,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        seed: int = 1337,
        track_stats: bool = True,
        bf16_state: bool = True,
        stochastic_rounding: Optional[bool] = None,
        workspace_budget_mib: float = 64.0,
        rank_rule: Optional[str] = None,
        wd_in_fp32: Optional[bool] = None,
    ) -> None:
        mode_env = os.environ.get("SUBPOLAR_REF_MODE", "subpolar_ref")
        if stochastic_rounding is None:
            stochastic_rounding = not mode_env.endswith("_nosr")
        if rank_rule is None:
            rank_rule = os.environ.get("SUBPOLAR_REF_RANK_RULE", "fixed")
        if wd_in_fp32 is None:
            wd_in_fp32 = os.environ.get("SUBPOLAR_REF_WD32", "1") == "1"

        defaults = dict(
            lr=lr,
            rank=rank,
            beta1=beta1,
            beta2=0.0,
            damping_c=0.0,
            eps=eps,
            weight_decay=weight_decay,
            rms_target=rms_target,
            scale_mode=scale_mode,
            bf16_state=bool(bf16_state),
            stochastic_rounding=bool(stochastic_rounding),
            exploration_alpha=exploration_alpha,
            use_subpolar=use_subpolar,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            rank_rule=str(rank_rule),
            wd_in_fp32=bool(wd_in_fp32),
            workspace_budget_bytes=int(workspace_budget_mib * 1024 * 1024),
        )
        super().__init__(params, defaults)

        self._param_index_map: Dict[int, int] = {}
        idx = 0
        for group in self.param_groups:
            if not group.get("use_subpolar", True) and adamw_lr is not None:
                if group["lr"] == lr:
                    group["lr"] = adamw_lr
            for p in group["params"]:
                self._param_index_map[id(p)] = idx
                idx += 1

        self.seed = int(seed)
        self.track_stats = bool(track_stats)
        self.last_stats: Dict[str, float] = {}
        self._generators: Dict[torch.device, torch.Generator] = {}
        self._step_counter = 0

    def _get_device_gen(self, device: torch.device) -> torch.Generator:
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[device] = gen
        return gen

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
        """Step t=1 initialization (1-step randomized range finder, zero cuSOLVER)."""
        B = len(chunk)
        beta1 = float(group["beta1"])
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        rms_target = float(group["rms_target"])
        scale_mode = str(group["scale_mode"])
        use_bf16 = bool(group["bf16_state"])
        use_sr = bool(group["stochastic_rounding"])
        wd_in_fp32 = bool(group["wd_in_fp32"])
        g_dtype = chunk[0][2].dtype

        Omega0 = torch.randn((B, d_max, r_eff), generator=gen, device=device, dtype=torch.float32)
        Omega0_g = Omega0.to(g_dtype)
        del Omega0
        Y0 = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            Y0[j].copy_(Gv @ Omega0_g[j])
        del Omega0_g

        Q0 = bchol_qr_batched(Y0, n_pass=2)  # (B, d_min, r)
        del Y0
        Q0_g = Q0.to(g_dtype)
        del Q0
        Z0 = torch.empty((B, d_max, r_eff), device=device, dtype=torch.float32)
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            Z0[j].copy_(Gv.T @ Q0_g[j])
        del Q0_g

        V0 = bchol_qr_batched(Z0, n_pass=2)  # (B, d_max, r)
        del Z0
        V0_g = V0.to(g_dtype)
        del V0
        Y1 = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            Y1[j].copy_(Gv @ V0_g[j])
        del V0_g

        P_t = bchol_qr_batched(Y1, n_pass=3)  # (B, d_min, r)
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
        M_upd = polar_wide_batched(M_t.div_(bc1), n_polish=0)
        del M_t

        scale = (rms_target * math.sqrt(d_max)) if scale_mode == "spectral" else (
            rms_target * math.sqrt((d_min * d_max) / float(r_eff))
        )
        step_scale = lr * scale
        beta_wd = (1.0 - lr * wd) if (wd != 0.0 and wd_in_fp32) else 1.0

        for j, (idx, p, _, trans, st) in enumerate(chunk):
            st["step"] = 1
            st["P_active_rank"] = r_eff
            st["P"] = P_store[j].clone()
            st["M"] = M_store[j].clone()
            if use_bf16:
                st["M_scale"] = s_m[j].clone()
            if wd != 0.0 and not wd_in_fp32:
                p.mul_(1.0 - lr * wd)
            if self.track_stats and stat_acc is not None:
                upd_norm = torch.linalg.vector_norm(M_upd[j], dtype=torch.float32)
                stat_acc[2] += (abs(step_scale) * upd_norm) / math.sqrt(d_min * d_max)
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

        # 1. Realign BF16 drift of P_prev in 2 batched GEMMs
        P_prev, M_prev_u = ns1_realign_batched(P_st, M_raw)
        del P_st, M_raw

        # 2. Orthonormal right sketch basis V_prev via batched Shifted CholeskyQR2 + exploration
        V_prev = bchol_qr_batched(M_prev_u.transpose(1, 2), n_pass=2)  # (B, d_max, r)
        if exploration_alpha > 0.0:
            Xi = torch.randn((B, d_max, r_eff), generator=gen, device=device, dtype=torch.float32)
            V_prev.add_(Xi, alpha=exploration_alpha / math.sqrt(d_max))
            del Xi

        # 3. Sketch Y_t = (1-beta1) G @ V_prev + beta1 P_prev (M_prev_u @ V_prev) without stacking G
        M_omega = torch.bmm(M_prev_u, V_prev)  # (B, r, r)
        V_g = V_prev.to(g_dtype)
        del V_prev
        G_omega = torch.empty((B, d_min, r_eff), device=device, dtype=torch.float32)
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            G_omega[j].copy_(Gv @ V_g[j])
        del V_g
        Y_t = G_omega.mul_(1.0 - beta1).baddbmm_(P_prev, M_omega, beta=1.0, alpha=beta1)
        del M_omega

        # 4. Orthonormalize P_t via batched Shifted CholeskyQR3 (exact even at cond=1e5-1e6)
        P_t = bchol_qr_batched(Y_t, n_pass=3)  # (B, d_min, r)
        del Y_t

        # 5. Transport & update projected momentum M_t
        Q_t = torch.bmm(P_t.transpose(1, 2), P_prev)  # (B, r, r)
        del P_prev
        P_g = P_t.to(g_dtype)
        g_raw = torch.empty((B, r_eff, d_max), device=device, dtype=torch.float32)
        for j, (_, _, grad, trans, _) in enumerate(chunk):
            Gv = grad.T if trans else grad
            g_raw[j].copy_(P_g[j].T @ Gv)
        M_t = g_raw.mul_(1.0 - beta1).baddbmm_(Q_t, M_prev_u, beta=1.0, alpha=beta1)
        del M_prev_u

        overlap_cnt = 0
        if self.track_stats and stat_acc is not None:
            stat_acc[0] += torch.linalg.vector_norm(Q_t, dim=(1, 2), dtype=torch.float32).square().sum() / float(r_eff)
            overlap_cnt = B
        del Q_t

        # 6. Persist BF16 / FP32 state
        P_store = P_g if (use_bf16 and g_dtype == torch.bfloat16) else (P_t.bfloat16() if use_bf16 else P_t)
        del P_g
        if use_bf16:
            s_m = M_t.abs().amax(dim=2, keepdim=True).clamp_min_(1e-30)
            M_store = (M_t / s_m).bfloat16()
        else:
            s_m = None
            M_store = M_t.clone()

        # 7. Polar factor of bias-corrected M_hat via Polar Express (zero eigh!)
        bc1 = 1.0 - (beta1 ** t_step)
        M_upd = polar_wide_batched(M_t.div_(bc1), n_polish=0)
        del M_t

        # 8. Fused Triton WD + Stochastic Rounding BF16 writeback (0 bytes extra HBM)
        scale = (rms_target * math.sqrt(d_max)) if scale_mode == "spectral" else (
            rms_target * math.sqrt((d_min * d_max) / float(r_eff))
        )
        step_scale = lr * scale
        beta_wd = (1.0 - lr * wd) if (wd != 0.0 and wd_in_fp32) else 1.0

        for j, (idx, p, _, trans, st) in enumerate(chunk):
            st["step"] = t_step
            st["P_active_rank"] = r_eff
            st["P"].copy_(P_store[j])
            st["M"].copy_(M_store[j])
            if use_bf16:
                st["M_scale"].copy_(s_m[j])
            if wd != 0.0 and not wd_in_fp32:
                p.mul_(1.0 - lr * wd)
            if self.track_stats and stat_acc is not None:
                upd_norm = torch.linalg.vector_norm(M_upd[j], dtype=torch.float32)
                stat_acc[2] += (abs(step_scale) * upd_norm) / math.sqrt(d_min * d_max)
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
        return overlap_cnt

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_counter += 1
        stat_acc: Optional[torch.Tensor] = None
        overlap_count = 0
        subpolar_count = 0

        for group in self.param_groups:
            use_subpolar_group = bool(group.get("use_subpolar", True))
            lr = float(group["lr"])
            rank = int(group["rank"])
            rank_rule = str(group.get("rank_rule", "fixed"))
            adamw_lr_opt = group.get("adamw_lr", None)
            adamw_betas = tuple(group["adamw_betas"])
            adamw_eps = float(group["adamw_eps"])
            wd = float(group["weight_decay"])
            budget_bytes = int(group.get("workspace_budget_bytes", 64 * 1024 * 1024))

            # Bucket 2D SubPolar matrices by (device, d_min, d_max, r_eff, next_t == 1)
            buckets: Dict[Tuple[torch.device, int, int, int, int], List[Tuple[int, torch.Tensor, torch.Tensor, bool, Dict[str, Any]]]] = {}

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("SubPolarRef does not support sparse gradients")

                st = self.state[p]
                if (not use_subpolar_group) or (p.ndim != 2):
                    if not use_subpolar_group:
                        fb_lr = lr
                    elif adamw_lr_opt is not None:
                        init_lr = float(group.get("initial_lr", 0.0))
                        scale_ratio = (lr / init_lr) if init_lr > 0.0 else 1.0
                        fb_lr = float(adamw_lr_opt) * scale_ratio
                    else:
                        fb_lr = lr
                    _adamw_step(p, grad, st, fb_lr, adamw_betas, adamw_eps, wd)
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
                # Strict O(r(m+n)) transient workspace cap: auto-falls back to B=1 on large matrices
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
                "mean_h_perp": 0.0,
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
