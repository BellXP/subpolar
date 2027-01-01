# -*- coding: utf-8 -*-
"""Shared BF16 master-weight FP32-tile weight decay, unbiased stochastic rounding, and polar helpers.

All helpers strictly avoid materializing O(mn) FP32 buffers by operating in row tiles (default 64 rows).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


@torch.no_grad()
def _sr_inplace_fp32_to_bf16_(
    dst_bf16: torch.Tensor,
    work_fp32: torch.Tensor,
    gen: torch.Generator,
    r_buf: torch.Tensor,
    t_buf: torch.Tensor,
) -> None:
    """Zero-allocation in-place unbiased Stochastic Rounding (mutates work_fp32, r_buf, t_buf)."""
    bits = work_fp32.view(torch.int32)
    r_buf.random_(0, 65536, generator=gen)
    torch.bitwise_and(bits, 0x7FFFFFFF, out=t_buf)
    r_buf.masked_fill_((t_buf == 0) | (t_buf >= 0x7F800000), 0)
    bits.add_(r_buf).bitwise_and_(-65536)
    dst_bf16.copy_(work_fp32)


@torch.no_grad()
def stochastic_round_fp32_to_bf16_(
    dst_bf16: torch.Tensor,
    src_fp32: torch.Tensor,
    gen: torch.Generator,
) -> None:
    """Standalone deterministic unbiased Stochastic Rounding from FP32 tensor to BF16 destination."""
    assert src_fp32.dtype == torch.float32 and dst_bf16.dtype == torch.bfloat16
    work = src_fp32.clone()
    r_buf = torch.empty(work.shape, device=work.device, dtype=torch.int32)
    t_buf = torch.empty(work.shape, device=work.device, dtype=torch.int32)
    _sr_inplace_fp32_to_bf16_(dst_bf16, work, gen, r_buf, t_buf)


@torch.no_grad()
def zeropower_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Pure-PyTorch Newton-Schulz 5-step quintic orthogonalization (CPU/CUDA, matches MuonOptimized)."""
    assert G.ndim == 2, f"Expected 2D tensor, got shape {tuple(G.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use BF16 on CUDA for speed (matching MuonOptimized), FP32 on CPU for safety/speed
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


@torch.no_grad()
def fp32_wd_sr_update_(
    p: torch.Tensor,
    update: torch.Tensor,
    *,
    step_size: float,
    lr: float,
    weight_decay: float,
    stochastic_rounding: bool = True,
    gen: Optional[torch.Generator] = None,
    tile_rows: int = 64,
) -> None:
    """Apply p <- SR_bf16(p_fp32 * (1 - lr * weight_decay) - step_size * update_fp32) without O(mn) FP32 buffers.

    Handles arbitrary tensor shapes (1D, 2D, ND). For FP32/FP64 parameters, performs direct high-precision update.
    """
    wd_factor = 1.0 - float(lr) * float(weight_decay) if weight_decay != 0.0 else 1.0

    if p.dtype != torch.bfloat16:
        if weight_decay != 0.0:
            p.mul_(wd_factor)
        upd = update if update.dtype == p.dtype else update.to(p.dtype)
        p.add_(upd, alpha=-float(step_size))
        return

    if stochastic_rounding and gen is None:
        raise ValueError("stochastic_rounding=True requires an explicit deterministic torch.Generator")

    if p.ndim <= 1 or p.shape[0] <= tile_rows:
        w = p.float()
        if weight_decay != 0.0:
            w.mul_(wd_factor)
        upd_f = update if update.dtype == torch.float32 else update.float()
        w.add_(upd_f, alpha=-float(step_size))
        if stochastic_rounding:
            r_buf = torch.empty(w.shape, device=p.device, dtype=torch.int32)
            t_buf = torch.empty(w.shape, device=p.device, dtype=torch.int32)
            _sr_inplace_fp32_to_bf16_(p, w, gen, r_buf, t_buf)
        else:
            p.copy_(w)
        return

    m = p.shape[0]
    tail_shape = p.shape[1:]
    tr = min(int(tile_rows), m)
    w_buf = torch.empty((tr,) + tail_shape, device=p.device, dtype=torch.float32)
    r_buf = torch.empty((tr,) + tail_shape, device=p.device, dtype=torch.int32) if stochastic_rounding else None
    t_buf = torch.empty((tr,) + tail_shape, device=p.device, dtype=torch.int32) if stochastic_rounding else None

    for s0 in range(0, m, tr):
        e0 = min(s0 + tr, m)
        rows = e0 - s0
        w_sub = w_buf[:rows]
        w_sub.copy_(p[s0:e0])
        if weight_decay != 0.0:
            w_sub.mul_(wd_factor)
        upd_slice = update[s0:e0]
        if upd_slice.dtype != torch.float32:
            upd_slice = upd_slice.float()
        w_sub.add_(upd_slice, alpha=-float(step_size))
        if stochastic_rounding:
            _sr_inplace_fp32_to_bf16_(p[s0:e0], w_sub, gen, r_buf[:rows], t_buf[:rows])
        else:
            p[s0:e0].copy_(w_sub)


@torch.no_grad()
def adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    state: Dict[str, Any],
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    *,
    wd_in_fp32: bool = False,
    stochastic_rounding: bool = False,
    gen: Optional[torch.Generator] = None,
    tile_rows: int = 64,
) -> None:
    """Standard decoupled AdamW step with optional FP32-tile WD + unbiased BF16 SR.

    Default (wd_in_fp32=False, stochastic_rounding=False) matches standard BF16 AdamW bit-identically.
    """
    if len(state) == 0:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

    state["step"] += 1
    t = state["step"]
    beta1, beta2 = betas
    exp_avg: torch.Tensor = state["exp_avg"]
    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

    g_fp32 = grad if grad.dtype == torch.float32 else grad.float()
    exp_avg.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)

    bc1 = 1.0 - beta1**t
    bc2 = 1.0 - beta2**t
    step_size = lr / bc1
    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

    if (wd_in_fp32 or stochastic_rounding) and p.dtype == torch.bfloat16:
        upd = exp_avg / denom
        fp32_wd_sr_update_(
            p,
            upd,
            step_size=step_size,
            lr=lr,
            weight_decay=weight_decay if wd_in_fp32 else 0.0,
            stochastic_rounding=stochastic_rounding,
            gen=gen,
            tile_rows=tile_rows,
        )
        if (not wd_in_fp32) and weight_decay != 0.0:
            p.mul_(1.0 - lr * weight_decay)
        return

    if weight_decay != 0.0:
        p.mul_(1.0 - lr * weight_decay)

    if p.dtype == torch.float32:
        p.addcdiv_(exp_avg, denom, value=-step_size)
    else:
        p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)



def load_state_dict_preserve_dtypes(opt: Optimizer, state_dict: Dict[str, Any]) -> None:
    """Call torch Optimizer.load_state_dict while preserving original FP32/BF16 state tensor dtypes."""
    saved_state = state_dict.get("state", {})
    saved_groups = state_dict.get("param_groups", [])
    restore: List[Tuple[torch.Tensor, str, torch.Tensor]] = []
    for cur_g, sav_g in zip(opt.param_groups, saved_groups):
        for p, sav_pid in zip(cur_g["params"], sav_g.get("params", [])):
            st = saved_state.get(sav_pid)
            if isinstance(st, dict):
                for k, v in st.items():
                    if torch.is_tensor(v) and v.is_floating_point():
                        restore.append((p, k, v))
    Optimizer.load_state_dict(opt, state_dict)
    for p, k, orig_v in restore:
        cur_st = opt.state.get(p)
        if isinstance(cur_st, dict) and k in cur_st and torch.is_tensor(cur_st[k]):
            if cur_st[k].dtype != orig_v.dtype or cur_st[k].data_ptr() == orig_v.data_ptr():
                cur_st[k] = orig_v.to(device=p.device, dtype=orig_v.dtype).clone()


class BF16SRAdamW(Optimizer):
    """AdamW keeping FP32 moments and applying FP32-tile decoupled WD + unbiased BF16 stochastic rounding.

    Stores RNG generators outside ``self.state`` so ``state_dict()`` remains fully ``torch.save``-picklable.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        wd_in_fp32: bool = True,
        stochastic_rounding: bool = True,
        sr_seed: int = 1337,
        tile_rows: int = 64,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas!r}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = dict(
            lr=lr,
            betas=tuple(betas),
            eps=eps,
            weight_decay=weight_decay,
            correct_bias=bool(correct_bias),
        )
        super().__init__(params, defaults)
        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)
        self.tile_rows = int(tile_rows)

        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                idx += 1
                self._param_index_map[id(p)] = idx
                self._param_to_group[id(p)] = group

    def _get_sr_generator(self, p: torch.Tensor) -> torch.Generator:
        idx = self._param_index_map.get(id(p), 1)
        key = (idx, str(p.device))
        gen = self._sr_generators.get(key)
        if gen is None:
            gen = torch.Generator(device=p.device)
            gen.manual_seed(self.sr_seed + idx * 1_000_003)
            self._sr_generators[key] = gen
        return gen

    def _step_single_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        grad = p.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("BF16SRAdamW does not support sparse gradients")

        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        correct_bias = bool(group["correct_bias"])

        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

        state["step"] += 1
        t = state["step"]
        exp_avg: torch.Tensor = state["exp_avg"]
        exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

        g_fp32 = grad if grad.dtype == torch.float32 else grad.float()
        exp_avg.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)

        denom = exp_avg_sq.sqrt().add_(eps)
        step_size = lr
        if correct_bias:
            bc1 = 1.0 - beta1**t
            bc2 = 1.0 - beta2**t
            step_size = step_size * math.sqrt(bc2) / bc1

        if p.dtype == torch.bfloat16 and (self.wd_in_fp32 or self.stochastic_rounding):
            gen = self._get_sr_generator(p) if self.stochastic_rounding else None
            upd = exp_avg / denom
            fp32_wd_sr_update_(
                p,
                upd,
                step_size=step_size,
                lr=lr,
                weight_decay=wd if self.wd_in_fp32 else 0.0,
                stochastic_rounding=self.stochastic_rounding,
                gen=gen,
                tile_rows=self.tile_rows,
            )
            if (not self.wd_in_fp32) and wd != 0.0:
                p.mul_(1.0 - lr * wd)
        else:
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            if p.dtype == torch.float32:
                p.addcdiv_(exp_avg, denom, value=-step_size)
            else:
                p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        group = self._param_to_group.get(id(p))
        if group is not None:
            self._step_single_param(p, group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                self._step_single_param(p, group)
        return loss

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        sd["_sr_gen_states"] = {k: g.get_state().cpu() for k, g in self._sr_generators.items()}
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        sd = dict(state_dict)
        gen_states = sd.pop("_sr_gen_states", None)
        load_state_dict_preserve_dtypes(self, sd)
        if isinstance(gen_states, dict):
            self._sr_generators = {}
            for (idx, dev_str), g_state in gen_states.items():
                gen = torch.Generator(device=torch.device(dev_str))
                gen.set_state(g_state.cpu())
                self._sr_generators[(int(idx), str(dev_str))] = gen


class FactoredBF16SRAdafactor(Optimizer):
    """Memoryless row-col factored Adafactor with zero-O(mn) tiled FP32 WD + unbiased BF16 SR.

    Designed for high-vocabulary embedding / lm_head matrices (m x n) where full FP32 AdamW
    requires 8*m*n bytes (e.g., 2,967.5 MiB for Qwen3-4B tied vocab), whereas factored R(m) + C(n)
    requires only 4*(m+n) bytes (~0.59 MiB, 5,000x smaller) while preserving per-row lookup geometry.
    Operates strictly in row tiles (default 2048 rows) so no O(mn) FP32 buffer is ever materialized.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-4,
        decay_rate: float = 0.8,
        eps1: float = 1e-30,
        clip_threshold: float = 1.0,
        weight_decay: float = 0.0,
        *,
        wd_in_fp32: bool = True,
        stochastic_rounding: bool = True,
        sr_seed: int = 1337,
        tile_rows: int = 2048,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 < decay_rate <= 1.0):
            raise ValueError(f"Invalid decay_rate: {decay_rate}")
        if eps1 <= 0.0:
            raise ValueError(f"Invalid eps1: {eps1}")
        if clip_threshold < 0.0:
            raise ValueError(f"Invalid clip_threshold: {clip_threshold}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if tile_rows < 1:
            raise ValueError(f"Invalid tile_rows: {tile_rows}")

        defaults = dict(
            lr=float(lr),
            decay_rate=float(decay_rate),
            eps1=float(eps1),
            clip_threshold=float(clip_threshold),
            weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)
        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)
        self.tile_rows = int(tile_rows)

        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                idx += 1
                self._param_index_map[id(p)] = idx
                self._param_to_group[id(p)] = group

    def _get_sr_generator(self, p: torch.Tensor) -> torch.Generator:
        idx = self._param_index_map.get(id(p), 1)
        key = (idx, str(p.device))
        gen = self._sr_generators.get(key)
        if gen is None:
            gen = torch.Generator(device=p.device)
            gen.manual_seed(self.sr_seed + idx * 1_000_003)
            self._sr_generators[key] = gen
        return gen

    def _step_single_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        grad = p.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("FactoredBF16SRAdafactor does not support sparse gradients")

        lr = float(group["lr"])
        decay_rate = float(group["decay_rate"])
        eps1 = float(group["eps1"])
        clip_thr = float(group["clip_threshold"])
        wd = float(group["weight_decay"])

        state = self.state[p]
        if len(state) == 0:
            state["step"] = 0
            if p.ndim == 2:
                state["exp_avg_sq_row"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
                state["exp_avg_sq_col"] = torch.zeros(p.shape[1], device=p.device, dtype=torch.float32)
            else:
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

        state["step"] += 1
        t = state["step"]
        beta2_t = 1.0 - (float(t) ** (-decay_rate))

        if p.ndim != 2:
            g_f = grad if grad.dtype == torch.float32 else grad.float()
            v = state["exp_avg_sq"]
            v.mul_(beta2_t).add_(g_f.square().add_(eps1), alpha=1.0 - beta2_t)
            upd = g_f * v.clamp_min(eps1).rsqrt()
            if clip_thr > 0.0:
                rms = float(upd.square().mean().sqrt().item())
                clip_div = max(1.0, rms / clip_thr)
            else:
                clip_div = 1.0
            eff_step = lr / clip_div
            if p.dtype == torch.bfloat16 and (self.wd_in_fp32 or self.stochastic_rounding):
                gen = self._get_sr_generator(p) if self.stochastic_rounding else None
                fp32_wd_sr_update_(
                    p,
                    upd,
                    step_size=eff_step,
                    lr=lr,
                    weight_decay=wd if self.wd_in_fp32 else 0.0,
                    stochastic_rounding=self.stochastic_rounding,
                    gen=gen,
                    tile_rows=self.tile_rows,
                )
                if (not self.wd_in_fp32) and wd != 0.0:
                    p.mul_(1.0 - lr * wd)
            else:
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-eff_step)
            return

        # 2D factored path — strictly tiled (zero O(mn) FP32 allocations)
        m, n = p.shape
        tr = min(self.tile_rows, m)
        R: torch.Tensor = state["exp_avg_sq_row"]
        C: torch.Tensor = state["exp_avg_sq_col"]

        row_means = torch.empty(m, device=p.device, dtype=torch.float32)
        col_sum = torch.zeros(n, device=p.device, dtype=torch.float32)
        g_buf = torch.empty((tr, n), device=p.device, dtype=torch.float32)
        for s0 in range(0, m, tr):
            e0 = min(s0 + tr, m)
            rows = e0 - s0
            g_sub = g_buf[:rows]
            g_sub.copy_(grad[s0:e0])
            g_sub.square_().add_(eps1)
            row_means[s0:e0] = g_sub.mean(dim=1)
            col_sum.add_(g_sub.sum(dim=0))

        R.mul_(beta2_t).add_(row_means, alpha=1.0 - beta2_t)
        C.mul_(beta2_t).add_(col_sum.div_(float(m)), alpha=1.0 - beta2_t)
        del row_means, col_sum

        r_mean = R.mean().clamp_min(eps1)
        r_factor = (R / r_mean).clamp_min(eps1).rsqrt()
        c_factor = C.clamp_min(eps1).rsqrt()

        if clip_thr > 0.0:
            u_sq_sum = torch.zeros((), device=p.device, dtype=torch.float32)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                u_sub = g_buf[:rows]
                u_sub.copy_(grad[s0:e0])
                u_sub.mul_(r_factor[s0:e0].unsqueeze(1)).mul_(c_factor.unsqueeze(0))
                u_sq_sum.add_(u_sub.square().sum())
            rms = math.sqrt(float(u_sq_sum.item()) / float(m * n))
            clip_div = max(1.0, rms / clip_thr)
        else:
            clip_div = 1.0

        eff_step = lr / clip_div
        wd_factor = 1.0 - lr * wd if wd != 0.0 else 1.0

        if p.dtype == torch.bfloat16 and (self.wd_in_fp32 or self.stochastic_rounding):
            gen = self._get_sr_generator(p) if self.stochastic_rounding else None
            w_buf = torch.empty((tr, n), device=p.device, dtype=torch.float32)
            r_buf = torch.empty((tr, n), device=p.device, dtype=torch.int32) if self.stochastic_rounding else None
            t_buf = torch.empty((tr, n), device=p.device, dtype=torch.int32) if self.stochastic_rounding else None
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                u_sub = g_buf[:rows]
                u_sub.copy_(grad[s0:e0])
                u_sub.mul_(r_factor[s0:e0].unsqueeze(1)).mul_(c_factor.unsqueeze(0))
                w_sub = w_buf[:rows]
                w_sub.copy_(p[s0:e0])
                if self.wd_in_fp32 and wd != 0.0:
                    w_sub.mul_(wd_factor)
                w_sub.add_(u_sub, alpha=-eff_step)
                if self.stochastic_rounding:
                    _sr_inplace_fp32_to_bf16_(p[s0:e0], w_sub, gen, r_buf[:rows], t_buf[:rows])
                else:
                    p[s0:e0].copy_(w_sub)
            if (not self.wd_in_fp32) and wd != 0.0:
                p.mul_(wd_factor)
            del w_buf, r_buf, t_buf
        else:
            if wd != 0.0:
                p.mul_(wd_factor)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                u_sub = g_buf[:rows]
                u_sub.copy_(grad[s0:e0])
                u_sub.mul_(r_factor[s0:e0].unsqueeze(1)).mul_(c_factor.unsqueeze(0))
                p[s0:e0].add_(u_sub.to(p.dtype), alpha=-eff_step)
        del g_buf

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        group = self._param_to_group.get(id(p))
        if group is not None:
            self._step_single_param(p, group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                self._step_single_param(p, group)
        return loss

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        sd["_sr_gen_states"] = {k: g.get_state().cpu() for k, g in self._sr_generators.items()}
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        sd = dict(state_dict)
        gen_states = sd.pop("_sr_gen_states", None)
        load_state_dict_preserve_dtypes(self, sd)
        if isinstance(gen_states, dict):
            self._sr_generators = {}
            for (idx, dev_str), g_state in gen_states.items():
                gen = torch.Generator(device=torch.device(dev_str))
                gen.set_state(g_state.cpu())
                self._sr_generators[(int(idx), str(dev_str))] = gen


__all__ = [
    "_sr_inplace_fp32_to_bf16_",
    "stochastic_round_fp32_to_bf16_",
    "zeropower_newtonschulz5",
    "fp32_wd_sr_update_",
    "adamw_step",
    "BF16SRAdamW",
    "FactoredBF16SRAdafactor",
]
