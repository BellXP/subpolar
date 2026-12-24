# -*- coding: utf-8 -*-
"""Modern 2025-2026 memory-efficient optimizer baselines for fair comparison.

Implements five community baselines with full ``step_param(p)`` + ``step()`` support,
compatible with ``MultiOpt``, ``LayerwiseStepController``, and ``fp32_wd_sr_update_``:

- ``Blockwise8bitAdamW`` (``adamw8bit``): 256-element blockwise int8/uint8 + FP32 absmax AdamW (~2.03 B/p).
- ``QuantizedMuon`` (``muon8bit``): FP8 (e4m3fn) + row-wise FP32 scale Muon momentum (~1.0 B/p).
- ``GaLore2AdamW`` (``galore2``): GaLore 2 with fast randomized SVD subspace refreshes.
- ``FiraAdamW`` (``fira``): FIRA (ICLR'25) with rSVD, norm-scaled full-rank orthogonal residual,
  and scalar norm-growth limiter (<= 1.01).
- ``ScaleOptimizer`` (``scale``): SCALE (ICML'26) zero-state column-normalized 2D hidden updates,
  with optional BF16 first-moment buffer for explicit ``last_layer_params``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

import torch
from torch.optim import Optimizer

from subpolar.baselines.galore_apollo import (
    GaLoreAdamW,
    _TILE_ROWS,
    _get_sr_generator,
    _project_grad,
    _regular_adamw_step,
    _resolve_proj_side,
    _validate_common_hyperparams,
)
from subpolar.optim.bf16_utils import _sr_inplace_fp32_to_bf16_, fp32_wd_sr_update_, zeropower_newtonschulz5

_FP8_E4M3_MAX = 448.0


def _rsvd_projector_refresh_(
    state: Dict[str, Any],
    grad: torch.Tensor,
    rank: int,
    side: str,
    svd_dtype: torch.dtype,
    eff_state_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast randomized SVD subspace refresh for GaLore 2 / FIRA."""
    m, n = grad.shape
    q = min(rank + 8, min(m, n))
    mat = grad if grad.dtype == svd_dtype else grad.to(svd_dtype)
    U, _, V = torch.svd_lowrank(mat, q=q, niter=2)
    del mat
    src = V[:, :rank].T if side == "right" else U[:, :rank]
    if (
        "projector_matrix" in state
        and state["projector_matrix"].shape == src.shape
        and state["projector_matrix"].dtype == eff_state_dtype
    ):
        state["projector_matrix"].copy_(src)
    else:
        state["projector_matrix"] = src.to(eff_state_dtype).contiguous()
    del U, V, src
    return state["projector_matrix"]


_SIGNED_QMAP_CACHE: Dict[torch.device, torch.Tensor] = {}
_UNSIGNED_QMAP_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_signed_dyn_qmap(device: torch.device) -> torch.Tensor:
    t = _SIGNED_QMAP_CACHE.get(device)
    if t is None:
        pos = torch.exp2(torch.linspace(-16.0, 0.0, 127, dtype=torch.float32))
        t = torch.cat([-pos.flip(0), torch.zeros(1, dtype=torch.float32), pos]).to(device)
        _SIGNED_QMAP_CACHE[device] = t
    return t


def _get_unsigned_dyn_qmap(device: torch.device) -> torch.Tensor:
    t = _UNSIGNED_QMAP_CACHE.get(device)
    if t is None:
        pos = torch.exp2(torch.linspace(-18.0, 0.0, 255, dtype=torch.float32))
        t = torch.cat([torch.zeros(1, dtype=torch.float32), pos]).to(device)
        _UNSIGNED_QMAP_CACHE[device] = t
    return t


def _quantize_blockwise_signed_dyn8(x: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 255-level log-dynamic 8-bit blockwise quantization for first moment m (~1.0156 B/p)."""
    n = x.numel()
    n_blocks = (n + block_size - 1) // block_size
    padded_len = n_blocks * block_size
    flat = x.detach().reshape(-1).float()
    if padded_len != n:
        work = torch.zeros(padded_len, device=x.device, dtype=torch.float32)
        work[:n].copy_(flat)
    else:
        work = flat
    blk = work.view(n_blocks, block_size)
    absmax = blk.abs().amax(dim=1).clamp_min_(1e-30)
    normed = blk / absmax[:, None]
    ax = normed.abs()
    k = torch.round((torch.log2(ax.clamp_min(1e-30)) + 16.0) * (126.0 / 16.0)).clamp_(0.0, 126.0).to(torch.int32) + 1
    k = torch.where(ax < (2.0 ** -16.5), torch.zeros_like(k), k)
    q_blk = torch.where(normed >= 0.0, 127 + k, 127 - k).to(torch.uint8)
    return q_blk.view(-1)[:n].contiguous(), absmax.contiguous()


def _dequantize_blockwise_signed_dyn8(q: torch.Tensor, absmax: torch.Tensor, block_size: int, shape: torch.Size) -> torch.Tensor:
    n = q.numel()
    n_blocks = absmax.numel()
    padded_len = n_blocks * block_size
    qmap = _get_signed_dyn_qmap(q.device)
    vals = qmap[q.long()]
    if padded_len != n:
        work = torch.zeros(padded_len, device=q.device, dtype=torch.float32)
        work[:n].copy_(vals)
    else:
        work = vals
    blk = work.view(n_blocks, block_size)
    return (blk * absmax[:, None]).view(-1)[:n].reshape(shape).contiguous()


def _quantize_blockwise_unsigned_sqrt_dyn8(v: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """256-level root-domain (sqrt(v)) log-dynamic 8-bit blockwise quantization covering >10^11 dynamic range in v."""
    n = v.numel()
    n_blocks = (n + block_size - 1) // block_size
    padded_len = n_blocks * block_size
    flat = v.detach().reshape(-1).float().clamp_min(0.0).sqrt_()
    if padded_len != n:
        work = torch.zeros(padded_len, device=v.device, dtype=torch.float32)
        work[:n].copy_(flat)
    else:
        work = flat
    blk = work.view(n_blocks, block_size)
    absmax = blk.amax(dim=1).clamp_min_(1e-30)
    normed = blk / absmax[:, None]
    k = torch.round((torch.log2(normed.clamp_min(1e-30)) + 18.0) * (254.0 / 18.0)).clamp_(0.0, 254.0).to(torch.int32) + 1
    q_blk = torch.where(normed < (2.0 ** -18.5), torch.zeros_like(k), k).to(torch.uint8)
    return q_blk.view(-1)[:n].contiguous(), absmax.contiguous()


def _dequantize_blockwise_unsigned_sq_dyn8(q: torch.Tensor, absmax: torch.Tensor, block_size: int, shape: torch.Size) -> torch.Tensor:
    n = q.numel()
    n_blocks = absmax.numel()
    padded_len = n_blocks * block_size
    qmap = _get_unsigned_dyn_qmap(q.device)
    vals = qmap[q.long()]
    if padded_len != n:
        work = torch.zeros(padded_len, device=q.device, dtype=torch.float32)
        work[:n].copy_(vals)
    else:
        work = vals
    blk = work.view(n_blocks, block_size)
    sigma = (blk * absmax[:, None]).view(-1)[:n].reshape(shape)
    return sigma.square_().contiguous()


class Blockwise8bitAdamW(Optimizer):
    """Pure-PyTorch 256-element blockwise 8-bit AdamW (~2.03 bytes/param persistent state).

    First moment ``m`` is stored in signed ``int8`` and second moment ``v`` in unsigned ``uint8``,
    each paired with per-256-element ``float32`` absmax scaling factors (zero external deps).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        block_size: int = 256,
        correct_bias: bool = True,
        wd_in_fp32: bool = True,
        stochastic_rounding: bool = True,
        sr_seed: int = 1234,
    ) -> None:
        _validate_common_hyperparams(lr, betas, eps, weight_decay)
        if int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        defaults = dict(
            lr=float(lr),
            betas=tuple(betas),
            eps=float(eps),
            weight_decay=float(weight_decay),
            block_size=int(block_size),
            correct_bias=bool(correct_bias),
        )
        super().__init__(params, defaults)
        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)
        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        idx = 0
        for group in self.param_groups:
            _validate_common_hyperparams(group["lr"], group["betas"], group["eps"], group["weight_decay"])
            group.setdefault("block_size", int(block_size))
            group.setdefault("correct_bias", bool(correct_bias))
            for p in group["params"]:
                idx += 1
                self._param_index_map[id(p)] = idx
                self._param_to_group[id(p)] = group

    @torch.no_grad()
    def _step_single_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        grad = p.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("Blockwise8bitAdamW does not support sparse gradients")

        st = self.state[p]
        bs = int(group["block_size"])
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        correct_bias = bool(group["correct_bias"])

        if "step" not in st:
            st["step"] = 0
            m_f = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
            v_f = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
        else:
            m_f = _dequantize_blockwise_signed_dyn8(st["m_q"], st["m_absmax"], bs, p.shape)
            v_f = _dequantize_blockwise_unsigned_sq_dyn8(st["v_q"], st["v_absmax"], bs, p.shape)

        st["step"] += 1
        t = st["step"]
        g_f = grad if grad.dtype == torch.float32 else grad.float()
        m_f.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
        v_f.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)

        m_q, m_abs = _quantize_blockwise_signed_dyn8(m_f, bs)
        v_q, v_abs = _quantize_blockwise_unsigned_sqrt_dyn8(v_f, bs)
        st["m_q"] = m_q
        st["m_absmax"] = m_abs
        st["v_q"] = v_q
        st["v_absmax"] = v_abs

        v_sqrt = v_f.sqrt_()
        if correct_bias:
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            denom = v_sqrt.div_(math.sqrt(bc2)).add_(eps)
            step_size = lr / bc1
        else:
            denom = v_sqrt.add_(eps)
            step_size = lr
        norm_grad = m_f.div_(denom)
        del v_f

        if (self.wd_in_fp32 or self.stochastic_rounding) and p.dtype == torch.bfloat16:
            sr_gen = (
                _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
                if self.stochastic_rounding
                else None
            )
            fp32_wd_sr_update_(
                p,
                norm_grad,
                step_size=step_size,
                lr=lr,
                weight_decay=wd if self.wd_in_fp32 else 0.0,
                stochastic_rounding=self.stochastic_rounding,
                gen=sr_gen,
                tile_rows=_TILE_ROWS,
            )
            if (not self.wd_in_fp32) and wd > 0.0:
                p.add_(p, alpha=-lr * wd)
        else:
            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(norm_grad.to(p.dtype), alpha=-step_size)
        del norm_grad

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        group = self._param_to_group.get(id(p))
        if group is not None:
            self._step_single_param(p, group)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                self._step_single_param(p, group)
        return loss

    def get_2d_state_bytes(self) -> int:
        total = 0
        for p, st in self.state.items():
            if isinstance(p, torch.Tensor) and p.ndim == 2 and isinstance(st, dict):
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
        return total


class QuantizedMuon(Optimizer):
    """FP8 (``float8_e4m3fn`` + row-wise FP32 absmax scale) momentum Muon optimizer (~1.0 B/p)."""

    def __init__(
        self,
        lr: float = 0.02,
        wd: float = 0.0,
        muon_params: Optional[Iterable[torch.Tensor]] = None,
        adamw_params: Optional[Iterable[torch.Tensor]] = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_betas: Tuple[float, float] = (0.95, 0.95),
        adamw_eps: float = 1e-8,
        adamw_lr: Optional[float] = None,
        wd_in_fp32: bool = True,
        stochastic_rounding: bool = True,
        sr_seed: int = 1234,
    ) -> None:
        if muon_params is None and not isinstance(lr, (int, float)):
            muon_params = lr
            lr = 0.02
        defaults = dict(
            lr=float(lr),
            wd=float(wd),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            adamw_betas=tuple(adamw_betas),
            adamw_eps=float(adamw_eps),
        )
        muon_list = list(muon_params) if muon_params is not None else []
        adamw_list = list(adamw_params) if adamw_params is not None else []
        if adamw_lr is not None:
            param_groups: List[Dict[str, Any]] = []
            if muon_list:
                param_groups.append({"params": muon_list, "lr": float(lr)})
            if adamw_list:
                param_groups.append({"params": adamw_list, "lr": float(adamw_lr)})
            if not param_groups:
                param_groups = [{"params": [], "lr": float(lr)}]
            super().__init__(param_groups, defaults)
        else:
            params = list(muon_list)
            params.extend(adamw_list)
            super().__init__(params, defaults)

        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)
        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                idx += 1
                self._param_index_map[id(p)] = idx
                self._param_to_group[id(p)] = group

        for p in muon_list:
            if p.ndim != 2:
                raise ValueError(f"QuantizedMuon muon_params must be 2D, got {tuple(p.shape)}")
            self.state[p]["use_muon"] = True
        for p in adamw_list:
            self.state[p]["use_muon"] = False

    @staticmethod
    def adjust_lr_for_muon(lr: float, param_shape: torch.Size) -> float:
        A, B = param_shape[:2]
        return float(lr) * (0.2 * math.sqrt(max(A, B)))

    @torch.no_grad()
    def _step_muon_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        g = p.grad
        if g is None:
            return
        if g.ndim > 2:
            g = g.view(g.size(0), -1)

        lr = float(group["lr"])
        wd = float(group.get("wd", 0.0))
        momentum = float(group["momentum"])
        ns_steps = int(group["ns_steps"])
        nesterov = bool(group["nesterov"])
        st = self.state[p]

        work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
        if "momentum_fp8" not in st:
            buf = torch.zeros_like(g, dtype=work_dtype)
        else:
            fp8 = st["momentum_fp8"]
            scale = st["momentum_scale"]
            buf = (fp8.to(torch.float32) * (scale / _FP8_E4M3_MAX)).to(work_dtype)

        g_w = g if g.dtype == work_dtype else g.to(work_dtype)
        buf.mul_(momentum).add_(g_w)
        g_ns = g_w.add(buf, alpha=momentum) if nesterov else buf

        buf_f = buf.float()
        row_scale = buf_f.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-30)
        st["momentum_fp8"] = ((buf_f / row_scale) * _FP8_E4M3_MAX).clamp_(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
            torch.float8_e4m3fn
        )
        st["momentum_scale"] = row_scale.contiguous()
        del buf, buf_f

        u = zeropower_newtonschulz5(g_ns, steps=ns_steps)
        del g_ns
        adjusted_lr = self.adjust_lr_for_muon(lr, p.shape)

        if (self.wd_in_fp32 or self.stochastic_rounding) and p.dtype == torch.bfloat16:
            gen = (
                _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
                if self.stochastic_rounding
                else None
            )
            fp32_wd_sr_update_(
                p.data,
                u,
                step_size=adjusted_lr,
                lr=lr,
                weight_decay=wd if self.wd_in_fp32 else 0.0,
                stochastic_rounding=self.stochastic_rounding,
                gen=gen,
                tile_rows=_TILE_ROWS,
            )
            if (not self.wd_in_fp32) and wd > 0.0:
                p.data.mul_(1.0 - lr * wd)
        else:
            if wd > 0.0:
                p.data.mul_(1.0 - lr * wd)
            p.data.add_(u.to(p.dtype), alpha=-adjusted_lr)

    @torch.no_grad()
    def _step_adamw_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        g = p.grad
        if g is None:
            return
        st = self.state[p]
        sr_gen = (
            _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
            if (self.wd_in_fp32 and self.stochastic_rounding and p.dtype == torch.bfloat16)
            else None
        )
        _regular_adamw_step(
            p=p,
            grad=g,
            state=st,
            lr=float(group["lr"]),
            betas=group["adamw_betas"],
            eps=float(group["adamw_eps"]),
            weight_decay=float(group.get("wd", 0.0)),
            correct_bias=True,
            wd_in_fp32=self.wd_in_fp32,
            stochastic_rounding=self.stochastic_rounding,
            sr_gen=sr_gen,
        )

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        group = self._param_to_group.get(id(p))
        if group is None or p.grad is None:
            return
        if self.state[p].get("use_muon", p.ndim == 2):
            self._step_muon_param(p, group)
        else:
            self._step_adamw_param(p, group)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if self.state[p].get("use_muon", p.ndim == 2):
                    self._step_muon_param(p, group)
                else:
                    self._step_adamw_param(p, group)
        return loss

    def get_2d_state_bytes(self) -> int:
        total = 0
        for p, st in self.state.items():
            if isinstance(st, dict) and st.get("use_muon", False):
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
        return total


class GaLore2AdamW(GaLoreAdamW):
    """GaLore 2 (2025): GaLore with fast randomized SVD subspace refreshes."""

    @torch.no_grad()
    def _step_lowrank(self, p: torch.Tensor, grad: torch.Tensor, group: Dict[str, Any], state: Dict[str, Any]) -> None:
        m, n = p.shape
        rank = int(group["rank"])
        gap = int(group["update_proj_gap"])
        scale = float(group["scale"])
        proj_type = str(group["proj_type"])
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        correct_bias = bool(group["correct_bias"])

        eff_state_dtype = torch.float64 if p.dtype == torch.float64 else self.state_dtype
        svd_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        side = _resolve_proj_side(m, n, proj_type)

        if "step" not in state:
            state["step"] = 0

        if "projector_matrix" not in state or (state["step"] % gap == 0):
            P = _rsvd_projector_refresh_(state, grad, rank, side, svd_dtype, eff_state_dtype)
        else:
            P = state["projector_matrix"]

        grad_proj = _project_grad(grad, P, side, eff_state_dtype)

        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(grad_proj, dtype=eff_state_dtype)
            state["exp_avg_sq"] = torch.zeros_like(grad_proj, dtype=eff_state_dtype)

        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        state["step"] += 1
        t = state["step"]

        exp_avg.mul_(beta1).add_(grad_proj, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad_proj, grad_proj, value=1.0 - beta2)
        del grad_proj

        denom = exp_avg_sq.sqrt().add_(eps)
        step_size = lr
        if correct_bias:
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            step_size = step_size * math.sqrt(bc2) / bc1

        norm_grad = exp_avg / denom
        del denom

        A, B = (norm_grad, P) if side == "right" else (P, norm_grad)
        tr = min(_TILE_ROWS, m)
        if self.wd_in_fp32 and p.dtype == torch.bfloat16:
            A_f = A if A.dtype == torch.float32 else A.float()
            B_f = B if B.dtype == torch.float32 else B.float()
            w_buf = torch.empty((tr, n), device=p.device, dtype=torch.float32)
            gen = (
                _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
                if self.stochastic_rounding
                else None
            )
            r_buf = torch.empty((tr, n), device=p.device, dtype=torch.int32) if self.stochastic_rounding else None
            t_buf = torch.empty((tr, n), device=p.device, dtype=torch.int32) if self.stochastic_rounding else None
            wd_factor = 1.0 - lr * wd
            eff_alpha = -(step_size * scale)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                w_sub = w_buf[:rows]
                w_sub.copy_(p[s0:e0])
                if wd > 0.0:
                    w_sub.mul_(wd_factor)
                w_sub.addmm_(A_f[s0:e0], B_f, beta=1.0, alpha=eff_alpha)
                if self.stochastic_rounding:
                    _sr_inplace_fp32_to_bf16_(p[s0:e0], w_sub, gen, r_buf[:rows], t_buf[:rows])
                else:
                    p[s0:e0].copy_(w_sub)
            del w_buf, r_buf, t_buf, A_f, B_f
        else:
            upd_buf = torch.empty((tr, n), device=p.device, dtype=eff_state_dtype)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                upd_sub = upd_buf[:rows]
                torch.mm(A[s0:e0], B, out=upd_sub)
                if scale != 1.0:
                    upd_sub.mul_(scale)
                p[s0:e0].add_(upd_sub.to(p.dtype), alpha=-step_size)
            del upd_buf
            if wd > 0.0:
                p.add_(p, alpha=-lr * wd)
        del norm_grad, A, B


class FiraAdamW(GaLoreAdamW):
    """FIRA (ICLR'25, 2410.01623): rSVD low-rank Adam + norm-scaled orthogonal complement residual + norm-growth limiter."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        state_dtype: Union[torch.dtype, str] = torch.float32,
        wd_in_fp32: bool = True,
        stochastic_rounding: bool = True,
        sr_seed: int = 1234,
        norm_growth_rate: float = 1.01,
    ) -> None:
        if float(norm_growth_rate) <= 0.0:
            raise ValueError(f"norm_growth_rate must be > 0, got {norm_growth_rate}")
        super().__init__(
            params=params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            correct_bias=correct_bias,
            state_dtype=state_dtype,
            wd_in_fp32=wd_in_fp32,
            stochastic_rounding=stochastic_rounding,
            sr_seed=sr_seed,
        )
        self.norm_growth_rate = float(norm_growth_rate)
        for group in self.param_groups:
            group.setdefault("norm_growth_rate", self.norm_growth_rate)

    @torch.no_grad()
    def _step_lowrank(self, p: torch.Tensor, grad: torch.Tensor, group: Dict[str, Any], state: Dict[str, Any]) -> None:
        m, n = p.shape
        rank = int(group["rank"])
        gap = int(group["update_proj_gap"])
        scale = float(group["scale"])
        proj_type = str(group["proj_type"])
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        correct_bias = bool(group["correct_bias"])
        growth_rate = float(group.get("norm_growth_rate", self.norm_growth_rate))

        eff_state_dtype = torch.float64 if p.dtype == torch.float64 else self.state_dtype
        svd_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        side = _resolve_proj_side(m, n, proj_type)

        if "step" not in state:
            state["step"] = 0

        if "projector_matrix" not in state or (state["step"] % gap == 0):
            P = _rsvd_projector_refresh_(state, grad, rank, side, svd_dtype, eff_state_dtype)
        else:
            P = state["projector_matrix"]

        grad_proj = _project_grad(grad, P, side, eff_state_dtype)

        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(grad_proj, dtype=eff_state_dtype)
            state["exp_avg_sq"] = torch.zeros_like(grad_proj, dtype=eff_state_dtype)

        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        state["step"] += 1
        t = state["step"]

        exp_avg.mul_(beta1).add_(grad_proj, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad_proj, grad_proj, value=1.0 - beta2)

        denom = exp_avg_sq.sqrt().add_(eps)
        bc_factor = (math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)) if correct_bias else 1.0
        adam_sub = (exp_avg / denom).mul_(bc_factor * scale)
        del denom

        norm_adam = float(torch.linalg.vector_norm(adam_sub, dtype=torch.float32).item())
        norm_r = float(torch.linalg.vector_norm(grad_proj, dtype=torch.float32).item())
        phi_t = norm_adam / (norm_r + 1e-8)

        P_f = P if P.dtype == torch.float32 else P.float()
        G_f = grad if grad.dtype == torch.float32 else grad.float()
        R_f = grad_proj if grad_proj.dtype == torch.float32 else grad_proj.float()
        A_f = adam_sub if adam_sub.dtype == torch.float32 else adam_sub.float()
        del grad_proj, adam_sub

        if side == "left":
            upd = torch.mm(P_f, A_f)
            orth_resid = G_f - torch.mm(P_f, R_f)
        else:
            upd = torch.mm(A_f, P_f)
            orth_resid = G_f - torch.mm(R_f, P_f)
        upd.add_(orth_resid, alpha=phi_t)
        del orth_resid, P_f, G_f, R_f, A_f

        # Scalar Norm-Growth Limiter (0 tensor state bytes)
        curr_norm = float(torch.linalg.vector_norm(upd, dtype=torch.float32).item())
        prev_norm = state.get("prev_norm", None)
        if prev_norm is not None and prev_norm > 0.0 and curr_norm > prev_norm * growth_rate:
            capped = prev_norm * growth_rate
            upd.mul_(capped / (curr_norm + 1e-12))
            curr_norm = capped
        state["prev_norm"] = curr_norm

        if (self.wd_in_fp32 or self.stochastic_rounding) and p.dtype == torch.bfloat16:
            sr_gen = (
                _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
                if self.stochastic_rounding
                else None
            )
            fp32_wd_sr_update_(
                p,
                upd,
                step_size=lr,
                lr=lr,
                weight_decay=wd if self.wd_in_fp32 else 0.0,
                stochastic_rounding=self.stochastic_rounding,
                gen=sr_gen,
                tile_rows=_TILE_ROWS,
            )
            if (not self.wd_in_fp32) and wd > 0.0:
                p.add_(p, alpha=-lr * wd)
        else:
            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(upd.to(p.dtype), alpha=-lr)
        del upd


class ScaleOptimizer(Optimizer):
    """SCALE (ICML'26): Zero-state column-normalized 2D hidden updates + optional BF16 1st-moment last layer."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
        momentum: float = 0.9,
        last_layer_params: Optional[Iterable[torch.Tensor]] = None,
        adamw_params: Optional[Iterable[torch.Tensor]] = None,
        adamw_betas: Tuple[float, float] = (0.9, 0.999),
        adamw_lr: Optional[float] = None,
        wd_in_fp32: bool = True,
        stochastic_rounding: bool = True,
        sr_seed: int = 1234,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Invalid momentum: {momentum}")

        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            eps=float(eps),
            momentum=float(momentum),
            adamw_betas=tuple(adamw_betas),
        )
        base_params = list(params)
        self._last_layer_pids: Set[int] = {id(p) for p in (last_layer_params or [])}
        self._adamw_pids: Set[int] = {id(p) for p in (adamw_params or [])}

        base_pids = {id(p) for g in base_params for p in (g["params"] if isinstance(g, dict) else [g])}
        extra_last = [p for p in (last_layer_params or []) if id(p) not in base_pids]
        extra_adamw = [p for p in (adamw_params or []) if id(p) not in base_pids]

        if isinstance(base_params[0], dict) if base_params else False:
            param_groups = base_params
        else:
            param_groups = [{"params": base_params, "lr": float(lr)}]
        if extra_last:
            param_groups.append({"params": extra_last, "lr": float(lr)})
        if extra_adamw:
            param_groups.append({"params": extra_adamw, "lr": float(adamw_lr if adamw_lr is not None else lr)})

        super().__init__(param_groups, defaults)
        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)
        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        idx = 0
        for group in self.param_groups:
            group.setdefault("adamw_betas", tuple(adamw_betas))
            for p in group["params"]:
                idx += 1
                self._param_index_map[id(p)] = idx
                self._param_to_group[id(p)] = group

    @torch.no_grad()
    def _step_single_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        g = p.grad
        if g is None:
            return
        if g.is_sparse:
            raise RuntimeError("ScaleOptimizer does not support sparse gradients")

        pid = id(p)
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        eps = float(group["eps"])
        sr_gen = (
            _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(pid, 1))
            if (self.wd_in_fp32 and self.stochastic_rounding and p.dtype == torch.bfloat16)
            else None
        )

        if pid in self._adamw_pids or p.ndim != 2:
            _regular_adamw_step(
                p=p,
                grad=g,
                state=self.state[p],
                lr=lr,
                betas=group["adamw_betas"],
                eps=eps,
                weight_decay=wd,
                correct_bias=True,
                wd_in_fp32=self.wd_in_fp32,
                stochastic_rounding=self.stochastic_rounding,
                sr_gen=sr_gen,
            )
            return

        m, _ = g.shape
        if pid in self._last_layer_pids:
            st = self.state[p]
            mom = float(group["momentum"])
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(g, dtype=torch.bfloat16)
            buf = st["exp_avg"]
            g_bf = g if g.dtype == torch.bfloat16 else g.bfloat16()
            buf.mul_(mom).add_(g_bf, alpha=1.0 - mom)
            src_f = buf.float()
        else:
            src_f = g if g.dtype == torch.float32 else g.float()

        col_norm = src_f.norm(dim=0, keepdim=True).clamp_min_(eps)
        upd = src_f.div(col_norm).mul_(math.sqrt(float(m)))
        del col_norm

        if (self.wd_in_fp32 or self.stochastic_rounding) and p.dtype == torch.bfloat16:
            fp32_wd_sr_update_(
                p,
                upd,
                step_size=lr,
                lr=lr,
                weight_decay=wd if self.wd_in_fp32 else 0.0,
                stochastic_rounding=self.stochastic_rounding,
                gen=sr_gen,
                tile_rows=_TILE_ROWS,
            )
            if (not self.wd_in_fp32) and wd > 0.0:
                p.add_(p, alpha=-lr * wd)
        else:
            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(upd.to(p.dtype), alpha=-lr)
        del upd

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        group = self._param_to_group.get(id(p))
        if group is not None:
            self._step_single_param(p, group)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                self._step_single_param(p, group)
        return loss

    def get_2d_state_bytes(self) -> int:
        total = 0
        for p, st in self.state.items():
            if (
                isinstance(p, torch.Tensor)
                and p.ndim == 2
                and id(p) not in self._adamw_pids
                and id(p) not in self._last_layer_pids
                and isinstance(st, dict)
            ):
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
        return total


__all__ = [
    "Blockwise8bitAdamW",
    "QuantizedMuon",
    "GaLore2AdamW",
    "FiraAdamW",
    "ScaleOptimizer",
]
