# -*- coding: utf-8 -*-
"""GaLoreAdamW and ApolloAdamW optimizers with O(r(m+n) + 64n) transient workspace.

Official algorithm references:
- GaLore projector: https://raw.githubusercontent.com/jiaweizzhao/GaLore/master/galore_torch/galore_projector.py
- GaLore AdamW:     https://raw.githubusercontent.com/jiaweizzhao/GaLore/master/galore_torch/adamw.py
- APOLLO optimizer: https://raw.githubusercontent.com/zhuhanqing/APOLLO/main/apollo_torch/apollo.py
- APOLLO projector: https://raw.githubusercontent.com/zhuhanqing/APOLLO/main/apollo_torch/random_projector.py
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple, Union

import torch
from torch.optim import Optimizer

from subpolar.optim.bf16_utils import _sr_inplace_fp32_to_bf16_, fp32_wd_sr_update_, stochastic_round_fp32_to_bf16_

ADV_DEFAULT = 0xF
_VALID_PROJ_TYPES = ("std", "reverse_std", "left", "right")
_VALID_SCALE_TYPES = ("channel", "tensor")
_VALID_APOLLO_PROJ = ("random", "svd")
_TILE_ROWS = 64


def stable_randn(
    shape: Union[int, Sequence[int]],
    seed: int,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = torch.float32,
) -> torch.Tensor:
    """Generate a deterministic standard normal tensor from a fixed integer seed."""
    if device is None:
        device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def next_seed(seed: int, adv: int = ADV_DEFAULT) -> int:
    """Advance an integer seed deterministically using the CPU RNG."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, torch.iinfo(torch.int64).max, (adv,), generator=generator).tolist()[-1]


def _resolve_state_dtype(state_dtype: Union[torch.dtype, str]) -> torch.dtype:
    if isinstance(state_dtype, torch.dtype):
        if state_dtype in (torch.float32, torch.bfloat16, torch.float64):
            return state_dtype
        raise ValueError(f"Unsupported state_dtype: {state_dtype}")
    if isinstance(state_dtype, str):
        key = state_dtype.strip().lower()
        mapping = {
            "fp32": torch.float32,
            "float32": torch.float32,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp64": torch.float64,
            "float64": torch.float64,
        }
        if key in mapping:
            return mapping[key]
    raise ValueError(f"Unsupported state_dtype: {state_dtype!r}")


def _resolve_proj_side(m: int, n: int, proj_type: str) -> str:
    if proj_type == "std":
        return "right" if m >= n else "left"
    if proj_type == "reverse_std":
        return "left" if m >= n else "right"
    if proj_type in ("left", "right"):
        return proj_type
    raise ValueError(f"Unknown proj_type: {proj_type!r}")


def _validate_common_hyperparams(
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    if lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValueError(f"Invalid betas: {betas!r}")
    if not (0.0 <= betas[0] < 1.0):
        raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
    if not (0.0 <= betas[1] < 1.0):
        raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
    if eps < 0.0:
        raise ValueError(f"Invalid epsilon value: {eps}")
    if weight_decay < 0.0:
        raise ValueError(f"Invalid weight_decay value: {weight_decay}")


def _validate_lowrank_group_common(group: Dict[str, Any]) -> None:
    rank = group["rank"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"Invalid rank: {rank!r}")
    gap = group["update_proj_gap"]
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 1:
        raise ValueError(f"Invalid update_proj_gap: {gap!r}")
    scale = group["scale"]
    if scale <= 0.0:
        raise ValueError(f"Invalid scale: {scale!r}")
    proj_type = group["proj_type"]
    if proj_type not in _VALID_PROJ_TYPES:
        raise ValueError(f"Unknown proj_type: {proj_type!r}")
    for p in group["params"]:
        if p.ndim != 2:
            raise ValueError(f"Low-rank parameter must be 2D, got shape {tuple(p.shape)}")
        if rank > min(p.shape[0], p.shape[1]):
            raise ValueError(f"rank ({rank}) exceeds min parameter dim ({min(p.shape[0], p.shape[1])})")


def _regular_adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    state: Dict[str, Any],
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    correct_bias: bool,
    wd_in_fp32: bool = False,
    stochastic_rounding: bool = False,
    sr_gen: Optional[torch.Generator] = None,
) -> None:
    reg_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
    if "step" not in state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(p, dtype=reg_dtype)
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=reg_dtype)

    state["step"] += 1
    t = state["step"]
    beta1, beta2 = betas
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]

    g_f = grad if grad.dtype == reg_dtype else grad.to(reg_dtype)
    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)

    denom = exp_avg_sq.sqrt().add_(eps)
    step_size = lr
    if correct_bias:
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t
        step_size = step_size * math.sqrt(bc2) / bc1

    norm_grad = exp_avg / denom
    if wd_in_fp32 and p.dtype == torch.bfloat16:
        fp32_wd_sr_update_(
            p,
            norm_grad,
            step_size=step_size,
            lr=lr,
            weight_decay=weight_decay,
            stochastic_rounding=stochastic_rounding,
            gen=sr_gen,
            tile_rows=_TILE_ROWS,
        )
        return

    if p.dtype == norm_grad.dtype:
        p.add_(norm_grad, alpha=-step_size)
    else:
        p.add_(norm_grad.to(p.dtype), alpha=-step_size)

    if weight_decay > 0.0:
        p.add_(p, alpha=-lr * weight_decay)


def _get_sr_generator(
    gen_cache: Dict[Tuple[int, str], torch.Generator],
    device: torch.device,
    sr_seed: int,
    param_idx: int,
) -> torch.Generator:
    key = (int(param_idx), str(device))
    gen = gen_cache.get(key)
    if gen is None:
        gen = torch.Generator(device=device)
        gen.manual_seed(sr_seed + param_idx * 1_000_003)
        gen_cache[key] = gen
    return gen


def _project_grad(grad: torch.Tensor, P: torch.Tensor, side: str, out_dtype: torch.dtype) -> torch.Tensor:
    P_g = P if P.dtype == grad.dtype else P.to(grad.dtype)
    if side == "right":
        low = torch.mm(grad, P_g.T)
    else:
        low = torch.mm(P_g.T, grad)
    return low if low.dtype == out_dtype else low.to(out_dtype)


def _svd_projector_refresh_(
    state: Dict[str, Any],
    grad: torch.Tensor,
    rank: int,
    side: str,
    svd_dtype: torch.dtype,
    eff_state_dtype: torch.dtype,
) -> torch.Tensor:
    mat = grad if grad.dtype == svd_dtype else grad.to(svd_dtype)
    U, _, Vh = torch.linalg.svd(mat, full_matrices=False)
    del mat
    src = Vh[:rank, :] if side == "right" else U[:, :rank]
    if "projector_matrix" in state and state["projector_matrix"].shape == src.shape and state["projector_matrix"].dtype == eff_state_dtype:
        state["projector_matrix"].copy_(src)
    else:
        state["projector_matrix"] = src.to(eff_state_dtype).contiguous()
    del U, Vh, src
    return state["projector_matrix"]


class GaLoreAdamW(Optimizer):
    """GaLore low-rank AdamW with persistent flat state keys and 64-row tiled writeback."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        state_dtype: Union[torch.dtype, str] = torch.float32,
        wd_in_fp32: bool = False,
        stochastic_rounding: bool = False,
        sr_seed: int = 1234,
    ) -> None:
        _validate_common_hyperparams(lr, betas, eps, weight_decay)
        resolved_state_dtype = _resolve_state_dtype(state_dtype)

        defaults = dict(
            lr=lr,
            betas=tuple(betas),
            eps=eps,
            weight_decay=weight_decay,
            correct_bias=bool(correct_bias),
        )
        super().__init__(params, defaults)

        self.state_dtype = resolved_state_dtype
        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)

        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        param_idx = 0
        for group in self.param_groups:
            _validate_common_hyperparams(
                group["lr"], group["betas"], group["eps"], group["weight_decay"]
            )
            if "rank" in group:
                group.setdefault("update_proj_gap", 200)
                group.setdefault("scale", 0.25)
                group.setdefault("proj_type", "std")
                _validate_lowrank_group_common(group)
            for p in group["params"]:
                param_idx += 1
                self._param_index_map[id(p)] = param_idx
                self._param_to_group[id(p)] = group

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
            P = _svd_projector_refresh_(state, grad, rank, side, svd_dtype, eff_state_dtype)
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

        # Project back and write back in 64-row tiles: upd = (A @ B) * scale
        if side == "right":
            A, B = norm_grad, P
        else:
            A, B = P, norm_grad

        tr = min(_TILE_ROWS, m)
        if self.wd_in_fp32 and p.dtype == torch.bfloat16:
            A_f = A if A.dtype == torch.float32 else A.float()
            B_f = B if B.dtype == torch.float32 else B.float()
            w_buf = torch.empty((tr, n), device=p.device, dtype=torch.float32)
            gen = _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1)) if self.stochastic_rounding else None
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
                if p.dtype == upd_sub.dtype:
                    p[s0:e0].add_(upd_sub, alpha=-step_size)
                else:
                    p[s0:e0].add_(upd_sub.to(p.dtype), alpha=-step_size)
            del upd_buf
            if wd > 0.0:
                p.add_(p, alpha=-lr * wd)
        del norm_grad, A, B

    def _step_single_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        grad = p.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("GaLoreAdamW does not support sparse gradients")
        state = self.state[p]
        if "rank" in group:
            self._step_lowrank(p, grad, group, state)
        else:
            sr_gen = (
                _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
                if (self.wd_in_fp32 and self.stochastic_rounding and p.dtype == torch.bfloat16)
                else None
            )
            _regular_adamw_step(
                p=p,
                grad=grad,
                state=state,
                lr=float(group["lr"]),
                betas=group["betas"],
                eps=float(group["eps"]),
                weight_decay=float(group["weight_decay"]),
                correct_bias=bool(group["correct_bias"]),
                wd_in_fp32=self.wd_in_fp32,
                stochastic_rounding=self.stochastic_rounding,
                sr_gen=sr_gen,
            )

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
        for group in self.param_groups:
            if "rank" not in group:
                continue
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
        return total


class ApolloAdamW(Optimizer):
    """APOLLO / APOLLO-Mini optimizer with persistent flat state keys and 64-row tiled writeback."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        scale_front: bool = False,
        disable_nl: bool = False,
        nl_gamma: float = 1.01,
        seed: int = 0,
        state_dtype: Union[torch.dtype, str] = torch.float32,
        wd_in_fp32: bool = False,
        stochastic_rounding: bool = False,
        sr_seed: int = 1234,
    ) -> None:
        _validate_common_hyperparams(lr, betas, eps, weight_decay)
        if nl_gamma <= 1.0:
            raise ValueError(f"Invalid nl_gamma: {nl_gamma} (must be > 1.0)")
        resolved_state_dtype = _resolve_state_dtype(state_dtype)

        defaults = dict(
            lr=lr,
            betas=tuple(betas),
            eps=eps,
            weight_decay=weight_decay,
            correct_bias=bool(correct_bias),
        )
        super().__init__(params, defaults)

        self.scale_front = bool(scale_front)
        self.disable_nl = bool(disable_nl)
        self.nl_gamma = float(nl_gamma)
        self.seed = int(seed)
        self.state_dtype = resolved_state_dtype
        self.wd_in_fp32 = bool(wd_in_fp32)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.sr_seed = int(sr_seed)

        self._param_index_map: Dict[int, int] = {}
        self._param_to_group: Dict[int, Dict[str, Any]] = {}
        self._sr_generators: Dict[Tuple[int, str], torch.Generator] = {}
        param_idx = 0
        for group in self.param_groups:
            _validate_common_hyperparams(
                group["lr"], group["betas"], group["eps"], group["weight_decay"]
            )
            if "rank" in group:
                group.setdefault("update_proj_gap", 200)
                group.setdefault("scale", 1.0)
                group.setdefault("scale_type", "channel")
                group.setdefault("proj", "random")
                group.setdefault("proj_type", "std")
                _validate_lowrank_group_common(group)
                if group["scale_type"] not in _VALID_SCALE_TYPES:
                    raise ValueError(f"Unknown scale_type: {group['scale_type']!r}")
                if group["proj"] not in _VALID_APOLLO_PROJ:
                    raise ValueError(f"Unknown proj: {group['proj']!r}")
            for p in group["params"]:
                param_idx += 1
                self._param_index_map[id(p)] = param_idx
                self._param_to_group[id(p)] = group

    @torch.no_grad()
    def _step_lowrank(self, p: torch.Tensor, grad: torch.Tensor, group: Dict[str, Any], state: Dict[str, Any]) -> None:
        m, n = p.shape
        rank = int(group["rank"])
        gap = int(group["update_proj_gap"])
        scale = float(group["scale"])
        scale_type = str(group["scale_type"])
        proj_kind = str(group["proj"])
        proj_type = str(group["proj_type"])
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        correct_bias = bool(group["correct_bias"])

        eff_state_dtype = torch.float64 if p.dtype == torch.float64 else self.state_dtype
        work_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        side = _resolve_proj_side(m, n, proj_type)
        norm_dim = 0 if side == "left" else 1

        if "step" not in state:
            state["step"] = 0
            state["proj_seed"] = self.seed + self._param_index_map.get(id(p), 1)

        if "projector_matrix" not in state or (state["step"] % gap == 0):
            if proj_kind == "random":
                cur_seed = int(state["proj_seed"])
                p_shape = (rank, n) if side == "right" else (m, rank)
                P_new = stable_randn(p_shape, seed=cur_seed, device=grad.device, dtype=work_dtype).div_(math.sqrt(rank))
                if (
                    "projector_matrix" in state
                    and state["projector_matrix"].shape == p_shape
                    and state["projector_matrix"].dtype == eff_state_dtype
                ):
                    state["projector_matrix"].copy_(P_new)
                else:
                    state["projector_matrix"] = P_new.to(eff_state_dtype)
                del P_new
                state["proj_seed"] = next_seed(cur_seed, adv=ADV_DEFAULT)
                P = state["projector_matrix"]
            else:
                P = _svd_projector_refresh_(state, grad, rank, side, work_dtype, eff_state_dtype)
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
        step_size = lr
        if correct_bias:
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            step_size = step_size * math.sqrt(bc2) / bc1

        norm_grad = exp_avg / denom
        del denom

        if scale_type == "channel":
            s = torch.linalg.vector_norm(norm_grad, dim=norm_dim) / (
                torch.linalg.vector_norm(grad_proj, dim=norm_dim) + 1e-8
            )
            if norm_dim == 1:
                s = s.unsqueeze(1)  # (m, 1)
            else:
                s = s.unsqueeze(0)  # (1, n)
        else:
            s = torch.linalg.vector_norm(norm_grad) / (torch.linalg.vector_norm(grad_proj) + 1e-8)
        del norm_grad, grad_proj

        sqrt_scale = math.sqrt(scale)
        front_mult = sqrt_scale if self.scale_front else 1.0
        back_mult = 1.0 if self.scale_front else sqrt_scale
        tr = min(_TILE_ROWS, m)

        # Pass 1: compute Frobenius norm of scaled_grad = G_raw * s * front_mult in 64-row tiles
        limiter: Optional[torch.Tensor] = None
        if not self.disable_nl:
            norm_sq = torch.zeros((), device=grad.device, dtype=work_dtype)
            tile_buf = torch.empty((tr, n), device=grad.device, dtype=work_dtype)
            s_w = s if s.dtype == work_dtype else s.to(work_dtype)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                t_sub = tile_buf[:rows]
                t_sub.copy_(grad[s0:e0])
                if s_w.ndim == 2 and s_w.shape[0] == m:
                    t_sub.mul_(s_w[s0:e0])
                else:
                    t_sub.mul_(s_w)
                if front_mult != 1.0:
                    t_sub.mul_(front_mult)
                norm_sq.add_(t_sub.square().sum())
            del tile_buf, s_w
            g_norm = norm_sq.sqrt()
            if "scaled_grad_norm" in state:
                prev = state["scaled_grad_norm"].to(work_dtype)
                limiter = torch.clamp_min(g_norm / (prev + 1e-8), self.nl_gamma) / self.nl_gamma
                new_norm = (g_norm / limiter).to(eff_state_dtype)
                state["scaled_grad_norm"].copy_(new_norm)
            else:
                state["scaled_grad_norm"] = g_norm.to(eff_state_dtype)

        # Pass 2: 64-row tiled scaling + writeback
        eff_s = s.to(work_dtype) * (front_mult * back_mult)
        if limiter is not None:
            eff_s = eff_s / limiter

        if self.wd_in_fp32 and p.dtype == torch.bfloat16:
            w_buf = torch.empty((tr, n), device=p.device, dtype=torch.float32)
            g_buf = torch.empty((tr, n), device=p.device, dtype=torch.float32)
            gen = _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1)) if self.stochastic_rounding else None
            r_buf = torch.empty((tr, n), device=p.device, dtype=torch.int32) if self.stochastic_rounding else None
            t_buf = torch.empty((tr, n), device=p.device, dtype=torch.int32) if self.stochastic_rounding else None
            wd_factor = 1.0 - lr * wd
            comb_s = eff_s * (-step_size)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                w_sub = w_buf[:rows]
                g_sub = g_buf[:rows]
                w_sub.copy_(p[s0:e0])
                if wd > 0.0:
                    w_sub.mul_(wd_factor)
                g_sub.copy_(grad[s0:e0])
                if comb_s.ndim == 2 and comb_s.shape[0] == m:
                    g_sub.mul_(comb_s[s0:e0])
                else:
                    g_sub.mul_(comb_s)
                w_sub.add_(g_sub)
                if self.stochastic_rounding:
                    _sr_inplace_fp32_to_bf16_(p[s0:e0], w_sub, gen, r_buf[:rows], t_buf[:rows])
                else:
                    p[s0:e0].copy_(w_sub)
            del w_buf, g_buf, r_buf, t_buf, comb_s
        else:
            upd_buf = torch.empty((tr, n), device=p.device, dtype=work_dtype)
            for s0 in range(0, m, tr):
                e0 = min(s0 + tr, m)
                rows = e0 - s0
                upd_sub = upd_buf[:rows]
                upd_sub.copy_(grad[s0:e0])
                if eff_s.ndim == 2 and eff_s.shape[0] == m:
                    upd_sub.mul_(eff_s[s0:e0])
                else:
                    upd_sub.mul_(eff_s)
                if p.dtype == upd_sub.dtype:
                    p[s0:e0].add_(upd_sub, alpha=-step_size)
                else:
                    p[s0:e0].add_(upd_sub.to(p.dtype), alpha=-step_size)
            del upd_buf
            if wd > 0.0:
                p.add_(p, alpha=-lr * wd)
        del eff_s

    def _step_single_param(self, p: torch.Tensor, group: Dict[str, Any]) -> None:
        grad = p.grad
        if grad is None:
            return
        if grad.is_sparse:
            raise RuntimeError("ApolloAdamW does not support sparse gradients")
        state = self.state[p]
        if "rank" in group:
            self._step_lowrank(p, grad, group, state)
        else:
            sr_gen = (
                _get_sr_generator(self._sr_generators, p.device, self.sr_seed, self._param_index_map.get(id(p), 1))
                if (self.wd_in_fp32 and self.stochastic_rounding and p.dtype == torch.bfloat16)
                else None
            )
            _regular_adamw_step(
                p=p,
                grad=grad,
                state=state,
                lr=float(group["lr"]),
                betas=group["betas"],
                eps=float(group["eps"]),
                weight_decay=float(group["weight_decay"]),
                correct_bias=bool(group["correct_bias"]),
                wd_in_fp32=self.wd_in_fp32,
                stochastic_rounding=self.stochastic_rounding,
                sr_gen=sr_gen,
            )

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
        for group in self.param_groups:
            if "rank" not in group:
                continue
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        total += v.numel() * v.element_size()
        return total


__all__ = [
    "ADV_DEFAULT",
    "stable_randn",
    "next_seed",
    "GaLoreAdamW",
    "ApolloAdamW",
    "stochastic_round_fp32_to_bf16_",
]
