"""Unified model parameter partitioning, MultiOpt wrapper, state accounting, and SubPolar optimizer factory."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch

from .bf16_utils import BF16SRAdamW, FactoredBF16SRAdafactor
from .subpolar import SubPolar

# Unified auxiliary AdamW hyperparameters for vocab (embed_tokens/lm_head) + 1D params
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-6


def hidden_2d_modules(
    model: torch.nn.Module,
    trainable_only: bool = False,
) -> List[Tuple[str, torch.nn.Linear]]:
    """Hidden 2D Linear weights inside Transformer blocks (excluding lm_head). Works on plain and PEFT models."""
    out: List[Tuple[str, torch.nn.Linear]] = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and m.weight.dim() == 2 and "lm_head" not in name:
            if trainable_only and not m.weight.requires_grad:
                continue
            out.append((name, m))
    return out


def vocab_2d_params(
    model: torch.nn.Module,
    hidden: List[Tuple[str, torch.nn.Linear]],
    include_frozen: bool = False,
) -> List[torch.nn.Parameter]:
    """Deduplicated 2D vocab parameters (embed_tokens / lm_head), preserving tied-weight identity."""
    hs = {id(m.weight) for _, m in hidden}
    seen = set()
    out: List[torch.nn.Parameter] = []
    for name, m in model.named_modules():
        w = getattr(m, "weight", None)
        if not isinstance(w, torch.nn.Parameter) or w.dim() != 2:
            continue
        if (not include_frozen) and (not w.requires_grad):
            continue
        if id(w) in hs or id(w) in seen:
            continue
        if isinstance(m, torch.nn.Embedding) or "lm_head" in name or "embed_tokens" in name:
            seen.add(id(w))
            out.append(w)
    return out


def aux_vocab_1d_params(
    model: torch.nn.Module,
    hidden: List[Tuple[str, torch.nn.Linear]],
) -> List[torch.nn.Parameter]:
    """Auxiliary parameters routed to AdamW: vocab embed_tokens / lm_head + 1D norms/biases."""
    hs = {id(m.weight) for _, m in hidden}
    return [p for p in model.parameters() if p.requires_grad and id(p) not in hs]


def norm_1d_params(
    model: torch.nn.Module,
    hidden: List[Tuple[str, torch.nn.Linear]],
    vocab_params: List[torch.nn.Parameter],
) -> List[torch.nn.Parameter]:
    """1D norms/biases (and any remaining non-hidden, non-vocab trainable params)."""
    excl = {id(m.weight) for _, m in hidden} | {id(p) for p in vocab_params}
    return [p for p in model.parameters() if p.requires_grad and id(p) not in excl]


def partition_model_params(
    model: torch.nn.Module,
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """Return disjoint trainable (hidden_2d_params, vocab_2d_params, aux_1d_params) covering 100% of trainable params."""
    hidden = hidden_2d_modules(model, trainable_only=True)
    seen_hid = set()
    hid_params: List[torch.nn.Parameter] = []
    for _, m in hidden:
        w = m.weight
        wid = id(w)
        if wid not in seen_hid:
            seen_hid.add(wid)
            hid_params.append(w)
    v_params = vocab_2d_params(model, hidden, include_frozen=False)
    aux_1d = norm_1d_params(model, hidden, v_params)
    return hid_params, v_params, aux_1d


def resolve_rank(d0: int, d1: int, rank: int, rule: str = "fixed") -> int:
    """Resolve effective SubPolar rank for a (d0, d1) matrix under fixed or parity rules."""
    d_min, d_max = min(d0, d1), max(d0, d1)
    if rule == "parity":
        return min(rank, d_min, max(1, (d_min * d_max) // (d_min + d_max)))
    return min(rank, d_min)


class MultiOpt(torch.optim.Optimizer):
    """Combines hidden-2D, optional vocab, and auxiliary 1D optimizers under one Optimizer interface."""

    def __init__(
        self,
        *opts: Optional[torch.optim.Optimizer],
        main: Optional[torch.optim.Optimizer] = None,
        vocab: Optional[torch.optim.Optimizer] = None,
        aux: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        self.opts = [o for o in opts if o is not None]
        if not self.opts:
            raise ValueError("MultiOpt requires at least one non-None sub-optimizer")
        self.main = main if main is not None else self.opts[0]
        self.vocab = vocab
        self.aux = aux if aux is not None else (self.opts[-1] if len(self.opts) > 1 else None)
        self._param_to_opt: Dict[int, torch.optim.Optimizer] = {}
        for o in self.opts:
            for g in o.param_groups:
                for p in g["params"]:
                    pid = id(p)
                    if pid in self._param_to_opt:
                        raise ValueError("Duplicate parameter id across MultiOpt sub-optimizers")
                    self._param_to_opt[pid] = o
        super().__init__([{"params": []}], defaults={})

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for o in self.opts:
            groups.extend(o.param_groups)
        return groups

    @param_groups.setter
    def param_groups(self, value: Any) -> None:
        pass

    @property
    def state(self) -> Dict[Any, Any]:
        merged: Dict[Any, Any] = {}
        for o in self.opts:
            merged.update(o.state)
        return merged

    @state.setter
    def state(self, value: Any) -> None:
        pass

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> None:
        o = self._param_to_opt.get(id(p))
        if o is not None:
            o.step_param(p)

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:
        for o in self.opts:
            o.step()

    def state_dict(self) -> Dict[str, Any]:
        return {"sub_opts": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        sub_states = state_dict.get("sub_opts")
        if sub_states is None or len(sub_states) != len(self.opts):
            raise ValueError(
                f"MultiOpt state_dict mismatch: expected {len(self.opts)} sub_opts, "
                f"got {0 if sub_states is None else len(sub_states)}"
            )
        for o, sd in zip(self.opts, sub_states):
            o.load_state_dict(sd)


def summarize_state_bytes(optimizer: torch.optim.Optimizer, model: torch.nn.Module) -> Dict[str, int]:
    """Return exact hidden-2D, vocab-2D, aux-1D, and total optimizer state bytes (safe id(k) keying)."""
    hidden = hidden_2d_modules(model, trainable_only=False)
    hid_ids = {id(m.weight) for _, m in hidden}
    vocab_ids = {id(p) for p in vocab_2d_params(model, hidden, include_frozen=True)}
    sub_opts = optimizer.opts if isinstance(optimizer, MultiOpt) else [optimizer]

    state_2d = 0
    vocab_state = 0
    aux_1d = 0
    seen = set()
    for o in sub_opts:
        for k, st in o.state.items():
            kid = id(k)
            if kid in seen or not isinstance(st, dict):
                continue
            seen.add(kid)
            b = 0
            for v in st.values():
                if torch.is_tensor(v):
                    b += v.numel() * v.element_size()
            if kid in hid_ids:
                state_2d += b
            elif kid in vocab_ids:
                vocab_state += b
            else:
                aux_1d += b
    total = state_2d + vocab_state + aux_1d
    return {
        "state_2d_bytes": int(state_2d),
        "vocab_state_bytes": int(vocab_state),
        "aux_1d_bytes": int(aux_1d),
        "total_state_bytes": int(total),
    }


def build_subpolar_optimizer(
    model: torch.nn.Module,
    *,
    rank: int = 8,
    vocab_rank: int = 16,
    lr: float = 3e-5,
    vocab_lr: Optional[float] = 1e-5,
    aux_lr: Optional[float] = 1e-5,
    weight_decay: float = 0.0,
    beta1: float = 0.9,
    soft_spec_alpha: float = 0.15,
    vocab_soft_spec_alpha: Optional[float] = None,
    embed_opt: str = "subpolar",
    rank_rule: str = "fixed",
    sft_rms_match: bool = False,
    seed: int = 1337,
) -> MultiOpt:
    """Build a unified 3-partition SubPolar MultiOpt covering hidden 2D, vocab 2D, and 1D norm/bias params."""
    embed_opt_norm = str(embed_opt).lower()
    if embed_opt_norm == "adafactor":
        embed_opt_norm = "adafactor_nolr"
    if embed_opt_norm not in ("subpolar", "adamw", "freeze", "adafactor_nolr"):
        raise ValueError(f"Unknown embed_opt: {embed_opt!r}")

    sr_seed = int(seed)
    eff_aux_lr = float(lr) if aux_lr is None else float(aux_lr)
    eff_vocab_lr = eff_aux_lr if vocab_lr is None else float(vocab_lr)
    eff_v_ssa = float(soft_spec_alpha) if vocab_soft_spec_alpha is None else float(vocab_soft_spec_alpha)

    hidden = hidden_2d_modules(model, trainable_only=True)
    vocab_opt: Optional[torch.optim.Optimizer] = None
    if embed_opt_norm == "adamw":
        aux_params = aux_vocab_1d_params(model, hidden)
        aux_opt: Optional[torch.optim.Optimizer] = (
            BF16SRAdamW(
                aux_params,
                lr=eff_aux_lr,
                betas=ADAM_BETAS,
                eps=ADAM_EPS,
                weight_decay=float(weight_decay),
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=sr_seed + 17,
            )
            if aux_params
            else None
        )
    else:
        v_params = vocab_2d_params(model, hidden, include_frozen=False)
        n1d_params = norm_1d_params(model, hidden, v_params)
        if embed_opt_norm == "freeze":
            for p in v_params:
                p.requires_grad_(False)
        elif embed_opt_norm == "subpolar" and v_params:
            vocab_opt = SubPolar(
                [
                    dict(
                        params=v_params,
                        use_subpolar=True,
                        lr=eff_vocab_lr,
                        rank=int(vocab_rank),
                        rank_rule="fixed",
                        rms_target=0.2,
                        weight_decay=float(weight_decay),
                        beta1=float(beta1),
                        scale_mode="spectral",
                        exploration_alpha=0.05,
                        soft_spec_alpha=eff_v_ssa,
                    )
                ],
                lr=eff_vocab_lr,
                weight_decay=float(weight_decay),
                seed=sr_seed + 31,
                track_stats=False,
                bf16_state=True,
                wd_in_fp32=True,
                stochastic_rounding=True,
                soft_spec_alpha=eff_v_ssa,
            )
        elif embed_opt_norm == "adafactor_nolr" and v_params:
            vocab_opt = FactoredBF16SRAdafactor(
                v_params,
                lr=eff_vocab_lr,
                weight_decay=float(weight_decay),
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=sr_seed + 31,
            )
        aux_opt = (
            BF16SRAdamW(
                n1d_params,
                lr=eff_aux_lr,
                betas=ADAM_BETAS,
                eps=ADAM_EPS,
                weight_decay=float(weight_decay),
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=sr_seed + 17,
            )
            if n1d_params
            else None
        )

    by_shape: "OrderedDict[Tuple[int, ...], List[torch.nn.Parameter]]" = OrderedDict()
    for _, m in hidden:
        by_shape.setdefault(tuple(m.weight.shape), []).append(m.weight)
    groups = []
    for (d0, d1), ps in by_shape.items():
        d_min = min(d0, d1)
        r = resolve_rank(d0, d1, int(rank), rank_rule)
        rms = 0.2 * math.sqrt(d_min / r) if sft_rms_match else 0.2
        groups.append(
            dict(
                params=ps,
                use_subpolar=True,
                lr=float(lr),
                rank=int(rank),
                rank_rule=rank_rule,
                rms_target=rms,
                weight_decay=float(weight_decay),
                beta1=float(beta1),
                scale_mode="spectral",
                exploration_alpha=0.05,
            )
        )
    main_opt = SubPolar(
        groups,
        lr=float(lr),
        weight_decay=float(weight_decay),
        seed=sr_seed,
        track_stats=False,
        bf16_state=True,
        wd_in_fp32=True,
        stochastic_rounding=True,
        soft_spec_alpha=float(soft_spec_alpha),
    )
    return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)
