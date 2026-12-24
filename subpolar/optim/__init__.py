"""Core SubPolar optimizer, unified factory, layerwise stepping, and BF16 master-weight utilities."""

from .bf16_utils import (
    BF16SRAdamW,
    FactoredBF16SRAdafactor,
    _sr_inplace_fp32_to_bf16_,
    adamw_step,
    fp32_wd_sr_update_,
    stochastic_round_fp32_to_bf16_,
    zeropower_newtonschulz5,
)
from .factory import (
    ADAM_BETAS,
    ADAM_EPS,
    MultiOpt,
    aux_vocab_1d_params,
    build_subpolar_optimizer,
    hidden_2d_modules,
    norm_1d_params,
    partition_model_params,
    resolve_rank,
    summarize_state_bytes,
    vocab_2d_params,
)
from .chunked_ce import chunked_lm_head_ce, forward_causal_lm_chunked_ce
from .layerwise import LayerwiseStepController
from .ops import (
    bchol_qr_batched,
    ns1_realign_batched,
    polar_wide_batched,
    triton_lowrank_wd_sr_writeback_,
)
from .subpolar import SubPolar, soft_spectral_whiten

__all__ = [
    "SubPolar",
    "LayerwiseStepController",
    "chunked_lm_head_ce",
    "forward_causal_lm_chunked_ce",
    "MultiOpt",
    "build_subpolar_optimizer",
    "partition_model_params",
    "summarize_state_bytes",
    "hidden_2d_modules",
    "vocab_2d_params",
    "aux_vocab_1d_params",
    "norm_1d_params",
    "resolve_rank",
    "ADAM_BETAS",
    "ADAM_EPS",
    "soft_spectral_whiten",
    "BF16SRAdamW",
    "FactoredBF16SRAdafactor",
    "fp32_wd_sr_update_",
    "stochastic_round_fp32_to_bf16_",
    "_sr_inplace_fp32_to_bf16_",
    "zeropower_newtonschulz5",
    "adamw_step",
    "polar_wide_batched",
    "ns1_realign_batched",
    "bchol_qr_batched",
    "triton_lowrank_wd_sr_writeback_",
]
