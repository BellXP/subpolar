"""Self-contained optimizer baselines for fair SubPolar paper reproduction."""

from .galore_apollo import ApolloAdamW, GaLoreAdamW
from .modern_competitors import (
    Blockwise8bitAdamW,
    FiraAdamW,
    GaLore2AdamW,
    QuantizedMuon,
    ScaleOptimizer,
)
from .muon import MuonOptimized

__all__ = [
    "GaLoreAdamW",
    "GaLore2AdamW",
    "FiraAdamW",
    "ApolloAdamW",
    "MuonOptimized",
    "QuantizedMuon",
    "Blockwise8bitAdamW",
    "ScaleOptimizer",
]
