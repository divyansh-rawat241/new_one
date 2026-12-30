"""Unified frozen-kernel checkpoint inspection and loading helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import torch

from erasure.tgn import FrozenTGNKernel
from erasure.tgn_attn import ProperFrozenTGNKernel
from erasure.tgn_multihop import MultiHopFrozenTGNKernel
from erasure.toy import ToyKernel
from erasure.types import IncompatibleModelError

AnyKernel = ToyKernel | FrozenTGNKernel | ProperFrozenTGNKernel | MultiHopFrozenTGNKernel


def inspect_checkpoint_kind(raw: bytes) -> str:
    """Return the kernel kind stored in serialized checkpoint bytes."""
    try:
        payload: Any = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise IncompatibleModelError(f"Failed to read model checkpoint payload: {exc}") from exc

    if not isinstance(payload, dict) or "state_dict" not in payload or "model_id" not in payload:
        raise IncompatibleModelError(
            "Invalid checkpoint format: expected a dict containing 'model_id' and 'state_dict'."
        )
    if "num_layers" in payload and "raw_feature_dim" in payload:
        return "multihop_tgn_attn"
    if "raw_feature_dim" in payload:
        return "tgn_attn"
    if "feature_dim" in payload:
        return "tgn_base"
    raise IncompatibleModelError(
        f"Unrecognized checkpoint keys: {sorted(payload.keys())}. "
        "Expected FrozenTGNKernel, ProperFrozenTGNKernel, or MultiHopFrozenTGNKernel format."
    )


def load_kernel_from_bytes(raw: bytes) -> FrozenTGNKernel | ProperFrozenTGNKernel | MultiHopFrozenTGNKernel:
    """Load any supported frozen TGN kernel checkpoint from raw bytes."""
    kind = inspect_checkpoint_kind(raw)
    if kind == "multihop_tgn_attn":
        return MultiHopFrozenTGNKernel.from_bytes(raw)
    if kind == "tgn_attn":
        return ProperFrozenTGNKernel.from_bytes(raw)
    return FrozenTGNKernel.from_bytes(raw)


def load_kernel(model_path: str | Path | None) -> AnyKernel:
    """Load a frozen kernel from disk, or return the default deterministic ``ToyKernel``."""
    if model_path is None:
        return ToyKernel()
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {p}. Pass --model <path.pt> or omit --model to use ToyKernel."
        )
    return load_kernel_from_bytes(p.read_bytes())
