"""Proper Rossi et al. (2020) TGN-A style model with multi-head temporal graph attention
over neighbor memories, full raw edge-feature projection, and extended read-set tokens.

Unlike ``src/erasure/tgn.py`` (which uses a parameter-free 1-hop edge-feature average
and truncates Wikipedia features 172->8), this module:
- Preserves ALL raw edge features via a learned linear projection (no truncation).
- Aggregates neighbor **memories** M_k, relative time encodings TimeEncoder(dt_k), and
  projected neighbor edge features via real PyTorch ``nn.MultiheadAttention``.
- Exposes explicit attention weights and neighbor memory IDs read so the extended
  read-set validator (``AttnReadSet`` / ``validate_attn_read_set``) can record and
  invalidate neighbor-memory dependencies when an endpoint's own memory is unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import io
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from erasure.events import canonicalize_events
from erasure.tgn import (
    DatasetUnavailableError,
    TimeEncoder,
    _to_writable_f32_tensor,
    average_precision_score_simple,
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
    sample_historical_negative,
)
from erasure.types import Event, NeighborEntry, NodeState, Probe


def _sha_mem_ts(mem: np.ndarray, ts: float) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mem, dtype=np.float32).tobytes())
    h.update(struct.pack("<d", float(ts)))
    return h.hexdigest()[:24]


def _sha_nbrs(nbrs: list[NeighborEntry]) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<I", len(nbrs)))
    for e in nbrs:
        eb = e.event_id.encode("utf-8")
        h.update(struct.pack("<idII", int(e.position), float(e.timestamp), int(e.neighbor_id), len(eb)))
        h.update(eb)
        edge_type = e.edge_type.encode("utf-8")
        h.update(struct.pack("<I", len(edge_type)))
        h.update(edge_type)
        h.update(np.ascontiguousarray(e.features, dtype=np.float32).tobytes())
    return h.hexdigest()[:24]


def _sha_bytes(arr: np.ndarray | None) -> str:
    if arr is None:
        return "none"
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:24]


@dataclass(frozen=True)
class AttnReadSet:
    """Extended read set covering endpoint memories, topology, AND attended neighbor memories."""

    model_id: str
    head_position: int
    epoch: int
    node_tokens: dict[int, str]
    nbr_tokens: dict[int, str]
    nbr_mem_tokens: dict[int, str]  # Every neighbor node k attended inside MultiheadAttention!
    attn_weight_digest: str
    query_feat_digest: str
    src_nbr_mem_weights: tuple[tuple[int, float], ...] = field(default_factory=tuple)
    dst_nbr_mem_weights: tuple[tuple[int, float], ...] = field(default_factory=tuple)
    config_hash: str = ""


def _select_tau_neighbors(
    weights: tuple[tuple[int, float], ...],
    tau: float,
) -> set[int]:
    """Select the minimal highest-weight neighbor IDs whose cumulative mass >= tau."""
    if not weights:
        return set()
    # Aggregate repeated neighbor IDs (multiple recent edges to the same neighbor)
    by_nid: dict[int, float] = {}
    for nid, w in weights:
        by_nid[int(nid)] = by_nid.get(int(nid), 0.0) + float(w)
    ordered = sorted(by_nid.items(), key=lambda kv: (-kv[1], kv[0]))
    selected: set[int] = set()
    cum = 0.0
    for nid, w in ordered:
        selected.add(nid)
        cum += w
        if cum >= tau - 1e-9:
            break
    return selected


def validate_attn_read_set(
    *,
    active_model_id: str,
    active_memories: list[np.ndarray],
    active_timestamps: list[float],
    active_neighbors: dict[int, list[NeighborEntry]],
    read_set: AttnReadSet,
    include_neighbor_memories: bool = True,
    attn_tau: float = 1.0,
    expected_query_feat_digest: str | None = None,
    required_endpoints: tuple[int, ...] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Validate an AttnReadSet against active state.

    Setting ``include_neighbor_memories=False`` reproduces the old Phase 5-9
    endpoint-only validator so we can demonstrate real stale publications on TGN-A.
    Setting ``attn_tau=1.0`` (default) enforces EXACT neighbor-memory validation.
    Setting ``0.0 < attn_tau < 1.0`` opts into approximate top-mass selective
    validation (validating only neighbors carrying cumulative attention mass >= tau
    on each endpoint).

    ``expected_query_feat_digest``: when provided, the read set's query-feature
    digest must match exactly; when omitted, any non-``"none"`` digest fails
    closed with ``("config",)``.

    ``required_endpoints``: when provided, every listed node must appear in
    ``read_set.node_tokens``; otherwise the read set is incomplete and fails
    closed with ``("memory",)``.
    """
    causes: list[str] = []
    if active_model_id != read_set.model_id:
        return False, ("config",)
    if expected_query_feat_digest is not None:
        if read_set.query_feat_digest != expected_query_feat_digest:
            return False, ("config",)
    elif read_set.query_feat_digest not in ("none", ""):
        return False, ("config",)
    if required_endpoints is not None and any(
        int(ep) not in read_set.node_tokens for ep in required_endpoints
    ):
        return False, ("memory",)
    for nid, tok in read_set.node_tokens.items():
        if _sha_mem_ts(active_memories[nid], active_timestamps[nid]) != tok:
            causes.append("memory")
            break
    for nid, tok in read_set.nbr_tokens.items():
        if _sha_nbrs(active_neighbors.get(nid, [])) != tok:
            causes.append("neighborhood")
            break
    if include_neighbor_memories:
        if attn_tau < 1.0 and (read_set.src_nbr_mem_weights or read_set.dst_nbr_mem_weights):
            checked_nids = _select_tau_neighbors(read_set.src_nbr_mem_weights, attn_tau) | _select_tau_neighbors(
                read_set.dst_nbr_mem_weights, attn_tau
            )
            items = [(k, read_set.nbr_mem_tokens[k]) for k in checked_nids if k in read_set.nbr_mem_tokens]
        else:
            items = list(read_set.nbr_mem_tokens.items())
        for knid, tok in items:
            if _sha_mem_ts(active_memories[knid], active_timestamps[knid]) != tok:
                causes.append("neighbor_memory")
                break
    return len(causes) == 0, tuple(causes)


class TemporalGraphAttention(nn.Module):
    """Rossi et al. (2020) style multi-head temporal graph attention over neighbor memories."""

    def __init__(
        self,
        memory_dim: int,
        proj_feat_dim: int,
        time_dim: int,
        attn_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.q_proj = nn.Linear(memory_dim + time_dim, attn_dim)
        self.kv_proj = nn.Linear(memory_dim + time_dim + proj_feat_dim, attn_dim)
        self.mha = nn.MultiheadAttention(embed_dim=attn_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(attn_dim)
        self.out_ff = nn.Sequential(
            nn.Linear(attn_dim + memory_dim, attn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_dim, attn_dim),
        )

    def forward(
        self,
        self_mem: torch.Tensor,         # (1, mem_dim)
        self_tenc: torch.Tensor,        # (1, time_dim)
        nbr_mems: torch.Tensor,         # (K, mem_dim)
        nbr_tencs: torch.Tensor,        # (K, time_dim)
        nbr_feats: torch.Tensor,        # (K, proj_feat_dim)
        *,
        return_per_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(torch.cat([self_mem, self_tenc], dim=-1)).unsqueeze(1)  # (1, 1, attn_dim)
        if nbr_mems.shape[0] == 0:
            zero_ctx = torch.zeros(1, self.attn_dim, dtype=self_mem.dtype, device=self_mem.device)
            emb = self.out_ff(torch.cat([zero_ctx, self_mem], dim=-1))
            empty_w = (
                torch.zeros(self.num_heads, 0, dtype=self_mem.dtype, device=self_mem.device)
                if return_per_head
                else torch.zeros(0, dtype=self_mem.dtype, device=self_mem.device)
            )
            return emb, empty_w
        kv_in = torch.cat([nbr_mems, nbr_tencs, nbr_feats], dim=-1)
        kv = self.kv_proj(kv_in).unsqueeze(0)  # (1, K, attn_dim)
        attn_out, attn_w = self.mha(
            q, kv, kv, need_weights=True, average_attn_weights=not return_per_head
        )
        ctx = self.out_norm(attn_out.squeeze(1) + q.squeeze(1))
        emb = self.out_ff(torch.cat([ctx, self_mem], dim=-1))
        if return_per_head:
            return emb, attn_w.squeeze(0).squeeze(1)  # (1, attn_dim), (H, K)
        return emb, attn_w.squeeze(0).squeeze(0)  # (1, attn_dim), (K,)


class ProperTGNModule(nn.Module):
    """TGN-A: raw feature projection + GRU memory + multi-head temporal attention over neighbor memories.

    Setting ``use_attention=False`` yields a parameter-matched base-TGN ablation that
    aggregates only neighbor edge features and relative times (zero neighbor-memory reads)
    with identical optimizer, projection, LayerNorm, dropout, and head dimensions.
    """

    def __init__(
        self,
        raw_feature_dim: int = 172,
        proj_feat_dim: int = 32,
        memory_dim: int = 32,
        time_dim: int = 16,
        msg_dim: int = 32,
        attn_dim: int = 32,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.raw_feature_dim = raw_feature_dim
        self.proj_feat_dim = proj_feat_dim
        self.memory_dim = memory_dim
        self.time_dim = time_dim
        self.msg_dim = msg_dim
        self.attn_dim = attn_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_p = dropout
        self.use_attention = bool(use_attention)

        # Learned projection preserves ALL raw edge features (zero 172->8 truncation!)
        self.feat_proj = nn.Sequential(
            nn.Linear(raw_feature_dim, proj_feat_dim),
            nn.LayerNorm(proj_feat_dim),
        )
        self.time_enc = TimeEncoder(time_dim)
        msg_in = memory_dim * 2 + time_dim + proj_feat_dim + 1
        self.msg_mlp = nn.Sequential(
            nn.Linear(msg_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, msg_dim),
        )
        self.gru = nn.GRUCell(msg_dim, memory_dim)
        if self.use_attention:
            self.attn: TemporalGraphAttention | None = TemporalGraphAttention(
                memory_dim=memory_dim,
                proj_feat_dim=proj_feat_dim,
                time_dim=time_dim,
                attn_dim=attn_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            self.noattn_proj: nn.Module | None = None
            self.noattn_norm: nn.Module | None = None
            self.noattn_ff: nn.Module | None = None
        else:
            # Base-TGN ablation: reads ONLY edge features & relative time encodings (never M_k).
            self.attn = None
            self.noattn_proj = nn.Linear(time_dim + proj_feat_dim, attn_dim)
            self.noattn_norm = nn.LayerNorm(attn_dim)
            self.noattn_ff = nn.Sequential(
                nn.Linear(attn_dim + memory_dim, attn_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(attn_dim, attn_dim),
            )
        score_in = attn_dim * 2 + memory_dim * 2 + proj_feat_dim + 1
        self.scorer = nn.Sequential(
            nn.Linear(score_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def project_feat(self, raw_feat: torch.Tensor) -> torch.Tensor:
        if raw_feat.shape[-1] < self.raw_feature_dim:
            pad = torch.zeros(*raw_feat.shape[:-1], self.raw_feature_dim - raw_feat.shape[-1], dtype=raw_feat.dtype)
            raw_feat = torch.cat([raw_feat, pad], dim=-1)
        elif raw_feat.shape[-1] > self.raw_feature_dim:
            raw_feat = raw_feat[..., : self.raw_feature_dim]
        return self.feat_proj(raw_feat)

    def compute_endpoint_update(
        self,
        self_mem: torch.Tensor,
        other_mem: torch.Tensor,
        dt: torch.Tensor,
        raw_edge_feat: torch.Tensor,
        direction: torch.Tensor,
    ) -> torch.Tensor:
        t_feat = self.time_enc(torch.log1p(torch.clamp(dt, min=0.0)))
        ef = self.project_feat(raw_edge_feat)
        msg = self.msg_mlp(torch.cat([self_mem, other_mem, t_feat, ef, direction], dim=-1))
        return self.gru(msg, self_mem)

    def _embed_no_attn(
        self,
        self_mem: torch.Tensor,
        nbr_dts: torch.Tensor,
        nbr_tencs: torch.Tensor,
        nbr_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.noattn_proj is not None and self.noattn_norm is not None and self.noattn_ff is not None
        k = nbr_feats.shape[0]
        if k == 0:
            zero_ctx = torch.zeros(1, self.attn_dim, dtype=self_mem.dtype, device=self_mem.device)
            return self.noattn_ff(torch.cat([zero_ctx, self_mem], dim=-1)), torch.zeros(0, dtype=self_mem.dtype)
        ranks = torch.arange(k, dtype=torch.float32, device=self_mem.device).unsqueeze(1)
        w = 1.0 / (1.0 + 0.05 * torch.log1p(torch.clamp(nbr_dts, min=0.0)) + 0.35 * ranks)
        w_norm = w / torch.clamp(w.sum(), min=1e-6)
        ctx_in = self.noattn_proj(torch.cat([nbr_tencs, nbr_feats], dim=-1))
        ctx = self.noattn_norm((w_norm * ctx_in).sum(dim=0, keepdim=True))
        emb = self.noattn_ff(torch.cat([ctx, self_mem], dim=-1))
        return emb, w_norm.squeeze(1)

    def score_pair(
        self,
        src_mem: torch.Tensor,
        dst_mem: torch.Tensor,
        src_dt: torch.Tensor,
        dst_dt: torch.Tensor,
        src_nbr_mems: torch.Tensor,
        src_nbr_dts: torch.Tensor,
        src_nbr_feats: torch.Tensor,
        dst_nbr_mems: torch.Tensor,
        dst_nbr_dts: torch.Tensor,
        dst_nbr_feats: torch.Tensor,
        query_edge_feat: torch.Tensor | None = None,
        *,
        return_per_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_tenc = self.time_enc(torch.log1p(torch.clamp(src_dt, min=0.0)))
        d_tenc = self.time_enc(torch.log1p(torch.clamp(dst_dt, min=0.0)))
        s_ntenc = self.time_enc(torch.log1p(torch.clamp(src_nbr_dts, min=0.0))) if src_nbr_dts.shape[0] > 0 else torch.zeros(0, self.time_dim)
        d_ntenc = self.time_enc(torch.log1p(torch.clamp(dst_nbr_dts, min=0.0))) if dst_nbr_dts.shape[0] > 0 else torch.zeros(0, self.time_dim)
        s_pf = self.project_feat(src_nbr_feats) if src_nbr_feats.shape[0] > 0 else torch.zeros(0, self.proj_feat_dim)
        d_pf = self.project_feat(dst_nbr_feats) if dst_nbr_feats.shape[0] > 0 else torch.zeros(0, self.proj_feat_dim)

        if self.use_attention:
            assert self.attn is not None
            z_src, w_src = self.attn(src_mem, s_tenc, src_nbr_mems, s_ntenc, s_pf, return_per_head=return_per_head)
            z_dst, w_dst = self.attn(dst_mem, d_tenc, dst_nbr_mems, d_ntenc, d_pf, return_per_head=return_per_head)
        else:
            z_src, w_src = self._embed_no_attn(src_mem, src_nbr_dts, s_ntenc, s_pf)
            z_dst, w_dst = self._embed_no_attn(dst_mem, dst_nbr_dts, d_ntenc, d_pf)
        if query_edge_feat is None:
            qf = torch.zeros(1, self.proj_feat_dim, dtype=src_mem.dtype)
        else:
            qf = self.project_feat(query_edge_feat)
        dot = (z_src * z_dst).sum(dim=-1, keepdim=True)
        logit = self.scorer(torch.cat([z_src, z_dst, src_mem, dst_mem, qf, dot], dim=-1)).squeeze(-1)
        return logit, w_src, w_dst


class ProperFrozenTGNKernel:
    """Frozen TGN-A kernel with neighbor-memory attention and extended read-set capture."""

    def __init__(self, module: ProperTGNModule, *, model_id: str, strict_feature_dim: bool = False) -> None:
        self.module = module
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad = False
        self.model_id = model_id
        self.memory_dim = module.memory_dim
        self.feature_dim = module.raw_feature_dim
        self.strict_feature_dim = bool(strict_feature_dim)
        self._dir_src = torch.tensor([[1.0]], dtype=torch.float32)
        self._dir_dst = torch.tensor([[-1.0]], dtype=torch.float32)

    def _fit_raw_feat(self, features: np.ndarray) -> torch.Tensor:
        t = _to_writable_f32_tensor(features.reshape(-1))
        if t.shape[0] == self.feature_dim:
            return t.unsqueeze(0)
        if self.strict_feature_dim:
            raise ValueError(
                f"Expected feature_dim={self.feature_dim}, got {int(t.shape[0])}"
            )
        if t.shape[0] < self.feature_dim:
            return torch.cat([t, torch.zeros(self.feature_dim - t.shape[0], dtype=torch.float32)], dim=0).unsqueeze(0)
        return t[: self.feature_dim].unsqueeze(0)

    def transition(self, event: Event, pre_src: NodeState, pre_dst: NodeState) -> tuple[NodeState, NodeState]:
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(pre_src.memory).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(pre_dst.memory).unsqueeze(0)
            ef = self._fit_raw_feat(event.features)
            dt_s = torch.tensor([[max(0.0, event.timestamp - pre_src.last_timestamp)]], dtype=torch.float32)
            dt_d = torch.tensor([[max(0.0, event.timestamp - pre_dst.last_timestamp)]], dtype=torch.float32)
            new_s = self.module.compute_endpoint_update(s_mem, d_mem, dt_s, ef, self._dir_src)
            new_d = self.module.compute_endpoint_update(d_mem, s_mem, dt_d, ef, self._dir_dst)
            return (
                NodeState(new_s.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=True), float(event.timestamp)),
                NodeState(new_d.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=True), float(event.timestamp)),
            )

    def _pack_nbrs(
        self,
        nbrs: list[NeighborEntry],
        all_memories: list[np.ndarray],
        query_ts: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not nbrs:
            return (
                torch.zeros(0, self.memory_dim, dtype=torch.float32),
                torch.zeros(0, 1, dtype=torch.float32),
                torch.zeros(0, self.feature_dim, dtype=torch.float32),
            )
        mems = torch.stack([_to_writable_f32_tensor(all_memories[e.neighbor_id]) for e in nbrs], dim=0)
        dts = torch.tensor([[max(0.0, query_ts - e.timestamp)] for e in nbrs], dtype=torch.float32)
        feats = torch.cat([self._fit_raw_feat(e.features) for e in nbrs], dim=0)
        return mems, dts, feats

    def score_with_attn(
        self,
        *,
        src_id: int,
        dst_id: int,
        all_memories: list[np.ndarray],
        all_timestamps: list[float],
        all_neighbors: dict[int, list[NeighborEntry]],
        query_timestamp: float,
        head_position: int,
        epoch: int,
        top_k: int = 5,
        query_edge_feat: np.ndarray | None = None,
        config_hash: str = "",
    ) -> tuple[float, np.ndarray, np.ndarray, AttnReadSet]:
        """Score (src_id, dst_id, query_timestamp) reading neighbor memories via multi-head attention."""
        s_nbrs = all_neighbors.get(src_id, [])[:top_k]
        d_nbrs = all_neighbors.get(dst_id, [])[:top_k]
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(all_memories[src_id]).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(all_memories[dst_id]).unsqueeze(0)
            s_dt = torch.tensor([[max(0.0, query_timestamp - all_timestamps[src_id])]], dtype=torch.float32)
            d_dt = torch.tensor([[max(0.0, query_timestamp - all_timestamps[dst_id])]], dtype=torch.float32)
            sn_m, sn_dt, sn_f = self._pack_nbrs(s_nbrs, all_memories, query_timestamp)
            dn_m, dn_dt, dn_f = self._pack_nbrs(d_nbrs, all_memories, query_timestamp)
            qf = self._fit_raw_feat(query_edge_feat) if query_edge_feat is not None else None
            logit, w_s, w_d = self.module.score_pair(s_mem, d_mem, s_dt, d_dt, sn_m, sn_dt, sn_f, dn_m, dn_dt, dn_f, qf)
            sc = float(torch.sigmoid(logit).item())
            ws_np = w_s.detach().cpu().numpy().astype(np.float32)
            wd_np = w_d.detach().cpu().numpy().astype(np.float32)

        nbr_mem_tokens: dict[int, str] = {}
        src_w_tup: tuple[tuple[int, float], ...] = ()
        dst_w_tup: tuple[tuple[int, float], ...] = ()
        if self.module.use_attention:
            for e in s_nbrs:
                nbr_mem_tokens[e.neighbor_id] = _sha_mem_ts(all_memories[e.neighbor_id], all_timestamps[e.neighbor_id])
            for e in d_nbrs:
                nbr_mem_tokens[e.neighbor_id] = _sha_mem_ts(all_memories[e.neighbor_id], all_timestamps[e.neighbor_id])
            src_w_tup = tuple((int(e.neighbor_id), float(ws_np[i])) for i, e in enumerate(s_nbrs))
            dst_w_tup = tuple((int(e.neighbor_id), float(wd_np[i])) for i, e in enumerate(d_nbrs))

        ah = hashlib.sha256()
        ah.update(ws_np.tobytes())
        ah.update(wd_np.tobytes())

        rs = AttnReadSet(
            model_id=self.model_id,
            head_position=int(head_position),
            epoch=int(epoch),
            node_tokens={
                src_id: _sha_mem_ts(all_memories[src_id], all_timestamps[src_id]),
                dst_id: _sha_mem_ts(all_memories[dst_id], all_timestamps[dst_id]),
            },
            nbr_tokens={src_id: _sha_nbrs(s_nbrs), dst_id: _sha_nbrs(d_nbrs)},
            nbr_mem_tokens=nbr_mem_tokens,
            attn_weight_digest=ah.hexdigest()[:24],
            query_feat_digest=_sha_bytes(query_edge_feat),
            src_nbr_mem_weights=src_w_tup,
            dst_nbr_mem_weights=dst_w_tup,
            config_hash=config_hash,
        )
        return sc, ws_np, wd_np, rs

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        """Refuse silent zero-neighbor-memory fallback."""
        raise NotImplementedError(
            "ProperFrozenTGNKernel requires full neighbor-memory access; "
            "call score_with_attn(...) or use ErasureService/ConcurrentErasureService."
        )

    def state_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save(
            {
                "model_id": self.model_id,
                "raw_feature_dim": self.module.raw_feature_dim,
                "proj_feat_dim": self.module.proj_feat_dim,
                "memory_dim": self.module.memory_dim,
                "time_dim": self.module.time_dim,
                "msg_dim": self.module.msg_dim,
                "attn_dim": self.module.attn_dim,
                "hidden_dim": self.module.hidden_dim,
                "num_heads": self.module.num_heads,
                "dropout": self.module.dropout_p,
                "use_attention": self.module.use_attention,
                "state_dict": self.module.state_dict(),
            },
            buf,
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> ProperFrozenTGNKernel:
        p = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        mod = ProperTGNModule(
            raw_feature_dim=int(p["raw_feature_dim"]),
            proj_feat_dim=int(p["proj_feat_dim"]),
            memory_dim=int(p["memory_dim"]),
            time_dim=int(p["time_dim"]),
            msg_dim=int(p["msg_dim"]),
            attn_dim=int(p["attn_dim"]),
            hidden_dim=int(p["hidden_dim"]),
            num_heads=int(p["num_heads"]),
            dropout=float(p["dropout"]),
            use_attention=bool(p.get("use_attention", True)),
        )
        mod.load_state_dict(p["state_dict"])
        return cls(mod, model_id=str(p["model_id"]))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.state_bytes())

    @classmethod
    def load(cls, path: str | Path) -> ProperFrozenTGNKernel:
        return cls.from_bytes(Path(path).read_bytes())


@dataclass
class FullFeatureDataset:
    name: str
    num_nodes: int
    raw_feature_dim: int
    train_events: list[Event]
    val_events: list[Event]
    prefix_events: list[Event]
    post_events: list[Event]
    is_bipartite: bool = True
    source_node_ids: tuple[int, ...] = ()
    dest_node_ids: tuple[int, ...] = ()
    skipped_malformed_rows: int = 0


def load_full_feature_dataset(
    name: str,
    *,
    data_dir: str | Path = "data",
    max_events: int = 600,
    train_frac: float = 0.35,
    val_frac: float = 0.15,
    truncate_feature_dim: int | None = None,
) -> FullFeatureDataset:
    """Load JODIE CSV preserving ALL native edge features (172 for Wikipedia, 4 for MOOC).

    Strictly tracks bipartite user/item partitions and skips truncated/malformed rows
    (such as wikipedia.csv's truncated trailing row 65589).
    """
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise DatasetUnavailableError(f"CSV dataset file not found: {path}")
    raw_events: list[tuple[float, str, int, int, np.ndarray]] = []
    node_map: dict[tuple[str, int], int] = {}
    user_ids: set[int] = set()
    item_ids: set[int] = set()
    skipped_malformed = 0
    expected_fdim: int | None = None

    def _nid(role: str, raw_id: int) -> int:
        k = (role, raw_id)
        if k not in node_map:
            node_map[k] = len(node_map)
        nid = node_map[k]
        if role == "u":
            user_ids.add(nid)
        else:
            item_ids.add(nid)
        return nid

    raw_fdim = 0
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # skip header
        for idx, parts in enumerate(reader):
            if len(raw_events) >= max_events:
                break
            if len(parts) < 5:
                skipped_malformed += 1
                continue
            flen = len(parts) - 4
            if expected_fdim is None:
                expected_fdim = flen
            elif flen != expected_fdim:
                skipped_malformed += 1
                continue
            u = _nid("u", int(parts[0]))
            i = _nid("i", int(parts[1]))
            ts = float(parts[2])
            feat_slice = parts[4 : 4 + truncate_feature_dim] if truncate_feature_dim else parts[4:]
            feats = np.asarray([float(x) for x in feat_slice], dtype=np.float32)
            raw_fdim = max(raw_fdim, int(feats.shape[0]))
            raw_events.append((ts, f"{name}-{idx:07d}", u, i, feats))

    canon = canonicalize_events(raw_events).events
    n = len(canon)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_prefix = n_train + n_val

    prefix: list[Event] = []
    for k, e in enumerate(canon[:n_prefix]):
        prefix.append(Event(position=-(n_prefix - k - 1), event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features, is_post_deploy=False))
    post: list[Event] = []
    for k, e in enumerate(canon[n_prefix:], start=1):
        post.append(Event(position=k, event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features, is_post_deploy=True))

    return FullFeatureDataset(
        name=name,
        num_nodes=len(node_map),
        raw_feature_dim=raw_fdim,
        train_events=prefix[:n_train],
        val_events=prefix[n_train:],
        prefix_events=prefix,
        post_events=post,
        is_bipartite=True,
        source_node_ids=tuple(sorted(user_ids)),
        dest_node_ids=tuple(sorted(item_ids)),
        skipped_malformed_rows=skipped_malformed,
    )


def _eval_val_ap_detailed(
    module: ProperTGNModule,
    num_nodes: int,
    train_events: list[Event],
    val_events: list[Event],
    top_k: int,
    seed: int,
    dest_node_ids: tuple[int, ...] = (),
) -> dict[str, float]:
    """Evaluate random-bipartite AP and historical-negative AP strictly over item destinations."""
    module.eval()
    rng_rand = np.random.default_rng(seed + 999)
    rng_hist = np.random.default_rng(seed + 1999)
    neg_pool = dest_node_ids if dest_node_ids else tuple(range(num_nodes))
    pos_by_src_ts = build_positive_dsts_by_src_ts(val_events)
    mem = torch.zeros(num_nodes, module.memory_dim, dtype=torch.float32)
    last_ts = [0.0] * num_nodes
    nbrs: list[list[NeighborEntry]] = [[] for _ in range(num_nodes)]
    user_hist: dict[int, set[int]] = {}
    seen_dests_set: set[int] = set()
    dir_s = torch.tensor([[1.0]], dtype=torch.float32)
    dir_d = torch.tensor([[-1.0]], dtype=torch.float32)

    def _step_mem(ev: Event) -> None:
        sm = mem[ev.source : ev.source + 1]
        dm = mem[ev.destination : ev.destination + 1]
        dts = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.source])]], dtype=torch.float32)
        dtd = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.destination])]], dtype=torch.float32)
        ef = _to_writable_f32_tensor(ev.features).unsqueeze(0)
        ns = module.compute_endpoint_update(sm, dm, dts, ef, dir_s)
        nd = module.compute_endpoint_update(dm, sm, dtd, ef, dir_d)
        mem[ev.source : ev.source + 1] = ns
        mem[ev.destination : ev.destination + 1] = nd
        last_ts[ev.source] = ev.timestamp
        last_ts[ev.destination] = ev.timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features))
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features))
        del nbrs[ev.source][top_k:]
        del nbrs[ev.destination][top_k:]
        user_hist.setdefault(ev.source, set()).add(ev.destination)
        seen_dests_set.add(ev.destination)

    with torch.no_grad():
        for ev in train_events:
            _step_mem(ev)
        seen_dests = sorted(seen_dests_set)
        yt_r, ys_r = [], []
        yt_h, ys_h = [], []
        user_hist_hits = 0
        for ev in val_events:
            pos_at_t = pos_by_src_ts.get((ev.source, ev.timestamp))
            neg_r = sample_bipartite_negative(rng_rand, ev.source, ev.destination, neg_pool, pos_at_t)
            neg_h, used_uh = sample_historical_negative(
                rng_hist, ev.source, ev.destination, user_hist.get(ev.source, set()), seen_dests, neg_pool, pos_at_t
            )
            if used_uh:
                user_hist_hits += 1

            def _sc(s: int, d: int) -> float:
                sn = nbrs[s]
                dn = nbrs[d]
                sn_m = torch.stack([mem[e.neighbor_id] for e in sn], dim=0) if sn else torch.zeros(0, module.memory_dim)
                dn_m = torch.stack([mem[e.neighbor_id] for e in dn], dim=0) if dn else torch.zeros(0, module.memory_dim)
                sn_dt = torch.tensor([[max(0.0, ev.timestamp - e.timestamp)] for e in sn], dtype=torch.float32) if sn else torch.zeros(0, 1)
                dn_dt = torch.tensor([[max(0.0, ev.timestamp - e.timestamp)] for e in dn], dtype=torch.float32) if dn else torch.zeros(0, 1)
                sn_f = torch.stack([_to_writable_f32_tensor(e.features) for e in sn], dim=0) if sn else torch.zeros(0, module.raw_feature_dim)
                dn_f = torch.stack([_to_writable_f32_tensor(e.features) for e in dn], dim=0) if dn else torch.zeros(0, module.raw_feature_dim)
                s_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[s])]], dtype=torch.float32)
                d_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[d])]], dtype=torch.float32)
                logit, _, _ = module.score_pair(mem[s : s + 1], mem[d : d + 1], s_dt, d_dt, sn_m, sn_dt, sn_f, dn_m, dn_dt, dn_f)
                return float(torch.sigmoid(logit).item())

            pos_sc = _sc(ev.source, ev.destination)
            yt_r.extend([1, 0])
            ys_r.extend([pos_sc, _sc(ev.source, neg_r)])
            yt_h.extend([1, 0])
            ys_h.extend([pos_sc, _sc(ev.source, neg_h)])
            _step_mem(ev)
            if ev.destination not in seen_dests_set:
                seen_dests_set.add(ev.destination)
                seen_dests.append(ev.destination)
    return {
        "val_ap": average_precision_score_simple(yt_r, ys_r),
        "val_ap_hist": average_precision_score_simple(yt_h, ys_h),
        "user_hist_neg_frac": user_hist_hits / max(1, len(val_events)),
    }


def _eval_val_ap(
    module: ProperTGNModule,
    num_nodes: int,
    train_events: list[Event],
    val_events: list[Event],
    top_k: int,
    seed: int,
    dest_node_ids: tuple[int, ...] = (),
) -> float:
    return _eval_val_ap_detailed(module, num_nodes, train_events, val_events, top_k, seed, dest_node_ids)["val_ap"]


def train_proper_tgn(
    ds: FullFeatureDataset,
    *,
    epochs: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    memory_dim: int = 32,
    proj_feat_dim: int = 32,
    time_dim: int = 16,
    hidden_dim: int = 64,
    attn_dim: int = 32,
    num_heads: int = 4,
    top_k: int = 5,
    tbptt_window: int = 16,
    seed: int = 17,
    use_attention: bool = True,
) -> tuple[ProperFrozenTGNKernel, list[dict[str, float]]]:
    configure_deterministic_cpu(seed=seed, num_threads=1)
    neg_pool = ds.dest_node_ids if (ds.is_bipartite and ds.dest_node_ids) else tuple(range(ds.num_nodes))
    pos_by_src_ts = build_positive_dsts_by_src_ts(ds.train_events)
    module = ProperTGNModule(
        raw_feature_dim=ds.raw_feature_dim,
        proj_feat_dim=proj_feat_dim,
        memory_dim=memory_dim,
        time_dim=time_dim,
        msg_dim=memory_dim,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=dropout,
        use_attention=use_attention,
    )
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    dir_s = torch.tensor([[1.0]], dtype=torch.float32)
    dir_d = torch.tensor([[-1.0]], dtype=torch.float32)
    history: list[dict[str, float]] = []
    best_ap = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        module.train()
        rng = np.random.default_rng(seed + ep)
        mem = torch.zeros(ds.num_nodes, memory_dim, dtype=torch.float32)
        last_ts = [0.0] * ds.num_nodes
        nbrs: list[list[NeighborEntry]] = [[] for _ in range(ds.num_nodes)]
        acc_loss = torch.tensor(0.0)
        ep_loss = 0.0
        steps = 0

        for idx, ev in enumerate(ds.train_events):
            neg = sample_bipartite_negative(
                rng,
                ev.source,
                ev.destination,
                neg_pool,
                pos_by_src_ts.get((ev.source, ev.timestamp)),
            )

            def _pack(nid: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                nl = nbrs[nid]
                if not nl:
                    return (
                        torch.zeros(0, memory_dim),
                        torch.zeros(0, 1),
                        torch.zeros(0, ds.raw_feature_dim),
                    )
                return (
                    torch.stack([mem[e.neighbor_id] for e in nl], dim=0),
                    torch.tensor([[max(0.0, ev.timestamp - e.timestamp)] for e in nl], dtype=torch.float32),
                    torch.stack([_to_writable_f32_tensor(e.features) for e in nl], dim=0),
                )

            sm = mem[ev.source : ev.source + 1]
            dm = mem[ev.destination : ev.destination + 1]
            nm = mem[neg : neg + 1]
            s_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.source])]], dtype=torch.float32)
            d_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.destination])]], dtype=torch.float32)
            n_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[neg])]], dtype=torch.float32)
            sn_m, sn_dt, sn_f = _pack(ev.source)
            dn_m, dn_dt, dn_f = _pack(ev.destination)
            nn_m, nn_dt, nn_f = _pack(neg)

            pos_l, _, _ = module.score_pair(sm, dm, s_dt, d_dt, sn_m, sn_dt, sn_f, dn_m, dn_dt, dn_f)
            neg_l, _, _ = module.score_pair(sm, nm, s_dt, n_dt, sn_m, sn_dt, sn_f, nn_m, nn_dt, nn_f)
            loss = loss_fn(pos_l, torch.ones_like(pos_l)) + loss_fn(neg_l, torch.zeros_like(neg_l))
            acc_loss = acc_loss + loss
            ep_loss += float(loss.item())
            steps += 1

            ef = _to_writable_f32_tensor(ev.features).unsqueeze(0)
            new_s = module.compute_endpoint_update(sm, dm, s_dt, ef, dir_s)
            new_d = module.compute_endpoint_update(dm, sm, d_dt, ef, dir_d)
            mem = mem.clone()
            mem[ev.source : ev.source + 1] = new_s
            mem[ev.destination : ev.destination + 1] = new_d
            last_ts[ev.source] = ev.timestamp
            last_ts[ev.destination] = ev.timestamp
            nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features))
            nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features))
            del nbrs[ev.source][top_k:]
            del nbrs[ev.destination][top_k:]

            if (idx + 1) % tbptt_window == 0 or (idx + 1) == len(ds.train_events):
                opt.zero_grad()
                (acc_loss / max(1, steps)).backward()
                torch.nn.utils.clip_grad_norm_(module.parameters(), 2.0)
                opt.step()
                mem = mem.detach()
                acc_loss = torch.tensor(0.0)
                steps = 0

        metrics = _eval_val_ap_detailed(module, ds.num_nodes, ds.train_events, ds.val_events, top_k, seed, neg_pool)
        history.append({
            "epoch": float(ep),
            "train_loss": ep_loss / max(1, len(ds.train_events)),
            "val_ap": float(metrics["val_ap"]),
            "val_ap_hist": float(metrics["val_ap_hist"]),
            "user_hist_neg_frac": float(metrics["user_hist_neg_frac"]),
        })
        if metrics["val_ap"] > best_ap:
            best_ap = metrics["val_ap"]
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}

    if best_state is not None:
        module.load_state_dict(best_state)
    tag = "attn" if use_attention else "base"
    mid = f"tgn-{tag}-{ds.name}-f{ds.raw_feature_dim}-p{proj_feat_dim}-m{memory_dim}-h{num_heads}-s{seed}"
    return ProperFrozenTGNKernel(module, model_id=mid), history
