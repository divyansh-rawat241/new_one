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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from erasure.events import canonicalize_events
from erasure.tgn import (
    TimeEncoder,
    _to_writable_f32_tensor,
    average_precision_score_simple,
    configure_deterministic_cpu,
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


def validate_attn_read_set(
    *,
    active_model_id: str,
    active_memories: list[np.ndarray],
    active_timestamps: list[float],
    active_neighbors: dict[int, list[NeighborEntry]],
    read_set: AttnReadSet,
    include_neighbor_memories: bool = True,
) -> tuple[bool, tuple[str, ...]]:
    """Validate an AttnReadSet against active state.

    Setting ``include_neighbor_memories=False`` reproduces the old Phase 5-9
    endpoint-only validator so we can demonstrate real stale publications on TGN-A.
    """
    causes: list[str] = []
    if active_model_id != read_set.model_id:
        return False, ("config",)
    for nid, tok in read_set.node_tokens.items():
        if _sha_mem_ts(active_memories[nid], active_timestamps[nid]) != tok:
            causes.append("memory")
            break
    for nid, tok in read_set.nbr_tokens.items():
        if _sha_nbrs(active_neighbors.get(nid, [])) != tok:
            causes.append("neighborhood")
            break
    if include_neighbor_memories:
        for knid, tok in read_set.nbr_mem_tokens.items():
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(torch.cat([self_mem, self_tenc], dim=-1)).unsqueeze(1)  # (1, 1, attn_dim)
        if nbr_mems.shape[0] == 0:
            zero_ctx = torch.zeros(1, self.attn_dim, dtype=self_mem.dtype, device=self_mem.device)
            emb = self.out_ff(torch.cat([zero_ctx, self_mem], dim=-1))
            return emb, torch.zeros(0, dtype=self_mem.dtype, device=self_mem.device)
        kv_in = torch.cat([nbr_mems, nbr_tencs, nbr_feats], dim=-1)
        kv = self.kv_proj(kv_in).unsqueeze(0)  # (1, K, attn_dim)
        attn_out, attn_w = self.mha(q, kv, kv, need_weights=True, average_attn_weights=True)
        ctx = self.out_norm(attn_out.squeeze(1) + q.squeeze(1))
        emb = self.out_ff(torch.cat([ctx, self_mem], dim=-1))
        return emb, attn_w.squeeze(0).squeeze(0)  # (1, attn_dim), (K,)


class ProperTGNModule(nn.Module):
    """TGN-A: raw feature projection + GRU memory + multi-head temporal attention over neighbor memories."""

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
        self.attn = TemporalGraphAttention(
            memory_dim=memory_dim,
            proj_feat_dim=proj_feat_dim,
            time_dim=time_dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            dropout=dropout,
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_tenc = self.time_enc(torch.log1p(torch.clamp(src_dt, min=0.0)))
        d_tenc = self.time_enc(torch.log1p(torch.clamp(dst_dt, min=0.0)))
        s_ntenc = self.time_enc(torch.log1p(torch.clamp(src_nbr_dts, min=0.0))) if src_nbr_dts.shape[0] > 0 else torch.zeros(0, self.time_dim)
        d_ntenc = self.time_enc(torch.log1p(torch.clamp(dst_nbr_dts, min=0.0))) if dst_nbr_dts.shape[0] > 0 else torch.zeros(0, self.time_dim)
        s_pf = self.project_feat(src_nbr_feats) if src_nbr_feats.shape[0] > 0 else torch.zeros(0, self.proj_feat_dim)
        d_pf = self.project_feat(dst_nbr_feats) if dst_nbr_feats.shape[0] > 0 else torch.zeros(0, self.proj_feat_dim)

        z_src, w_src = self.attn(src_mem, s_tenc, src_nbr_mems, s_ntenc, s_pf)
        z_dst, w_dst = self.attn(dst_mem, d_tenc, dst_nbr_mems, d_ntenc, d_pf)
        if query_edge_feat is None:
            qf = torch.zeros(1, self.proj_feat_dim, dtype=src_mem.dtype)
        else:
            qf = self.project_feat(query_edge_feat)
        dot = (z_src * z_dst).sum(dim=-1, keepdim=True)
        logit = self.scorer(torch.cat([z_src, z_dst, src_mem, dst_mem, qf, dot], dim=-1)).squeeze(-1)
        return logit, w_src, w_dst


class ProperFrozenTGNKernel:
    """Frozen TGN-A kernel with neighbor-memory attention and extended read-set capture."""

    def __init__(self, module: ProperTGNModule, *, model_id: str) -> None:
        self.module = module
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad = False
        self.model_id = model_id
        self.memory_dim = module.memory_dim
        self.feature_dim = module.raw_feature_dim
        self._dir_src = torch.tensor([[1.0]], dtype=torch.float32)
        self._dir_dst = torch.tensor([[-1.0]], dtype=torch.float32)

    def _fit_raw_feat(self, features: np.ndarray) -> torch.Tensor:
        t = _to_writable_f32_tensor(features.reshape(-1))
        if t.shape[0] == self.feature_dim:
            return t.unsqueeze(0)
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
        for e in s_nbrs:
            nbr_mem_tokens[e.neighbor_id] = _sha_mem_ts(all_memories[e.neighbor_id], all_timestamps[e.neighbor_id])
        for e in d_nbrs:
            nbr_mem_tokens[e.neighbor_id] = _sha_mem_ts(all_memories[e.neighbor_id], all_timestamps[e.neighbor_id])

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
        """Fallback single-pair signature for compatibility with ErasureService (zero neighbor mems)."""
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(src_state.memory).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(dst_state.memory).unsqueeze(0)
            s_dt = torch.tensor([[max(0.0, query_timestamp - src_state.last_timestamp)]], dtype=torch.float32)
            d_dt = torch.tensor([[max(0.0, query_timestamp - dst_state.last_timestamp)]], dtype=torch.float32)
            z_m = torch.zeros(0, self.memory_dim, dtype=torch.float32)
            z_dt = torch.zeros(0, 1, dtype=torch.float32)
            z_f = torch.zeros(0, self.feature_dim, dtype=torch.float32)
            logit, _, _ = self.module.score_pair(s_mem, d_mem, s_dt, d_dt, z_m, z_dt, z_f, z_m, z_dt, z_f)
            return float(torch.sigmoid(logit).item())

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
        )
        mod.load_state_dict(p["state_dict"])
        return cls(mod, model_id=str(p["model_id"]))


@dataclass
class FullFeatureDataset:
    name: str
    num_nodes: int
    raw_feature_dim: int
    train_events: list[Event]
    val_events: list[Event]
    prefix_events: list[Event]
    post_events: list[Event]


def load_full_feature_dataset(
    name: str,
    *,
    data_dir: str | Path = "data",
    max_events: int = 600,
    train_frac: float = 0.35,
    val_frac: float = 0.15,
) -> FullFeatureDataset:
    """Load JODIE CSV preserving ALL native edge features (172 for Wikipedia, 4 for MOOC)."""
    path = Path(data_dir) / f"{name}.csv"
    raw_events: list[Event] = []
    node_map: dict[tuple[str, int], int] = {}

    def _nid(role: str, raw_id: int) -> int:
        k = (role, raw_id)
        if k not in node_map:
            node_map[k] = len(node_map)
        return node_map[k]

    raw_fdim = 0
    with path.open("r", encoding="utf-8") as fh:
        fh.readline()  # skip header
        for idx, line in enumerate(fh):
            if idx >= max_events:
                break
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            u = _nid("u", int(parts[0]))
            i = _nid("i", int(parts[1]))
            ts = float(parts[2])
            feats = np.asarray([float(x) for x in parts[4:]], dtype=np.float32)
            raw_fdim = max(raw_fdim, feats.shape[0])
            raw_events.append((ts, f"{name}-{idx:07d}", u, i, feats))

    canon = canonicalize_events(raw_events).events
    n = len(canon)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_prefix = n_train + n_val

    prefix: list[Event] = []
    for k, e in enumerate(canon[:n_prefix]):
        prefix.append(Event(position=-(n_prefix - k - 1), event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features))
    post: list[Event] = []
    for k, e in enumerate(canon[n_prefix:], start=1):
        post.append(Event(position=k, event_id=e.event_id, timestamp=e.timestamp, source=e.source, destination=e.destination, features=e.features))

    return FullFeatureDataset(
        name=name,
        num_nodes=len(node_map),
        raw_feature_dim=raw_fdim,
        train_events=prefix[:n_train],
        val_events=prefix[n_train:],
        prefix_events=prefix,
        post_events=post,
    )


def _eval_val_ap(
    module: ProperTGNModule,
    num_nodes: int,
    train_events: list[Event],
    val_events: list[Event],
    top_k: int,
    seed: int,
) -> float:
    module.eval()
    rng = np.random.default_rng(seed + 999)
    mem = torch.zeros(num_nodes, module.memory_dim, dtype=torch.float32)
    last_ts = [0.0] * num_nodes
    nbrs: list[list[NeighborEntry]] = [[] for _ in range(num_nodes)]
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

    with torch.no_grad():
        for ev in train_events:
            _step_mem(ev)
        yt, ys = [], []
        for ev in val_events:
            neg = int(rng.integers(0, num_nodes))
            if neg == ev.destination:
                neg = (neg + 1) % num_nodes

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

            yt.extend([1, 0])
            ys.extend([_sc(ev.source, ev.destination), _sc(ev.source, neg)])
            _step_mem(ev)
    return average_precision_score_simple(yt, ys)


def train_proper_tgn(
    ds: FullFeatureDataset,
    *,
    epochs: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    memory_dim: int = 32,
    proj_feat_dim: int = 32,
    attn_dim: int = 32,
    num_heads: int = 4,
    top_k: int = 5,
    tbptt_window: int = 16,
    seed: int = 17,
) -> tuple[ProperFrozenTGNKernel, list[dict[str, float]]]:
    configure_deterministic_cpu(seed=seed, num_threads=1)
    module = ProperTGNModule(
        raw_feature_dim=ds.raw_feature_dim,
        proj_feat_dim=proj_feat_dim,
        memory_dim=memory_dim,
        time_dim=16,
        msg_dim=memory_dim,
        attn_dim=attn_dim,
        hidden_dim=64,
        num_heads=num_heads,
        dropout=dropout,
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
            neg = int(rng.integers(0, ds.num_nodes))
            if neg == ev.destination:
                neg = (neg + 1) % ds.num_nodes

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

        val_ap = _eval_val_ap(module, ds.num_nodes, ds.train_events, ds.val_events, top_k, seed)
        history.append({"epoch": float(ep), "train_loss": ep_loss / max(1, len(ds.train_events)), "val_ap": float(val_ap)})
        if val_ap > best_ap:
            best_ap = val_ap
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}

    if best_state is not None:
        module.load_state_dict(best_state)
    mid = f"tgn-attn-{ds.name}-f{ds.raw_feature_dim}-m{memory_dim}-h{num_heads}-s{seed}"
    return ProperFrozenTGNKernel(module, model_id=mid), history
