"""True multi-hop (L=1 and L=2) Rossi et al. (2020) Temporal Graph Attention TGN.

Implements actual recursive L-layer multi-head temporal graph attention over neighbor
representations (NOT merely a causal-taint estimate):
- Layer 0: node memory M_u (and timestamp last_ts[u]).
- Layer l >= 1: attends over top-k recent causal neighbors k of u using
  (z_k^{(l-1)}, TimeEncoder(dt_k), proj(e_uk)) with PyTorch nn.MultiheadAttention.

Tracks an exact hierarchical read set (``MultiHopAttnReadSet``):
- Hop 0: endpoint memory+timestamp tokens (src, dst).
- Hop l (1 <= l <= L):
  * ``hop_nbr_tokens[l]``: ordered top-k neighborhood topology tokens read at layer l
    (for l=1: neighborhoods of src and dst; for l=2: neighborhoods of each 1-hop neighbor k).
  * ``hop_mem_tokens[l]``: memory+timestamp tokens of every neighbor node whose layer-0
    memory was read at hop l (for l=1: 1-hop neighbors k; for l=2: 2-hop neighbors j).

Validation semantics:
- Default exact mode: ``max_validated_hop=None`` (all 0..L hops) and ``attn_tau=1.0``.
- Explicit ablation/approximate modes (never silent default):
  * ``max_validated_hop=0``: endpoint-only validation (misses both 1-hop and 2-hop memory leaks).
  * ``max_validated_hop=1``: 1-hop AttnReadSet validation (catches L=1 leaks, MISSES L=2 leaks!).
  * ``attn_tau < 1.0``: opt-in approximate top-mass validation on hop-1 neighbor weights.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from erasure.tgn import (
    TimeEncoder,
    _to_writable_f32_tensor,
    average_precision_score_simple,
    build_positive_dsts_by_src_ts,
    configure_deterministic_cpu,
    sample_bipartite_negative,
    sample_historical_negative,
)
from erasure.tgn_attn import (
    FullFeatureDataset,
    TemporalGraphAttention,
    _select_tau_neighbors,
    _sha_bytes,
    _sha_mem_ts,
    _sha_nbrs,
)
from erasure.types import Event, NeighborEntry, NodeState


@dataclass(frozen=True)
class MultiHopAttnReadSet:
    """Exact hierarchical L-hop read set captured during one query evaluation."""

    model_id: str
    head_position: int
    epoch: int
    num_layers: int
    endpoint_tokens: dict[int, str]
    hop_nbr_tokens: dict[int, dict[int, str]]
    hop_mem_tokens: dict[int, dict[int, str]]
    hop1_mem_weights: tuple[tuple[int, float], ...] = field(default_factory=tuple)
    attn_weight_digest: str = ""
    query_feat_digest: str = "none"
    config_hash: str = ""

    def total_tokens(self) -> int:
        return (
            len(self.endpoint_tokens)
            + sum(len(d) for d in self.hop_nbr_tokens.values())
            + sum(len(d) for d in self.hop_mem_tokens.values())
        )

    def unique_nodes_read(self) -> set[int]:
        out: set[int] = set(self.endpoint_tokens.keys())
        for d in self.hop_mem_tokens.values():
            out.update(d.keys())
        for d in self.hop_nbr_tokens.values():
            out.update(d.keys())
        return out

    def approx_token_bytes(self) -> int:
        # 24-hex-char SHA token (~12 raw bytes) + 4B node ID + 1B hop tag per entry
        return self.total_tokens() * 29


def validate_multihop_read_set(
    *,
    active_model_id: str,
    active_memories: list[np.ndarray],
    active_timestamps: list[float],
    active_neighbors: dict[int, list[NeighborEntry]],
    read_set: MultiHopAttnReadSet,
    top_k: int | None = None,
    max_validated_hop: int | None = None,
    attn_tau: float = 1.0,
    config_hash: str = "",
    expected_query_feat_digest: str | None = None,
    required_endpoints: tuple[int, ...] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Validate a MultiHopAttnReadSet against active serving state.

    Exactness contract: ``max_validated_hop=None`` and ``attn_tau=1.0`` (defaults)
    validate EVERY endpoint, topology, and neighbor memory token across hops 0..L.
    Passing ``max_validated_hop=0`` or ``1`` or ``attn_tau<1.0`` is an explicit
    ablation/approximate check and MUST NOT be used silently as an exact policy.

    ``expected_query_feat_digest``: when the caller knows the exact query edge
    feature vector used to produce the score, pass its ``_sha_bytes`` digest.
    When omitted, any non-``"none"`` digest in the read set fails closed with
    ``("config",)`` because the validator cannot confirm the query input.

    ``required_endpoints``: when provided (e.g. the query's source/destination),
    every listed node must appear in ``read_set.endpoint_tokens``; otherwise the
    read set is incomplete and fails closed with ``("memory",)``.
    """
    if active_model_id != read_set.model_id:
        return False, ("config",)
    if read_set.config_hash and config_hash and read_set.config_hash != config_hash:
        return False, ("config",)
    if expected_query_feat_digest is not None:
        if read_set.query_feat_digest != expected_query_feat_digest:
            return False, ("config",)
    elif read_set.query_feat_digest not in ("none", ""):
        return False, ("config",)
    if not read_set.endpoint_tokens:
        return False, ("memory",)
    if required_endpoints is not None and any(
        int(ep) not in read_set.endpoint_tokens for ep in required_endpoints
    ):
        return False, ("memory",)

    eff_max_hop = read_set.num_layers if max_validated_hop is None else int(max_validated_hop)
    causes: list[str] = []

    # Hop 0: endpoint memories
    for nid, tok in read_set.endpoint_tokens.items():
        if _sha_mem_ts(active_memories[nid], active_timestamps[nid]) != tok:
            causes.append("memory")
            break

    # Hop 1 topology (always checked for endpoint-only & higher validators)
    nbr_limit_hop = max(1, eff_max_hop)
    for hop in range(1, nbr_limit_hop + 1):
        nbr_map = read_set.hop_nbr_tokens.get(hop, {})
        for nid, tok in nbr_map.items():
            cur_nbrs = active_neighbors.get(nid, [])
            if top_k is not None:
                cur_nbrs = cur_nbrs[:top_k]
            if _sha_nbrs(cur_nbrs) != tok:
                label = "neighborhood" if hop == 1 else f"hop{hop}_neighborhood"
                if label not in causes:
                    causes.append(label)
                break

    # Neighbor memories for hops 1..eff_max_hop
    for hop in range(1, eff_max_hop + 1):
        mem_map = read_set.hop_mem_tokens.get(hop, {})
        if not mem_map:
            continue
        if hop == 1 and attn_tau < 1.0 and read_set.hop1_mem_weights:
            checked = _select_tau_neighbors(read_set.hop1_mem_weights, attn_tau)
            items = [(k, mem_map[k]) for k in checked if k in mem_map]
        else:
            items = list(mem_map.items())
        for knid, tok in items:
            if _sha_mem_ts(active_memories[knid], active_timestamps[knid]) != tok:
                label = "neighbor_memory" if hop == 1 else f"hop{hop}_neighbor_memory"
                if label not in causes:
                    causes.append(label)
                break

    return len(causes) == 0, tuple(causes)


class MultiHopTGNModule(nn.Module):
    """True L-layer (L=1 or L=2) recursive temporal graph attention TGN."""

    def __init__(
        self,
        *,
        raw_feature_dim: int = 4,
        proj_feat_dim: int = 16,
        memory_dim: int = 16,
        time_dim: int = 8,
        msg_dim: int = 16,
        attn_dim: int = 16,
        hidden_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers not in (1, 2):
            raise ValueError(f"num_layers must be 1 or 2, got {num_layers}")
        self.raw_feature_dim = raw_feature_dim
        self.proj_feat_dim = proj_feat_dim
        self.memory_dim = memory_dim
        self.time_dim = time_dim
        self.msg_dim = msg_dim
        self.attn_dim = attn_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_p = dropout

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
        # Layer 1 attends over layer-0 raw memories (dim=memory_dim).
        # Layer 2 attends over layer-1 embeddings (dim=attn_dim), projected through memory_dim slot.
        self.attn_layers = nn.ModuleList([
            TemporalGraphAttention(
                memory_dim=memory_dim if layer_idx == 0 else attn_dim,
                proj_feat_dim=proj_feat_dim,
                time_dim=time_dim,
                attn_dim=attn_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            for layer_idx in range(num_layers)
        ])
        # Bridge self_mem (memory_dim) into attn_dim for layer 2 query input
        self.mem_to_attn = nn.Linear(memory_dim, attn_dim) if num_layers > 1 else nn.Identity()

        score_in = attn_dim * 2 + memory_dim * 2 + proj_feat_dim + 1
        self.scorer = nn.Sequential(
            nn.Linear(score_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def project_feat(self, raw_feat: torch.Tensor) -> torch.Tensor:
        if raw_feat.shape[-1] < self.raw_feature_dim:
            pad = torch.zeros(
                *raw_feat.shape[:-1], self.raw_feature_dim - raw_feat.shape[-1],
                dtype=raw_feat.dtype, device=raw_feat.device,
            )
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

    def embed_node(
        self,
        node_id: int,
        query_ts: float,
        mem_getter: Any,
        ts_getter: Any,
        nbr_getter: Any,
        *,
        depth: int,
        top_k: int,
        recorder: dict[str, Any] | None = None,
        memo: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_per_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recursively compute L-layer temporal attention embedding for node_id at query_ts.

        ``memo`` is strictly scoped to a single query call (never shared across queries/epochs).
        ``recorder`` logs exact per-hop neighbor-topology and memory reads.
        """
        if memo is not None and (node_id, depth) in memo and not return_per_head:
            return memo[(node_id, depth)]

        raw_mem = mem_getter(node_id)
        if raw_mem.ndim == 1:
            raw_mem = raw_mem.unsqueeze(0)
        if depth == 0:
            return raw_mem, torch.zeros(0, dtype=raw_mem.dtype)

        hop = self.num_layers - depth + 1  # top layer (depth=L) is hop 1; depth=1 (when L=2) is hop 2
        nl = nbr_getter(node_id)[:top_k]
        if recorder is not None:
            recorder["hop_nbrs"].setdefault(hop, {})[node_id] = nl

        node_dt = torch.tensor([[max(0.0, query_ts - float(ts_getter(node_id)))]], dtype=torch.float32)
        node_tenc = self.time_enc(torch.log1p(node_dt))
        self_in = raw_mem if depth == 1 else self.mem_to_attn(raw_mem)

        if not nl:
            zero_ctx = torch.zeros(1, self.attn_dim, dtype=raw_mem.dtype)
            layer = self.attn_layers[depth - 1]
            emb = layer.out_ff(torch.cat([zero_ctx, self_in], dim=-1))
            empty_w = torch.zeros(self.num_heads, 0) if return_per_head else torch.zeros(0)
            if memo is not None and not return_per_head:
                memo[(node_id, depth)] = (emb, empty_w)
            return emb, empty_w

        nbr_embs: list[torch.Tensor] = []
        nbr_dts_list: list[float] = []
        nbr_feats_list: list[torch.Tensor] = []
        for e in nl:
            if depth == 1:
                # Base attention layer reads raw neighbor memory M_k directly!
                nm = mem_getter(e.neighbor_id)
                if nm.ndim == 1:
                    nm = nm.unsqueeze(0)
                if recorder is not None:
                    recorder["hop_mems"].setdefault(hop, set()).add(int(e.neighbor_id))
                nbr_embs.append(nm)
            else:
                # Higher attention layer recursively embeds neighbor k at depth - 1!
                if recorder is not None:
                    # Also record k's own memory because layer (depth-1) uses self_mem = M_k!
                    recorder["hop_mems"].setdefault(hop, set()).add(int(e.neighbor_id))
                zk, _ = self.embed_node(
                    e.neighbor_id, query_ts, mem_getter, ts_getter, nbr_getter,
                    depth=depth - 1, top_k=top_k, recorder=recorder, memo=memo,
                )
                nbr_embs.append(zk)
            nbr_dts_list.append(max(0.0, query_ts - float(e.timestamp)))
            nbr_feats_list.append(_to_writable_f32_tensor(e.features).unsqueeze(0))

        nbr_mems_t = torch.cat(nbr_embs, dim=0)
        nbr_dts_t = torch.tensor([[dt] for dt in nbr_dts_list], dtype=torch.float32)
        nbr_tencs = self.time_enc(torch.log1p(nbr_dts_t))
        nbr_feats_t = self.project_feat(torch.cat(nbr_feats_list, dim=0))

        layer = self.attn_layers[depth - 1]
        emb, attn_w = layer(self_in, node_tenc, nbr_mems_t, nbr_tencs, nbr_feats_t, return_per_head=return_per_head)
        if memo is not None and not return_per_head:
            memo[(node_id, depth)] = (emb, attn_w)
        return emb, attn_w

    def score_pair_multihop(
        self,
        src_id: int,
        dst_id: int,
        query_ts: float,
        mem_getter: Any,
        ts_getter: Any,
        nbr_getter: Any,
        *,
        top_k: int,
        query_edge_feat: torch.Tensor | None = None,
        recorder: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memo: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        z_src, w_src = self.embed_node(
            src_id, query_ts, mem_getter, ts_getter, nbr_getter,
            depth=self.num_layers, top_k=top_k, recorder=recorder, memo=memo,
        )
        z_dst, w_dst = self.embed_node(
            dst_id, query_ts, mem_getter, ts_getter, nbr_getter,
            depth=self.num_layers, top_k=top_k, recorder=recorder, memo=memo,
        )
        s_mem = mem_getter(src_id)
        d_mem = mem_getter(dst_id)
        if s_mem.ndim == 1:
            s_mem = s_mem.unsqueeze(0)
        if d_mem.ndim == 1:
            d_mem = d_mem.unsqueeze(0)
        qf = (
            torch.zeros(1, self.proj_feat_dim, dtype=s_mem.dtype)
            if query_edge_feat is None
            else self.project_feat(query_edge_feat)
        )
        dot = (z_src * z_dst).sum(dim=-1, keepdim=True)
        logit = self.scorer(torch.cat([z_src, z_dst, s_mem, d_mem, qf, dot], dim=-1)).squeeze(-1)
        return logit, w_src, w_dst


class MultiHopFrozenTGNKernel:
    """Frozen L-layer TGN-A kernel with exact hierarchical read-set capture."""

    def __init__(
        self,
        module: MultiHopTGNModule,
        *,
        model_id: str,
        strict_feature_dim: bool = False,
    ) -> None:
        self.module = module
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad = False
        self.model_id = model_id
        self.memory_dim = module.memory_dim
        self.feature_dim = module.raw_feature_dim
        self.num_layers = module.num_layers
        self.strict_feature_dim = bool(strict_feature_dim)
        self._dir_src = torch.tensor([[1.0]], dtype=torch.float32)
        self._dir_dst = torch.tensor([[-1.0]], dtype=torch.float32)

    def _fit_raw_feat(self, features: np.ndarray) -> torch.Tensor:
        t = _to_writable_f32_tensor(features.reshape(-1))
        if t.shape[0] == self.feature_dim:
            return t.unsqueeze(0)
        if self.strict_feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {int(t.shape[0])}")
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

    def score_with_multihop_attn(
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
    ) -> tuple[float, np.ndarray, np.ndarray, MultiHopAttnReadSet]:
        recorder: dict[str, Any] = {"hop_nbrs": {}, "hop_mems": {}}
        with torch.no_grad():
            qf = self._fit_raw_feat(query_edge_feat) if query_edge_feat is not None else None
            logit, w_s, w_d = self.module.score_pair_multihop(
                src_id, dst_id, float(query_timestamp),
                mem_getter=lambda nid: _to_writable_f32_tensor(all_memories[nid]),
                ts_getter=lambda nid: float(all_timestamps[nid]),
                nbr_getter=lambda nid: all_neighbors.get(nid, []),
                top_k=top_k,
                query_edge_feat=qf,
                recorder=recorder,
            )
            sc = float(torch.sigmoid(logit).item())
            ws_np = w_s.detach().cpu().numpy().astype(np.float32)
            wd_np = w_d.detach().cpu().numpy().astype(np.float32)

        endpoint_tokens = {
            src_id: _sha_mem_ts(all_memories[src_id], all_timestamps[src_id]),
            dst_id: _sha_mem_ts(all_memories[dst_id], all_timestamps[dst_id]),
        }
        hop_nbr_tokens: dict[int, dict[int, str]] = {}
        for hop, nmap in recorder["hop_nbrs"].items():
            hop_nbr_tokens[int(hop)] = {int(nid): _sha_nbrs(nl) for nid, nl in nmap.items()}
        hop_mem_tokens: dict[int, dict[int, str]] = {}
        for hop, nset in recorder["hop_mems"].items():
            hop_mem_tokens[int(hop)] = {
                int(nid): _sha_mem_ts(all_memories[nid], all_timestamps[nid])
                for nid in sorted(nset)
            }

        hop1_w: list[tuple[int, float]] = []
        s_nbrs = recorder["hop_nbrs"].get(1, {}).get(src_id, [])
        d_nbrs = recorder["hop_nbrs"].get(1, {}).get(dst_id, [])
        for i, e in enumerate(s_nbrs):
            if i < len(ws_np):
                hop1_w.append((int(e.neighbor_id), float(ws_np[i])))
        for i, e in enumerate(d_nbrs):
            if i < len(wd_np):
                hop1_w.append((int(e.neighbor_id), float(wd_np[i])))

        ah = hashlib.sha256()
        ah.update(ws_np.tobytes())
        ah.update(wd_np.tobytes())

        rs = MultiHopAttnReadSet(
            model_id=self.model_id,
            head_position=int(head_position),
            epoch=int(epoch),
            num_layers=self.num_layers,
            endpoint_tokens=endpoint_tokens,
            hop_nbr_tokens=hop_nbr_tokens,
            hop_mem_tokens=hop_mem_tokens,
            hop1_mem_weights=tuple(hop1_w),
            attn_weight_digest=ah.hexdigest()[:24],
            query_feat_digest=_sha_bytes(query_edge_feat),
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
        raise NotImplementedError(
            "MultiHopFrozenTGNKernel requires full multi-hop neighbor-memory access; "
            "call score_with_multihop_attn(...) or use ConcurrentErasureService."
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
                "num_layers": self.module.num_layers,
                "dropout": self.module.dropout_p,
                "state_dict": self.module.state_dict(),
            },
            buf,
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> MultiHopFrozenTGNKernel:
        p = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        mod = MultiHopTGNModule(
            raw_feature_dim=int(p["raw_feature_dim"]),
            proj_feat_dim=int(p["proj_feat_dim"]),
            memory_dim=int(p["memory_dim"]),
            time_dim=int(p["time_dim"]),
            msg_dim=int(p["msg_dim"]),
            attn_dim=int(p["attn_dim"]),
            hidden_dim=int(p["hidden_dim"]),
            num_heads=int(p["num_heads"]),
            num_layers=int(p["num_layers"]),
            dropout=float(p["dropout"]),
        )
        mod.load_state_dict(p["state_dict"])
        return cls(mod, model_id=str(p["model_id"]))

    def save(self, path: str | Path) -> None:
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.state_bytes())

    @classmethod
    def load(cls, path: str | Path) -> MultiHopFrozenTGNKernel:
        from pathlib import Path

        return cls.from_bytes(Path(path).read_bytes())


def _eval_multihop_val_ap(
    module: MultiHopTGNModule,
    num_nodes: int,
    train_events: list[Event],
    val_events: list[Event],
    top_k: int,
    seed: int,
    dest_node_ids: tuple[int, ...] = (),
) -> dict[str, float]:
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

    def _step(ev: Event) -> None:
        sm = mem[ev.source : ev.source + 1]
        dm = mem[ev.destination : ev.destination + 1]
        dts = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.source])]], dtype=torch.float32)
        dtd = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.destination])]], dtype=torch.float32)
        ef = _to_writable_f32_tensor(ev.features).unsqueeze(0)
        mem[ev.source : ev.source + 1] = module.compute_endpoint_update(sm, dm, dts, ef, dir_s)
        mem[ev.destination : ev.destination + 1] = module.compute_endpoint_update(dm, sm, dtd, ef, dir_d)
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
            _step(ev)
        seen_dests = sorted(seen_dests_set)
        yt_r, ys_r, yt_h, ys_h = [], [], [], []
        for ev in val_events:
            pos_at_t = pos_by_src_ts.get((ev.source, ev.timestamp))
            neg_r = sample_bipartite_negative(rng_rand, ev.source, ev.destination, neg_pool, pos_at_t)
            neg_h, _ = sample_historical_negative(
                rng_hist, ev.source, ev.destination, user_hist.get(ev.source, set()), seen_dests, neg_pool, pos_at_t
            )
            pos_l, _, _ = module.score_pair_multihop(
                ev.source, ev.destination, ev.timestamp,
                mem_getter=lambda nid: mem[nid], ts_getter=lambda nid: last_ts[nid],
                nbr_getter=lambda nid: nbrs[nid], top_k=top_k,
            )
            nr_l, _, _ = module.score_pair_multihop(
                ev.source, neg_r, ev.timestamp,
                mem_getter=lambda nid: mem[nid], ts_getter=lambda nid: last_ts[nid],
                nbr_getter=lambda nid: nbrs[nid], top_k=top_k,
            )
            nh_l, _, _ = module.score_pair_multihop(
                ev.source, neg_h, ev.timestamp,
                mem_getter=lambda nid: mem[nid], ts_getter=lambda nid: last_ts[nid],
                nbr_getter=lambda nid: nbrs[nid], top_k=top_k,
            )
            ps = float(torch.sigmoid(pos_l).item())
            yt_r.extend([1, 0])
            ys_r.extend([ps, float(torch.sigmoid(nr_l).item())])
            yt_h.extend([1, 0])
            ys_h.extend([ps, float(torch.sigmoid(nh_l).item())])
            _step(ev)
            if ev.destination not in seen_dests_set:
                seen_dests_set.add(ev.destination)
                seen_dests.append(ev.destination)
    return {
        "val_ap": average_precision_score_simple(yt_r, ys_r),
        "val_ap_hist": average_precision_score_simple(yt_h, ys_h),
    }


def train_multihop_tgn(
    ds: FullFeatureDataset,
    *,
    num_layers: int = 2,
    epochs: int = 6,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    memory_dim: int = 16,
    proj_feat_dim: int = 16,
    time_dim: int = 8,
    attn_dim: int = 16,
    hidden_dim: int = 32,
    num_heads: int = 4,
    top_k: int = 4,
    tbptt_window: int = 32,
    seed: int = 17,
) -> tuple[MultiHopFrozenTGNKernel, list[dict[str, float]]]:
    """Deterministically train an L=1 or L=2 MultiHopTGNModule with strict bipartite negatives."""
    configure_deterministic_cpu(seed=seed, num_threads=1)
    neg_pool = ds.dest_node_ids if (ds.is_bipartite and ds.dest_node_ids) else tuple(range(ds.num_nodes))
    pos_by_src_ts = build_positive_dsts_by_src_ts(ds.train_events)
    module = MultiHopTGNModule(
        raw_feature_dim=ds.raw_feature_dim,
        proj_feat_dim=proj_feat_dim,
        memory_dim=memory_dim,
        time_dim=time_dim,
        msg_dim=memory_dim,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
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
            neg = sample_bipartite_negative(
                rng, ev.source, ev.destination, neg_pool, pos_by_src_ts.get((ev.source, ev.timestamp))
            )
            pos_l, _, _ = module.score_pair_multihop(
                ev.source, ev.destination, ev.timestamp,
                mem_getter=lambda nid: mem[nid], ts_getter=lambda nid: last_ts[nid],
                nbr_getter=lambda nid: nbrs[nid], top_k=top_k,
            )
            neg_l, _, _ = module.score_pair_multihop(
                ev.source, neg, ev.timestamp,
                mem_getter=lambda nid: mem[nid], ts_getter=lambda nid: last_ts[nid],
                nbr_getter=lambda nid: nbrs[nid], top_k=top_k,
            )
            loss = loss_fn(pos_l, torch.ones_like(pos_l)) + loss_fn(neg_l, torch.zeros_like(neg_l))
            acc_loss = acc_loss + loss
            ep_loss += float(loss.item())
            steps += 1

            sm = mem[ev.source : ev.source + 1]
            dm = mem[ev.destination : ev.destination + 1]
            s_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.source])]], dtype=torch.float32)
            d_dt = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.destination])]], dtype=torch.float32)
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

        m = _eval_multihop_val_ap(module, ds.num_nodes, ds.train_events, ds.val_events, top_k, seed, neg_pool)
        history.append({
            "epoch": float(ep),
            "train_loss": ep_loss / max(1, len(ds.train_events)),
            "val_ap": float(m["val_ap"]),
            "val_ap_hist": float(m["val_ap_hist"]),
        })
        if m["val_ap"] > best_ap:
            best_ap = m["val_ap"]
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}

    if best_state is not None:
        module.load_state_dict(best_state)
    mid = f"tgn-mhL{num_layers}-{ds.name}-f{ds.raw_feature_dim}-p{proj_feat_dim}-m{memory_dim}-h{num_heads}-k{top_k}-s{seed}"
    return MultiHopFrozenTGNKernel(module, model_id=mid), history
