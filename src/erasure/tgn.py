"""Deterministic CPU TGN-style model, training/freezing adapter, and dataset loaders.

Keep the serving transition explicit and single-event so exact dependency tracking holds:
- Each event (u, v, t, x) reads only pre-event memories & timestamps of u and v.
- Both endpoint updates are computed from those pre-event states and applied together.
- Top-k retained temporal neighbors are read ONLY by the link scorer.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from erasure.events import build_neighbors_from_events, canonicalize_events
from erasure.types import Event, NeighborEntry, NodeState, Probe

_INTEROP_CONFIGURED = False


def _to_writable_f32_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert an array to float32 tensor without triggering non-writable warnings.

    Read-only source arrays are copied into a throwaway writable buffer so the
    caller's immutable array remains write=False.
    """
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not out.flags.writeable:
        out = out.copy()
    return torch.from_numpy(out)


def configure_deterministic_cpu(seed: int = 17, num_threads: int = 1) -> None:
    """Configure deterministic single-thread CPU PyTorch execution."""
    global _INTEROP_CONFIGURED
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    if not _INTEROP_CONFIGURED:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        _INTEROP_CONFIGURED = True
    torch.use_deterministic_algorithms(True)


class DatasetUnavailableError(RuntimeError):
    """Raised when a real external dataset (Wikipedia/MOOC via PyG or CSV) is unavailable."""


class TimeEncoder(nn.Module):
    """Harmonic time encoding (BoC / TGN style)."""

    def __init__(self, time_dim: int) -> None:
        super().__init__()
        self.time_dim = time_dim
        init_w = torch.from_numpy(
            (1.0 / (10.0 ** np.linspace(0, 4, time_dim, dtype=np.float32))).reshape(1, -1)
        )
        self.w = nn.Parameter(init_w)
        self.b = nn.Parameter(torch.zeros(1, time_dim, dtype=torch.float32))

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        # dt shape: (..., 1)
        return torch.cos(dt * self.w + self.b)


class TGNModule(nn.Module):
    """Compact TGN-style message function, GRU memory updater, and neighbor-aware link scorer."""

    def __init__(
        self,
        memory_dim: int = 16,
        feature_dim: int = 8,
        time_dim: int = 8,
        msg_dim: int = 16,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.memory_dim = memory_dim
        self.feature_dim = feature_dim
        self.time_dim = time_dim
        self.msg_dim = msg_dim
        self.hidden_dim = hidden_dim

        self.time_enc = TimeEncoder(time_dim)
        # Separate direction indicator avoids swapping ambiguities while sharing weights.
        msg_in = memory_dim * 2 + time_dim + feature_dim + 1
        self.msg_mlp = nn.Sequential(
            nn.Linear(msg_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, msg_dim),
        )
        self.gru = nn.GRUCell(msg_dim, memory_dim)

        # Link scorer reads memories + aggregated top-k neighbor features + query time encoding
        nbr_dim = feature_dim + 2  # mean weighted edge feat + log(1+count) + mean recency
        score_in = memory_dim * 2 + nbr_dim * 2 + time_dim + 1
        self.scorer = nn.Sequential(
            nn.Linear(score_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def compute_endpoint_update(
        self,
        self_mem: torch.Tensor,
        other_mem: torch.Tensor,
        dt: torch.Tensor,
        edge_feat: torch.Tensor,
        direction: torch.Tensor,
    ) -> torch.Tensor:
        t_feat = self.time_enc(torch.log1p(torch.clamp(dt, min=0.0)))
        msg_in = torch.cat([self_mem, other_mem, t_feat, edge_feat, direction], dim=-1)
        msg = self.msg_mlp(msg_in)
        return self.gru(msg, self_mem)

    def aggregate_neighbors(
        self,
        nbrs: list[NeighborEntry],
        query_timestamp: float,
    ) -> torch.Tensor:
        out = torch.zeros(self.feature_dim + 2, dtype=torch.float32)
        if not nbrs:
            return out
        weights: list[float] = []
        weighted_feat = torch.zeros(self.feature_dim, dtype=torch.float32)
        for rank, entry in enumerate(nbrs):
            dt = max(0.0, query_timestamp - entry.timestamp)
            w = 1.0 / (1.0 + 0.05 * math.log1p(dt) + 0.35 * rank)
            weights.append(w)
            ef = _to_writable_f32_tensor(entry.features)
            if ef.shape[0] < self.feature_dim:
                pad = torch.zeros(self.feature_dim - ef.shape[0], dtype=torch.float32)
                ef = torch.cat([ef, pad], dim=0)
            else:
                ef = ef[: self.feature_dim]
            weighted_feat = weighted_feat + w * ef
        w_sum = sum(weights)
        out[: self.feature_dim] = weighted_feat / max(w_sum, 1e-6)
        out[self.feature_dim] = math.log1p(len(nbrs))
        out[self.feature_dim + 1] = w_sum / len(nbrs)
        return out

    def score_logit(
        self,
        src_mem: torch.Tensor,
        dst_mem: torch.Tensor,
        src_nbr_agg: torch.Tensor,
        dst_nbr_agg: torch.Tensor,
        src_dt: torch.Tensor,
        dst_dt: torch.Tensor,
    ) -> torch.Tensor:
        mean_dt = 0.5 * (torch.clamp(src_dt, min=0.0) + torch.clamp(dst_dt, min=0.0))
        t_feat = self.time_enc(torch.log1p(mean_dt))
        dot = (src_mem * dst_mem).sum(dim=-1, keepdim=True)
        inp = torch.cat([src_mem, dst_mem, src_nbr_agg, dst_nbr_agg, t_feat, dot], dim=-1)
        return self.scorer(inp).squeeze(-1)


class FrozenTGNKernel:
    """Frozen PyTorch TGN transition kernel conforming to TransitionKernel protocol."""

    def __init__(self, module: TGNModule, *, model_id: str) -> None:
        self.module = module
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad = False
        self.model_id = model_id
        self.memory_dim = module.memory_dim
        self.feature_dim = module.feature_dim
        self._dir_src = torch.tensor([[1.0]], dtype=torch.float32)
        self._dir_dst = torch.tensor([[-1.0]], dtype=torch.float32)

    def _fit_feat(self, features: np.ndarray) -> torch.Tensor:
        arr = np.ascontiguousarray(features, dtype=np.float32).reshape(-1)
        if arr.shape[0] == self.feature_dim:
            return _to_writable_f32_tensor(arr).unsqueeze(0)
        if arr.shape[0] < self.feature_dim:
            padded = np.zeros(self.feature_dim, dtype=np.float32)
            padded[: arr.shape[0]] = arr
            return torch.from_numpy(padded).unsqueeze(0)
        return torch.from_numpy(arr[: self.feature_dim].copy()).unsqueeze(0)

    def transition(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
    ) -> tuple[NodeState, NodeState]:
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(pre_src.memory).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(pre_dst.memory).unsqueeze(0)
            e_feat = self._fit_feat(event.features)
            dt_src = torch.tensor([[max(0.0, event.timestamp - pre_src.last_timestamp)]], dtype=torch.float32)
            dt_dst = torch.tensor([[max(0.0, event.timestamp - pre_dst.last_timestamp)]], dtype=torch.float32)

            new_s = self.module.compute_endpoint_update(s_mem, d_mem, dt_src, e_feat, self._dir_src)
            new_d = self.module.compute_endpoint_update(d_mem, s_mem, dt_dst, e_feat, self._dir_dst)

            return (
                NodeState(
                    memory=new_s.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=True),
                    last_timestamp=float(event.timestamp),
                ),
                NodeState(
                    memory=new_d.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=True),
                    last_timestamp=float(event.timestamp),
                ),
            )

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        with torch.no_grad():
            s_mem = _to_writable_f32_tensor(src_state.memory).unsqueeze(0)
            d_mem = _to_writable_f32_tensor(dst_state.memory).unsqueeze(0)
            s_nbr = self.module.aggregate_neighbors(src_neighbors, query_timestamp).unsqueeze(0)
            d_nbr = self.module.aggregate_neighbors(dst_neighbors, query_timestamp).unsqueeze(0)
            dt_s = torch.tensor([[max(0.0, query_timestamp - src_state.last_timestamp)]], dtype=torch.float32)
            dt_d = torch.tensor([[max(0.0, query_timestamp - dst_state.last_timestamp)]], dtype=torch.float32)
            logit = self.module.score_logit(s_mem, d_mem, s_nbr, d_nbr, dt_s, dt_d)
            return float(torch.sigmoid(logit).item())

    def state_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save(
            {
                "model_id": self.model_id,
                "memory_dim": self.memory_dim,
                "feature_dim": self.feature_dim,
                "time_dim": self.module.time_dim,
                "msg_dim": self.module.msg_dim,
                "hidden_dim": self.module.hidden_dim,
                "state_dict": self.module.state_dict(),
            },
            buf,
        )
        return buf.getvalue()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.state_bytes())

    @classmethod
    def from_bytes(cls, raw: bytes) -> FrozenTGNKernel:
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        module = TGNModule(
            memory_dim=int(payload["memory_dim"]),
            feature_dim=int(payload["feature_dim"]),
            time_dim=int(payload["time_dim"]),
            msg_dim=int(payload["msg_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
        )
        module.load_state_dict(payload["state_dict"])
        return cls(module, model_id=str(payload["model_id"]))

    @classmethod
    def load(cls, path: str | Path) -> FrozenTGNKernel:
        return cls.from_bytes(Path(path).read_bytes())


def sample_bipartite_negative(
    rng: np.random.Generator,
    src: int,
    pos_dst: int,
    dest_pool: tuple[int, ...] | list[int],
    positive_dsts_at_t: set[int] | frozenset[int] | None = None,
) -> int:
    """Sample a negative destination strictly from the destination/item partition.

    Excludes ``src`` (no self-loops), ``pos_dst``, and any other true positive
    destination for ``src`` at the same timestamp.
    """
    forbidden = set(positive_dsts_at_t) if positive_dsts_at_t else set()
    forbidden.add(int(src))
    forbidden.add(int(pos_dst))
    n = len(dest_pool)
    if n == 0:
        raise ValueError("dest_pool must be non-empty for bipartite negative sampling")
    for _ in range(32):
        cand = int(dest_pool[int(rng.integers(0, n))])
        if cand not in forbidden:
            return cand
    eligible = [int(d) for d in dest_pool if int(d) not in forbidden]
    if not eligible:
        raise ValueError(f"No eligible negative destination for src={src} in pool of size {n}")
    return eligible[int(rng.integers(0, len(eligible)))]


def sample_historical_negative(
    rng: np.random.Generator,
    src: int,
    pos_dst: int,
    user_hist_dests: set[int],
    seen_dests: list[int],
    dest_pool: tuple[int, ...],
    positive_dsts_at_t: set[int] | frozenset[int] | None = None,
) -> tuple[int, bool]:
    """Historical negative sampling (Poursafaei et al., NeurIPS 2022).

    Prefers a previously interacted destination of ``src`` that is not a true positive
    at the current timestamp; falls back to a previously seen item in ``seen_dests``
    (or ``dest_pool`` before history accumulates). Returns ``(neg_dst, used_user_hist)``.
    """
    forbidden = set(positive_dsts_at_t) if positive_dsts_at_t else set()
    forbidden.add(int(src))
    forbidden.add(int(pos_dst))
    u_cands = [int(d) for d in sorted(user_hist_dests) if int(d) not in forbidden]
    if u_cands:
        return u_cands[int(rng.integers(0, len(u_cands)))], True
    if seen_dests:
        s_cands = [int(d) for d in seen_dests if int(d) not in forbidden]
        if s_cands:
            return s_cands[int(rng.integers(0, len(s_cands)))], False
    return sample_bipartite_negative(rng, src, pos_dst, dest_pool, forbidden), False


def build_positive_dsts_by_src_ts(events: list[Event]) -> dict[tuple[int, float], frozenset[int]]:
    """Map ``(src, timestamp)`` to all true destination nodes observed at that timestamp."""
    acc: dict[tuple[int, float], set[int]] = {}
    for ev in events:
        acc.setdefault((int(ev.source), float(ev.timestamp)), set()).add(int(ev.destination))
    return {k: frozenset(v) for k, v in acc.items()}


def audit_jodie_csv(csv_path: str | Path, *, expected_feature_dim: int | None = None) -> dict[str, Any]:
    """Count exact complete vs malformed/truncated events in a JODIE CSV (excluding header)."""
    path = Path(csv_path)
    if not path.exists():
        raise DatasetUnavailableError(f"CSV dataset file not found: {path}")
    complete = 0
    malformed = 0
    malformed_rows: list[dict[str, int]] = []
    users: set[str] = set()
    items: set[str] = set()
    t_min: float | None = None
    t_max: float | None = None
    inferred_dim = expected_feature_dim
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty CSV: {path}")
        for row_idx, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) < 5:
                malformed += 1
                malformed_rows.append({"row": row_idx, "feat_len": max(0, len(row) - 4)})
                continue
            flen = len(row) - 4
            if inferred_dim is None:
                inferred_dim = flen
            if flen != inferred_dim:
                malformed += 1
                malformed_rows.append({"row": row_idx, "feat_len": flen})
                continue
            users.add(row[0])
            items.add(row[1])
            t = float(row[2])
            t_min = t if t_min is None else min(t_min, t)
            t_max = t if t_max is None else max(t_max, t)
            complete += 1
    return {
        "path": str(path),
        "header_excluded": True,
        "complete_events": complete,
        "skipped_malformed_rows": malformed,
        "malformed_details": malformed_rows[:10],
        "unique_users": len(users),
        "unique_items": len(items),
        "feature_dim": int(inferred_dim or 0),
        "t_min": t_min,
        "t_max": t_max,
    }


def average_precision_score_simple(y_true: list[int], y_score: list[float]) -> float:
    """Dependency-free exact Average Precision."""
    if not y_true:
        return 0.0
    pairs = sorted(zip(y_score, y_true), key=lambda p: p[0], reverse=True)
    pos_total = sum(1 for y in y_true if y == 1)
    if pos_total == 0:
        return 0.0
    tp = 0
    ap_sum = 0.0
    for idx, (_, label) in enumerate(pairs, start=1):
        if label == 1:
            tp += 1
            ap_sum += tp / idx
    return ap_sum / pos_total


@dataclass(frozen=True)
class TrainingSummary:
    model_id: str
    dataset: str
    seed: int
    epochs: int
    train_events: int
    val_events: int
    final_train_loss: float
    val_ap: float


def train_and_freeze_tgn(
    *,
    dataset_name: str,
    train_events: list[Event],
    val_events: list[Event],
    num_nodes: int,
    feature_dim: int,
    memory_dim: int = 16,
    time_dim: int = 8,
    msg_dim: int = 16,
    hidden_dim: int = 32,
    epochs: int = 3,
    lr: float = 3e-3,
    top_k: int = 5,
    seed: int = 17,
    dest_node_ids: tuple[int, ...] | None = None,
) -> tuple[FrozenTGNKernel, TrainingSummary]:
    """Train a compact TGN chronologically on train_events, evaluate AP on val_events, then freeze."""
    configure_deterministic_cpu(seed=seed, num_threads=1)
    rng = np.random.default_rng(seed)
    pos_by_src_ts = build_positive_dsts_by_src_ts(train_events)
    default_pool = tuple(range(num_nodes))
    neg_pool = dest_node_ids if dest_node_ids else default_pool

    module = TGNModule(
        memory_dim=memory_dim,
        feature_dim=feature_dim,
        time_dim=time_dim,
        msg_dim=msg_dim,
        hidden_dim=hidden_dim,
    )
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    dir_src = torch.tensor([[1.0]], dtype=torch.float32)
    dir_dst = torch.tensor([[-1.0]], dtype=torch.float32)

    final_loss = 0.0
    # Mini-TBPTT window keeps training fast & deterministic on CPU
    tbptt_window = 16
    for _epoch in range(epochs):
        module.train()
        mem = torch.zeros((num_nodes, memory_dim), dtype=torch.float32)
        last_ts = np.zeros(num_nodes, dtype=np.float64)
        nbr_lists: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}
        epoch_loss = 0.0
        steps = 0
        opt.zero_grad()
        acc_loss = torch.tensor(0.0, dtype=torch.float32)

        for idx, ev in enumerate(train_events, start=1):
            s_mem = mem[ev.source : ev.source + 1]
            d_mem = mem[ev.destination : ev.destination + 1]

            # Sample deterministic negative destination (strictly bipartite when dest_node_ids given)
            neg_dst = sample_bipartite_negative(
                rng,
                ev.source,
                ev.destination,
                neg_pool,
                pos_by_src_ts.get((ev.source, ev.timestamp)),
            )
            neg_mem = mem[neg_dst : neg_dst + 1]

            s_nbr = module.aggregate_neighbors(nbr_lists[ev.source], ev.timestamp).unsqueeze(0)
            d_nbr = module.aggregate_neighbors(nbr_lists[ev.destination], ev.timestamp).unsqueeze(0)
            n_nbr = module.aggregate_neighbors(nbr_lists[neg_dst], ev.timestamp).unsqueeze(0)

            dt_s = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.source])]], dtype=torch.float32)
            dt_d = torch.tensor([[max(0.0, ev.timestamp - last_ts[ev.destination])]], dtype=torch.float32)
            dt_n = torch.tensor([[max(0.0, ev.timestamp - last_ts[neg_dst])]], dtype=torch.float32)

            pos_logit = module.score_logit(s_mem, d_mem, s_nbr, d_nbr, dt_s, dt_d)
            neg_logit = module.score_logit(s_mem, neg_mem, s_nbr, n_nbr, dt_s, dt_n)

            loss = loss_fn(pos_logit, torch.ones_like(pos_logit)) + loss_fn(
                neg_logit, torch.zeros_like(neg_logit)
            )
            acc_loss = acc_loss + loss
            epoch_loss += float(loss.item())
            steps += 1

            # Update memories with explicit pre-event states
            ef = _to_writable_f32_tensor(ev.features[:feature_dim]).unsqueeze(0)
            if ef.shape[1] < feature_dim:
                ef = torch.cat([ef, torch.zeros(1, feature_dim - ef.shape[1])], dim=1)
            new_s = module.compute_endpoint_update(s_mem, d_mem, dt_s, ef, dir_src)
            new_d = module.compute_endpoint_update(d_mem, s_mem, dt_d, ef, dir_dst)
            mem = mem.clone()
            mem[ev.source : ev.source + 1] = new_s
            mem[ev.destination : ev.destination + 1] = new_d
            last_ts[ev.source] = ev.timestamp
            last_ts[ev.destination] = ev.timestamp

            nbr_lists[ev.source].insert(
                0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features)
            )
            nbr_lists[ev.source] = nbr_lists[ev.source][:top_k]
            nbr_lists[ev.destination].insert(
                0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features)
            )
            nbr_lists[ev.destination] = nbr_lists[ev.destination][:top_k]

            if idx % tbptt_window == 0 or idx == len(train_events):
                (acc_loss / max(1, steps % tbptt_window or tbptt_window)).backward()
                torch.nn.utils.clip_grad_norm_(module.parameters(), 2.0)
                opt.step()
                opt.zero_grad()
                acc_loss = torch.tensor(0.0, dtype=torch.float32)
                mem = mem.detach()

        final_loss = epoch_loss / max(1, steps)

    # Freeze and validate AP on chronological validation split
    model_id = f"tgn-{dataset_name}-m{memory_dim}-f{feature_dim}-s{seed}"
    frozen = FrozenTGNKernel(module, model_id=model_id)
    val_ap = evaluate_stream_ap(
        frozen,
        num_nodes=num_nodes,
        prefix_events=train_events,
        eval_events=val_events,
        top_k=top_k,
        seed=seed + 1000,
        dest_node_ids=dest_node_ids,
    )
    summary = TrainingSummary(
        model_id=model_id,
        dataset=dataset_name,
        seed=seed,
        epochs=epochs,
        train_events=len(train_events),
        val_events=len(val_events),
        final_train_loss=final_loss,
        val_ap=val_ap,
    )
    return frozen, summary


def evaluate_stream_ap(
    kernel: FrozenTGNKernel,
    *,
    num_nodes: int,
    prefix_events: list[Event],
    eval_events: list[Event],
    top_k: int = 5,
    seed: int = 999,
    dest_node_ids: tuple[int, ...] | None = None,
) -> float:
    """Compute chronological link prediction AP using deterministic negative sampling."""
    if not eval_events:
        return 0.0
    rng = np.random.default_rng(seed)
    pos_by_src_ts = build_positive_dsts_by_src_ts(eval_events)
    neg_pool = dest_node_ids if dest_node_ids else tuple(range(num_nodes))
    memories = np.zeros((num_nodes, kernel.memory_dim), dtype=np.float32)
    timestamps = np.zeros(num_nodes, dtype=np.float64)
    nbrs: dict[int, list[NeighborEntry]] = {n: [] for n in range(num_nodes)}

    for ev in prefix_events:
        ps = NodeState(memories[ev.source].copy(), float(timestamps[ev.source]))
        pd = NodeState(memories[ev.destination].copy(), float(timestamps[ev.destination]))
        ns, nd = kernel.transition(ev, ps, pd)
        memories[ev.source] = ns.memory
        timestamps[ev.source] = ns.last_timestamp
        memories[ev.destination] = nd.memory
        timestamps[ev.destination] = nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features))
        nbrs[ev.source] = nbrs[ev.source][:top_k]
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features))
        nbrs[ev.destination] = nbrs[ev.destination][:top_k]

    y_true: list[int] = []
    y_score: list[float] = []
    for ev in eval_events:
        ps = NodeState(memories[ev.source].copy(), float(timestamps[ev.source]))
        pd = NodeState(memories[ev.destination].copy(), float(timestamps[ev.destination]))
        neg_dst = sample_bipartite_negative(
            rng,
            ev.source,
            ev.destination,
            neg_pool,
            pos_by_src_ts.get((ev.source, ev.timestamp)),
        )
        pn = NodeState(memories[neg_dst].copy(), float(timestamps[neg_dst]))

        pos_s = kernel.score(ps, pd, nbrs[ev.source], nbrs[ev.destination], ev.timestamp)
        neg_s = kernel.score(ps, pn, nbrs[ev.source], nbrs[neg_dst], ev.timestamp)
        y_true.extend([1, 0])
        y_score.extend([pos_s, neg_s])

        ns, nd = kernel.transition(ev, ps, pd)
        memories[ev.source] = ns.memory
        timestamps[ev.source] = ns.last_timestamp
        memories[ev.destination] = nd.memory
        timestamps[ev.destination] = nd.last_timestamp
        nbrs[ev.source].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.destination, ev.features))
        nbrs[ev.source] = nbrs[ev.source][:top_k]
        nbrs[ev.destination].insert(0, NeighborEntry(ev.position, ev.event_id, ev.timestamp, ev.source, ev.features))
        nbrs[ev.destination] = nbrs[ev.destination][:top_k]

    return average_precision_score_simple(y_true, y_score)


# ----------------------------------------------------------------------
# Dataset loading (PyG JODIEDataset when available, local CSV, synthetic)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedTemporalDataset:
    name: str
    is_synthetic: bool
    num_nodes: int
    feature_dim: int
    prefix_events: list[Event]  # positions <= 0 (used to build deploy start anchor)
    train_events: list[Event]   # subset of prefix used to fit TGN weights
    val_events: list[Event]     # subset of prefix used to validate AP
    post_events: list[Event]    # positions 1..W (eligible post-deploy stream)
    probes: list[Probe]
    excluded_self_loops: int
    source_description: str
    is_bipartite: bool = False
    source_node_ids: tuple[int, ...] = ()
    dest_node_ids: tuple[int, ...] = ()
    skipped_malformed_rows: int = 0


def _split_stream(
    raw_events: list[tuple[float, str, int, int, np.ndarray]],
    *,
    name: str,
    is_synthetic: bool,
    source_description: str,
    train_frac: float = 0.35,
    val_frac: float = 0.15,
    probe_count: int = 24,
    seed: int = 17,
    is_bipartite: bool = False,
    source_node_ids: tuple[int, ...] = (),
    dest_node_ids: tuple[int, ...] = (),
    skipped_malformed_rows: int = 0,
) -> LoadedTemporalDataset:
    prepared = canonicalize_events(raw_events, start_position=1, is_post_deploy=True, reject_self_loops=True)
    all_ev = prepared.events
    n = len(all_ev)
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac))
    n_prefix = n_train + n_val
    if n_prefix >= n:
        n_prefix = max(2, n // 2)
        n_train = max(1, int(n_prefix * 0.7))
        n_val = n_prefix - n_train

    # Re-index prefix events to positions -(n_prefix - 1) .. 0
    prefix_events: list[Event] = []
    for i, ev in enumerate(all_ev[:n_prefix]):
        pos = i - n_prefix + 1  # ends at 0
        prefix_events.append(
            Event(
                position=pos,
                event_id=ev.event_id,
                timestamp=ev.timestamp,
                source=ev.source,
                destination=ev.destination,
                features=ev.features,
                is_post_deploy=False,
            )
        )

    post_events: list[Event] = []
    for i, ev in enumerate(all_ev[n_prefix:], start=1):
        post_events.append(
            Event(
                position=i,
                event_id=ev.event_id,
                timestamp=ev.timestamp,
                source=ev.source,
                destination=ev.destination,
                features=ev.features,
                is_post_deploy=True,
            )
        )

    # Fixed future probes built deterministically from the end of post_events
    rng = np.random.default_rng(seed)
    max_t = post_events[-1].timestamp if post_events else 1.0
    probes: list[Probe] = []
    tail_sample = post_events[-min(len(post_events), probe_count // 2) :]
    probe_pool = dest_node_ids if (is_bipartite and dest_node_ids) else tuple(range(prepared.num_nodes))
    pos_by_src_ts = build_positive_dsts_by_src_ts(prefix_events + post_events)
    for ev in tail_sample:
        probes.append(Probe(ev.source, ev.destination, max_t + 1.0, label=1))
        neg_dst = sample_bipartite_negative(
            rng,
            ev.source,
            ev.destination,
            probe_pool,
            pos_by_src_ts.get((ev.source, ev.timestamp)),
        )
        probes.append(Probe(ev.source, neg_dst, max_t + 1.0, label=0))

    return LoadedTemporalDataset(
        name=name,
        is_synthetic=is_synthetic,
        num_nodes=prepared.num_nodes,
        feature_dim=prepared.feature_dim,
        prefix_events=prefix_events,
        train_events=prefix_events[:n_train],
        val_events=prefix_events[n_train:],
        post_events=post_events,
        probes=probes,
        excluded_self_loops=prepared.excluded_self_loops,
        source_description=source_description,
        is_bipartite=is_bipartite,
        source_node_ids=source_node_ids,
        dest_node_ids=dest_node_ids,
        skipped_malformed_rows=skipped_malformed_rows,
    )


def load_csv_dataset(
    csv_path: str | Path,
    *,
    name: str,
    max_events: int | None = None,
    feature_dim: int = 8,
    seed: int = 17,
) -> LoadedTemporalDataset:
    """Load JODIE-style CSV (user,item,timestamp,state_label,f0,f1,...)."""
    path = Path(csv_path)
    if not path.exists():
        raise DatasetUnavailableError(f"CSV dataset file not found: {path}")
    raw: list[tuple[float, str, int, int, np.ndarray]] = []
    node_map: dict[tuple[str, str], int] = {}
    user_ids: set[int] = set()
    item_ids: set[int] = set()
    skipped_malformed = 0
    expected_full_len: int | None = None

    def _nid(role: str, val: str) -> int:
        key = (role, val)
        if key not in node_map:
            node_map[key] = len(node_map)
        nid = node_map[key]
        if role == "u":
            user_ids.add(nid)
        else:
            item_ids.add(nid)
        return nid

    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty CSV: {path}")
        for idx, row in enumerate(reader):
            if max_events is not None and len(raw) >= max_events:
                break
            if len(row) < 5:
                skipped_malformed += 1
                continue
            flen = len(row) - 4
            if expected_full_len is None:
                expected_full_len = flen
            elif flen != expected_full_len:
                skipped_malformed += 1
                continue
            src = _nid("u", row[0])
            dst = _nid("i", row[1])
            ts = float(row[2])
            feat_vals = [float(x) for x in row[4 : 4 + feature_dim]]
            feat = np.zeros(feature_dim, dtype=np.float32)
            for j, fv in enumerate(feat_vals):
                feat[j] = fv
            raw.append((ts, f"{name}-{idx:07d}", src, dst, feat))

    return _split_stream(
        raw,
        name=name,
        is_synthetic=False,
        source_description=f"local CSV {path} (first {len(raw)} complete events)",
        seed=seed,
        is_bipartite=True,
        source_node_ids=tuple(sorted(user_ids)),
        dest_node_ids=tuple(sorted(item_ids)),
        skipped_malformed_rows=skipped_malformed,
    )


def load_real_dataset(
    name: str,
    *,
    data_dir: str | Path = "data",
    max_events: int = 600,
    feature_dim: int = 8,
    seed: int = 17,
) -> LoadedTemporalDataset:
    """Load Wikipedia or MOOC via local CSV or PyG JODIEDataset if installed."""
    lname = name.lower()
    if lname not in ("wikipedia", "mooc"):
        raise ValueError(f"Unsupported real dataset name: {name!r}")

    csv_candidate = Path(data_dir) / f"{lname}.csv"
    if csv_candidate.exists():
        return load_csv_dataset(
            csv_candidate,
            name=lname,
            max_events=max_events,
            feature_dim=feature_dim,
            seed=seed,
        )

    try:
        from torch_geometric.datasets import JODIEDataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DatasetUnavailableError(
            f"Real dataset '{lname}' is unavailable: neither {csv_candidate} exists nor "
            f"torch_geometric is installed. Install optional dependency `pip install -e '.[pyg]'` "
            f"or place JODIE '{lname}.csv' under {data_dir}/."
        ) from exc

    ds = JODIEDataset(root=str(Path(data_dir) / "pyg_jodie"), name=lname)
    data = ds[0]
    n = min(int(data.num_events), max_events)
    srcs = data.src[:n].numpy()
    dsts = data.dst[:n].numpy()
    ts_arr = data.t[:n].numpy()
    msgs = data.msg[:n].numpy()
    source_ids = {int(raw): i for i, raw in enumerate(np.unique(srcs))}
    dest_ids = {int(raw): i for i, raw in enumerate(np.unique(dsts), start=len(source_ids))}
    raw: list[tuple[float, str, int, int, np.ndarray]] = []
    for i in range(n):
        f = np.zeros(feature_dim, dtype=np.float32)
        m_len = min(feature_dim, msgs.shape[1])
        f[:m_len] = msgs[i, :m_len]
        raw.append((float(ts_arr[i]), f"{lname}-{i:07d}", source_ids[int(srcs[i])], dest_ids[int(dsts[i])], f))

    return _split_stream(
        raw,
        name=lname,
        is_synthetic=False,
        source_description=f"PyG JODIEDataset({lname}, first {n} events)",
        seed=seed,
        is_bipartite=True,
        source_node_ids=tuple(source_ids.values()),
        dest_node_ids=tuple(dest_ids.values()),
    )


def generate_synthetic_dataset(
    kind: str = "wiki_like",
    *,
    num_nodes: int = 48,
    num_events: int = 420,
    feature_dim: int = 8,
    seed: int = 17,
    train_frac: float = 0.30,
    val_frac: float = 0.12,
) -> LoadedTemporalDataset:
    """Generate clearly labeled synthetic temporal streams for offline dev & benchmarking.

    Kinds:
    - 'wiki_like': bipartite user-item with repeating edges and occasional power-law hubs.
    - 'mooc_like': bursty bipartite student-action stream with clustered sessions & ties.
    - 'sparse_components': several loosely connected clusters (favorable regime for selective repair).
    - 'hub_heavy': single dominant hub causing broad dependency cascades (stress test / replay win).
    """
    rng = np.random.default_rng(seed)
    raw: list[tuple[float, str, int, int, np.ndarray]] = []
    t = 1.0

    # Latent node embeddings give learnable link-prediction signal
    node_emb = rng.normal(0.0, 1.0, size=(num_nodes, feature_dim)).astype(np.float32)

    for i in range(num_events):
        if kind == "wiki_like":
            # Bipartite split: users [0, U), items [U, N)
            u_count = max(4, num_nodes // 2)
            # Mild Zipf-like popularity
            u_probs = 1.0 / (np.arange(1, u_count + 1) ** 0.7)
            u_probs /= u_probs.sum()
            i_probs = 1.0 / (np.arange(1, num_nodes - u_count + 1) ** 0.65)
            i_probs /= i_probs.sum()
            src = int(rng.choice(u_count, p=u_probs))
            dst = u_count + int(rng.choice(num_nodes - u_count, p=i_probs))
            t += 0.0 if (i > 0 and rng.random() < 0.08) else float(rng.exponential(1.2) + 0.05)
        elif kind == "mooc_like":
            u_count = max(4, (num_nodes * 2) // 3)
            # Session bursts
            src = int(rng.integers(0, u_count))
            if i > 0 and rng.random() < 0.55:
                src = raw[-1][2]
            dst = u_count + int(rng.integers(0, num_nodes - u_count))
            t += 0.0 if (i > 0 and rng.random() < 0.15) else float(rng.exponential(0.8) + 0.02)
        elif kind == "sparse_components":
            num_clusters = max(4, num_nodes // 4)
            c_size = max(2, num_nodes // num_clusters)
            cid = int(rng.integers(0, num_clusters))
            base = cid * c_size
            hi = min(num_nodes, base + c_size)
            if hi - base < 2:
                src, dst = 0, 1
            else:
                src = int(rng.integers(base, hi))
                dst = int(rng.integers(base, hi - 1))
                if dst >= src:
                    dst += 1
            t += 0.0 if (i > 0 and rng.random() < 0.1) else float(rng.uniform(0.2, 1.5))
        elif kind == "hub_heavy":
            if rng.random() < 0.55:
                src = 0
                dst = int(rng.integers(1, num_nodes))
            else:
                src = int(rng.integers(0, num_nodes))
                dst = int(rng.integers(0, num_nodes - 1))
                if dst >= src:
                    dst += 1
            t += float(rng.uniform(0.1, 1.0))
        else:
            raise ValueError(f"Unknown synthetic kind: {kind!r}")

        feat = (0.5 * (node_emb[src] + node_emb[dst]) + rng.normal(0.0, 0.4, size=(feature_dim,))).astype(
            np.float32
        )
        raw.append((float(t), f"syn-{kind}-{i:06d}", src, dst, feat))

    return _split_stream(
        raw,
        name=f"synthetic_{kind}",
        is_synthetic=True,
        source_description=f"synthetic generator '{kind}' (num_nodes={num_nodes}, events={num_events}, seed={seed})",
        train_frac=train_frac,
        val_frac=val_frac,
        seed=seed,
    )
