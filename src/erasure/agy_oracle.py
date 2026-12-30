"""Deliberately dumb, completely independent replay oracle for AGY audit.

GROUND RULE: Zero imports from production erasure modules (no erasure.replay,
erasure.events, erasure.store, erasure.service, erasure.selective, erasure.journal,
erasure.checkpoints, or erasure.concurrency).
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

import numpy as np


def dumb_extract_weights(toy_kernel: Any) -> dict[str, np.ndarray]:
    """Copy raw float32 weight matrices out of a toy kernel instance."""
    return {
        "w_self": np.array(toy_kernel._w_self, dtype=np.float32, copy=True),
        "w_other": np.array(toy_kernel._w_other, dtype=np.float32, copy=True),
        "w_feat": np.array(toy_kernel._w_feat, dtype=np.float32, copy=True),
        "w_score": np.array(toy_kernel._w_score, dtype=np.float32, copy=True),
        "w_nbr": np.array(toy_kernel._w_nbr, dtype=np.float32, copy=True),
    }


def dumb_replay(
    *,
    weights: dict[str, np.ndarray],
    num_nodes: int,
    memory_dim: int,
    raw_events: list[dict[str, Any]],
    deleted_positions: set[int],
    head_position: int,
    top_k: int,
) -> dict[str, Any]:
    """Independently replay raw event dicts through head_position omitting deleted_positions.

    raw_events items: {'position': int, 'event_id': str, 'timestamp': float,
                       'source': int, 'destination': int, 'features': np.ndarray}
    """
    mems = [np.zeros(memory_dim, dtype=np.float32) for _ in range(num_nodes)]
    last_ts = [0.0 for _ in range(num_nodes)]
    surviving: list[dict[str, Any]] = []

    ordered = sorted(raw_events, key=lambda e: int(e["position"]))
    for ev in ordered:
        pos = int(ev["position"])
        if pos > head_position:
            break
        if pos in deleted_positions:
            continue
        surviving.append(ev)

        u = int(ev["source"])
        v = int(ev["destination"])
        t = float(ev["timestamp"])
        feat = np.ascontiguousarray(ev["features"], dtype=np.float32)

        old_mu = mems[u].copy()
        old_mv = mems[v].copy()
        old_tu = last_ts[u]
        old_tv = last_ts[v]

        # Reimplemented endpoint update (independent arithmetic order checks bitwise match)
        dt_u = float(max(0.0, t - old_tu))
        dec_u = np.float32(1.0 / (1.0 + 0.05 * dt_u))
        pre_u = (
            dec_u * (weights["w_self"] @ old_mu)
            + np.float32(0.8) * (weights["w_other"] @ old_mv)
            + np.float32(1.0) * (weights["w_feat"] @ feat)
        )
        new_mu = np.tanh(np.float32(0.65) * old_mu + pre_u).astype(np.float32)

        dt_v = float(max(0.0, t - old_tv))
        dec_v = np.float32(1.0 / (1.0 + 0.05 * dt_v))
        pre_v = (
            dec_v * (weights["w_self"] @ old_mv)
            + np.float32(0.8) * (weights["w_other"] @ old_mu)
            + np.float32(-1.0) * (weights["w_feat"] @ feat)
        )
        new_mv = np.tanh(np.float32(0.65) * old_mv + pre_v).astype(np.float32)

        mems[u] = new_mu
        mems[v] = new_mv
        last_ts[u] = t
        last_ts[v] = t

    # Independent newest-first top-k neighbor lists
    neighbors: dict[int, list[dict[str, Any]]] = {n: [] for n in range(num_nodes)}
    for ev in reversed(surviving):
        pos = int(ev["position"])
        u = int(ev["source"])
        v = int(ev["destination"])
        t = float(ev["timestamp"])
        eid = str(ev["event_id"])
        feat = np.ascontiguousarray(ev["features"], dtype=np.float32)
        if len(neighbors[u]) < top_k:
            neighbors[u].append(
                {"position": pos, "event_id": eid, "timestamp": t, "neighbor_id": v, "features": feat}
            )
        if len(neighbors[v]) < top_k:
            neighbors[v].append(
                {"position": pos, "event_id": eid, "timestamp": t, "neighbor_id": u, "features": feat}
            )

    return {
        "memories": mems,
        "timestamps": last_ts,
        "neighbors": neighbors,
        "head_position": head_position,
        "top_k": top_k,
    }


def dumb_score(
    weights: dict[str, np.ndarray],
    oracle_state: dict[str, Any],
    src: int,
    dst: int,
    query_timestamp: float,
    *,
    k: int | None = None,
) -> float:
    """Independent deterministic link scorer operating strictly on dumb_replay output."""
    ms = oracle_state["memories"][src]
    md = oracle_state["memories"][dst]
    ns = oracle_state["neighbors"][src][:k] if k is not None else oracle_state["neighbors"][src]
    nd = oracle_state["neighbors"][dst][:k] if k is not None else oracle_state["neighbors"][dst]

    dot = float(np.dot(ms, md))
    proj = float(np.dot(weights["w_score"], ms + md))
    nbr_term = 0.0
    for nbrs in (ns, nd):
        for rank, entry in enumerate(nbrs):
            dt = max(0.0, float(query_timestamp) - float(entry["timestamp"]))
            recency = 1.0 / (1.0 + 0.1 * dt + 0.5 * rank)
            nbr_term += recency * float(np.dot(weights["w_nbr"], entry["features"]))
    raw = max(-30.0, min(30.0, dot + 0.5 * proj + 0.35 * nbr_term))
    return float(1.0 / (1.0 + np.exp(-raw)))


def canonical_node_digest(
    mem: np.ndarray,
    ts: float,
    nbrs: list[dict[str, Any]],
) -> str:
    """Canonical SHA-256 digest of a single node's observable serving state.

    Uses signed int32 ('i') for position so negative pre-deployment positions hash cleanly.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mem, dtype=np.float32).tobytes())
    h.update(struct.pack("<d", float(ts)))
    h.update(struct.pack("<I", len(nbrs)))
    for e in nbrs:
        eid_b = str(e["event_id"]).encode("utf-8")
        h.update(struct.pack("<idII", int(e["position"]), float(e["timestamp"]), int(e["neighbor_id"]), len(eid_b)))
        h.update(eid_b)
        if "edge_type" in e and e["edge_type"] is not None:
            et_b = str(e["edge_type"]).encode("utf-8")
            h.update(struct.pack("<I", len(et_b)))
            h.update(et_b)
        h.update(np.ascontiguousarray(e["features"], dtype=np.float32).tobytes())
    return h.hexdigest()


def canonical_full_state_digest(oracle_state: dict[str, Any]) -> str:
    """Canonical SHA-256 digest covering every node's memory, timestamp, and ordered neighbors."""
    payload = {}
    for n in range(len(oracle_state["memories"])):
        payload[str(n)] = canonical_node_digest(
            oracle_state["memories"][n],
            oracle_state["timestamps"][n],
            oracle_state["neighbors"][n],
        )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
