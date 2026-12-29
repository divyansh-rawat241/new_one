"""Canonical event ordering, validation, and temporal neighbor helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from erasure.types import Event, NeighborEntry, OutOfOrderEventError, SelfLoopEventError


@dataclass(frozen=True)
class PreparedStream:
    """Chronologically ordered stream with explicit exclusion stats."""

    events: list[Event]
    excluded_self_loops: int = 0
    num_nodes: int = 0
    feature_dim: int = 0


def canonicalize_events(
    raw_events: list[tuple[float, str, int, int, np.ndarray]],
    *,
    start_position: int = 1,
    is_post_deploy: bool = True,
    reject_self_loops: bool = True,
) -> PreparedStream:
    """Sort raw (timestamp, event_id, src, dst, features) chronologically.

    Breaks equal-timestamp ties deterministically by lexicographic event_id.
    Excludes self-loops by default and reports their count.
    """
    filtered: list[tuple[float, str, int, int, np.ndarray]] = []
    excluded_self_loops = 0
    max_node = -1
    feat_dim = 0

    for ts, eid, src, dst, feat in raw_events:
        if src == dst:
            if reject_self_loops:
                excluded_self_loops += 1
                continue
            raise SelfLoopEventError(f"Self-loop event {eid} on node {src}")
        arr = np.ascontiguousarray(feat, dtype=np.float32).reshape(-1)
        if feat_dim == 0:
            feat_dim = int(arr.shape[0])
        max_node = max(max_node, int(src), int(dst))
        filtered.append((float(ts), str(eid), int(src), int(dst), arr))

    filtered.sort(key=lambda item: (item[0], item[1]))

    events: list[Event] = []
    pos = start_position
    for ts, eid, src, dst, arr in filtered:
        events.append(
            Event(
                position=pos,
                event_id=eid,
                timestamp=ts,
                source=src,
                destination=dst,
                features=arr,
                is_post_deploy=is_post_deploy,
            )
        )
        pos += 1

    return PreparedStream(
        events=events,
        excluded_self_loops=excluded_self_loops,
        num_nodes=max_node + 1 if max_node >= 0 else 0,
        feature_dim=feat_dim,
    )


def validate_append_event(
    event: Event,
    last_timestamp: float | None,
    last_event_id: str | None,
    *,
    num_nodes: int | None = None,
) -> None:
    """Validate the endpoint domain and strictly increasing (timestamp, event_id) keys."""
    if num_nodes is not None and not (0 <= event.source < num_nodes and 0 <= event.destination < num_nodes):
        raise ValueError(f"Event {event.event_id} endpoints must be in [0, {num_nodes})")
    if not isfinite(event.timestamp):
        raise ValueError(f"Event {event.event_id} timestamp must be finite")
    if event.source == event.destination:
        raise SelfLoopEventError(
            f"Self-loop rejected for event_id={event.event_id} node={event.source}"
        )
    if last_timestamp is not None and last_event_id is not None:
        if event.timestamp < last_timestamp:
            raise OutOfOrderEventError(
                f"Out-of-order event {event.event_id}: ts={event.timestamp} < last_ts={last_timestamp}"
            )
        if event.timestamp == last_timestamp and event.event_id <= last_event_id:
            raise OutOfOrderEventError(
                f"Tie-order violation for event {event.event_id}: "
                f"ts={event.timestamp} == last_ts and event_id <= {last_event_id}"
            )


def eligible_window_bounds(head_position: int, horizon_h: int) -> tuple[int, int]:
    """Return inclusive (min_eligible, max_eligible) positions for deletion."""
    lo = max(0, head_position - horizon_h) + 1
    hi = head_position
    return lo, hi


def is_position_eligible(position: int, head_position: int, horizon_h: int) -> bool:
    """Check max(0, W - H) < position <= W."""
    return max(0, head_position - horizon_h) < position <= head_position


def build_neighbors_from_events(
    events: list[Event],
    *,
    num_nodes: int,
    cut: int,
    top_k: int,
    deleted_positions: set[int] | None = None,
) -> dict[int, list[NeighborEntry]]:
    """Build ordered newest-first top-k temporal neighbors from an event list."""
    deleted = deleted_positions or set()
    by_node: dict[int, list[NeighborEntry]] = defaultdict(list)
    for ev in sorted(events, key=lambda e: e.position, reverse=True):
        if ev.position > cut or ev.position in deleted:
            continue
        if len(by_node[ev.source]) < top_k:
            by_node[ev.source].append(
                NeighborEntry(
                    position=ev.position,
                    event_id=ev.event_id,
                    timestamp=ev.timestamp,
                    neighbor_id=ev.destination,
                    features=ev.features,
                    edge_type=ev.edge_type,
                )
            )
        if len(by_node[ev.destination]) < top_k:
            by_node[ev.destination].append(
                NeighborEntry(
                    position=ev.position,
                    event_id=ev.event_id,
                    timestamp=ev.timestamp,
                    neighbor_id=ev.source,
                    features=ev.features,
                    edge_type=ev.edge_type,
                )
            )
    return {n: list(by_node.get(n, [])) for n in range(num_nodes)}
