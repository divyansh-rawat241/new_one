"""Deterministic deletion workload schedule generator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from erasure.events import eligible_window_bounds
from erasure.types import Event


@dataclass(frozen=True)
class DeletionRequest:
    request_id: str
    event_id: str
    position: int
    age: int  # head_position - position
    age_bucket: str  # "recent" or "old"
    endpoint_activity: int  # combined degree in post-deploy stream up to head
    activity_bucket: str  # "low" or "high"


def generate_deletion_schedule(
    post_events: list[Event],
    *,
    head_position: int,
    horizon_h: int,
    count: int = 30,
    seed: int = 101,
    prefix: str = "wl",
) -> list[DeletionRequest]:
    """Sample unique eligible target positions uniformly, annotated with age & activity strata."""
    lo, hi = eligible_window_bounds(head_position, horizon_h)
    eligible = [ev for ev in post_events if lo <= ev.position <= hi]
    if not eligible:
        return []

    degree: Counter[int] = Counter()
    for ev in post_events:
        if ev.position <= head_position:
            degree[ev.source] += 1
            degree[ev.destination] += 1

    ages = [head_position - ev.position for ev in eligible]
    activities = [degree[ev.source] + degree[ev.destination] for ev in eligible]
    median_age = float(np.median(ages))
    median_act = float(np.median(activities))

    rng = np.random.default_rng(seed)
    n = min(count, len(eligible))
    chosen_indices = rng.choice(len(eligible), size=n, replace=False)

    schedule: list[DeletionRequest] = []
    for idx, ei in enumerate(chosen_indices):
        ev = eligible[int(ei)]
        age = head_position - ev.position
        act = degree[ev.source] + degree[ev.destination]
        schedule.append(
            DeletionRequest(
                request_id=f"{prefix}-{seed}-{idx:04d}",
                event_id=ev.event_id,
                position=ev.position,
                age=age,
                age_bucket="recent" if age <= median_age else "old",
                endpoint_activity=act,
                activity_bucket="low" if act <= median_act else "high",
            )
        )
    return schedule
