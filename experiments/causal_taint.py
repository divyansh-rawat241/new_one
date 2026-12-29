"""Structural taint at fixed query cuts in an ordered event stream."""

from erasure.types import Event


def causal_taint_rates(
    ordered_events: list[Event], target_index: int,
    queries: list[tuple[int, tuple[set[int], ...]]],
) -> tuple[float, ...]:
    """Measure fractions over all scheduled queries, including those before the target."""
    target = ordered_events[target_index]
    counts = [0] * len(queries[0][1])
    tainted = {target.source, target.destination}
    cursor = target_index + 1
    for position, receptive_fields in queries:
        if position <= target.position:
            continue
        while cursor < len(ordered_events) and ordered_events[cursor].position < position:
            event = ordered_events[cursor]
            if event.source in tainted or event.destination in tainted:
                tainted.update((event.source, event.destination))
            cursor += 1
        for index, field in enumerate(receptive_fields):
            counts[index] += int(not tainted.isdisjoint(field))
    return tuple(count / len(queries) for count in counts)
