"""Demand response events from the heat generation cost or the electricity price."""

from __future__ import annotations

import numpy as np

from .inputs import STEPS_PER_HOUR


def find_events(heat_cost: np.ndarray, study_start: int = 0, share: float = 0.2,
                tolerance: float = 0.5, longest_gap_h: float = 1.0,
                shortest_event_h: float = 0.5) -> np.ndarray:
    """Steps in which heat is expensive, as a boolean array. For a heat pump, give the electricity
    price as ``heat_cost``.

    An event covers every step whose cost reaches the ``1 - share`` quantile of the study period
    (the steps from ``study_start`` on) to within ``tolerance`` [EUR/MWh]. The tolerance takes the
    whole cost plateau of a plant that sets the threshold. Gaps shorter than ``longest_gap_h``
    are merged into the event, and events shorter than ``shortest_event_h`` are dropped. If heat
    costs the same in more than ``1 - share`` of the steps, all of them count as expensive."""
    cost = np.asarray(heat_cost, float)
    active = cost >= np.quantile(cost[study_start:], 1.0 - share) - tolerance
    steps = np.flatnonzero(active)
    for before, after in zip(steps[:-1], steps[1:]):
        if 1 < after - before <= round(longest_gap_h * STEPS_PER_HOUR):
            active[before:after] = True
    for start, end in event_spans(active):
        if end - start < round(shortest_event_h * STEPS_PER_HOUR):
            active[start:end] = False
    return active


def event_spans(active: np.ndarray) -> list[tuple[int, int]]:
    """(first step, step after the last) of every event."""
    edges = np.diff(np.concatenate([[0], np.asarray(active, bool).astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
