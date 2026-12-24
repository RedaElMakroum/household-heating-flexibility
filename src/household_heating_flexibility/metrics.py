"""Flexibility, cost, and comfort metrics over the study period.

Functions with a ``baseline`` compare a measure with M0 of the same scenario.
"""

from __future__ import annotations

import numpy as np

from .events import event_spans
from .inputs import STEP_HOURS
from .simulation import Result

TARGET_LIVING = 20.0         # degC
TARGET_BEDROOM = 18.0        # degC
LIMIT_LIVING = 18.0          # degC, lowest comfort limit
LIMIT_BEDROOM = 16.0         # degC


def _study(result: Result, series: np.ndarray) -> np.ndarray:
    return series[result.study_start:]


def _room_temperatures(result: Result) -> np.ndarray:
    """Operative temperature at the end of every step of the study period."""
    return result.operative[result.study_start + 1:]


def _by_zone(result: Result, living: float, bedroom: float) -> np.ndarray:
    return np.repeat([living, bedroom], result.n_apartments)


def _in_use(result: Result, in_use) -> np.ndarray:
    return np.True_ if in_use is None else np.asarray(in_use, bool)[result.study_start:]


def heat_use(result: Result) -> float:
    """Heat from the substation or the heat pump [MWh]."""
    return float(_study(result, result.substation_heat).sum() * STEP_HOURS / 1e6)


def operator_cost(result: Result) -> float:
    """Generation cost of the heat [EUR]; with a heat pump, the cost of its electricity."""
    if result.electricity is None:
        cost = result.heat_cost * result.substation_heat
    else:
        cost = result.electricity_price * result.electricity
    return float(_study(result, cost).sum() * STEP_HOURS / 1e6)


def peak_load(result: Result) -> float:
    """Largest 15-min heat load of the substation or the heat pump [kW]."""
    return float(_study(result, result.substation_heat).max() / 1e3)


def event_heat(result: Result) -> float:
    """Heat from the substation or the heat pump during events [kWh]."""
    events = _study(result, result.events)
    return float(_study(result, result.substation_heat)[events].sum() * STEP_HOURS / 1e3)


def load_reduction(result: Result, baseline: Result) -> float:
    """Heat avoided during events [kWh]."""
    return event_heat(baseline) - event_heat(result)


def load_reduction_per_event(result: Result, baseline: Result) -> np.ndarray:
    """Heat avoided in each event of the study period [kWh]."""
    avoided = _study(result, baseline.substation_heat - result.substation_heat) * STEP_HOURS / 1e3
    return np.array([avoided[a:b].sum() for a, b in event_spans(_study(result, result.events))])


def _electricity(result: Result) -> np.ndarray:
    if result.electricity is None:
        raise ValueError("the heating system has no heat pump")
    return _study(result, result.electricity)


def electricity_use(result: Result) -> float:
    """Electricity of the heat pump [MWh]."""
    return float(_electricity(result).sum() * STEP_HOURS / 1e6)


def event_electricity(result: Result) -> float:
    """Electricity of the heat pump during events [kWh]."""
    events = _study(result, result.events)
    return float(_electricity(result)[events].sum() * STEP_HOURS / 1e3)


def electricity_reduction(result: Result, baseline: Result) -> float:
    """Electricity the heat pump avoids during events [kWh]."""
    return event_electricity(baseline) - event_electricity(result)


def mean_cop(result: Result) -> float:
    """Heat over electricity of the heat pump in the study period."""
    return heat_use(result) / electricity_use(result)


def load_increase(result: Result, baseline: Result) -> float:
    """Additional heat outside events [kWh], from pre-heating and the rebound."""
    outside = ~_study(result, result.events)
    added = _study(result, result.substation_heat - baseline.substation_heat)
    return float(added[outside].sum() * STEP_HOURS / 1e3)


def apartment_load_reduction(result: Result, baseline: Result) -> np.ndarray:
    """Heat each apartment avoids during events [kWh], from the water in its radiators."""
    events = _study(result, result.events)
    avoided = _study(result, baseline.water_heat - result.water_heat)[events].sum(axis=0)
    return avoided.reshape(2, -1).sum(axis=0) * STEP_HOURS / 1e3


def coldest_living_room(result: Result) -> float:
    """Lowest operative temperature of any living room [degC]."""
    return float(_room_temperatures(result)[:, :result.n_apartments].min())


def comfort_deficit(result: Result, in_use: np.ndarray | None = None) -> np.ndarray:
    """Degree hours below the room targets while the rooms are in use, per apartment [K h].

    ``in_use``: bool array (steps, zones) such as ``Scenario.in_use``; None counts every room."""
    below = _by_zone(result, TARGET_LIVING, TARGET_BEDROOM) - _room_temperatures(result)
    deficit = (np.maximum(below, 0.0) * _in_use(result, in_use)).sum(axis=0) * STEP_HOURS
    return deficit.reshape(2, -1).sum(axis=0)


def comfort_loss(result: Result, baseline: Result, in_use: np.ndarray | None = None) -> np.ndarray:
    """Comfort each apartment loses against M0 [K h], at least zero."""
    return np.maximum(comfort_deficit(result, in_use) - comfort_deficit(baseline, in_use), 0.0)


def comfort_violations(result: Result, in_use: np.ndarray | None = None) -> np.ndarray:
    """Hours per apartment in which a room in use is below its lowest comfort limit."""
    cold = _room_temperatures(result) < _by_zone(result, LIMIT_LIVING, LIMIT_BEDROOM)
    cold = cold & _in_use(result, in_use)
    return cold.reshape(len(cold), 2, -1).any(axis=1).sum(axis=0) * STEP_HOURS
