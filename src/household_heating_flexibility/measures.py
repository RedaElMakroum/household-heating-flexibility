"""Demand response measures M0 to M3.

A measure turns a scenario into :class:`Control` settings: the valve setpoints and proportional
bands per step and zone, and the limit on the supply temperature per step. M3 fills its setpoints
during the simulation, through :attr:`Control.before_step`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .building import ZoneState
from .scenario import Scenario

VALVE_BAND = 2.0             # K, proportional band of a thermostatic valve


@dataclass
class Control:
    """Settings of the heating system over a simulation."""

    setpoint: np.ndarray                    # degC, (steps, zones)
    band: np.ndarray                        # K, (steps, zones)
    supply_limit: np.ndarray                # degC, (steps,), inf where there is none
    before_step: Callable[[int, ZoneState], None] | None = None


class Baseline:
    """M0: thermostatic valves at their usual setpoint, no demand response."""

    code, name = "M0", "Baseline"

    def control(self, scenario: Scenario) -> Control:
        steps, n = len(scenario.inputs), scenario.building.n_apartments
        setpoint = np.repeat([scenario.living_setpoint, scenario.bedroom_setpoint], n)
        return Control(setpoint=np.tile(setpoint, (steps, 1)),
                       band=np.full((steps, 2 * n), VALVE_BAND),
                       supply_limit=np.full(steps, np.inf))


@dataclass
class Cap(Baseline):
    """M1: the operator limits the supply temperature at the substation during events."""

    supply_temperature: float               # degC

    code, name = "M1", "Cap"

    def control(self, scenario: Scenario) -> Control:
        control = super().control(scenario)
        control.supply_limit[scenario.events] = self.supply_temperature
        return control


@dataclass
class SmartValves(Baseline):
    """Smart valve heads that let rooms cool to a lowest temperature during events.

    With time-use data, rooms that are not in use may cool further, to ``unused_floor``."""

    event_floor: float = 18.0               # degC, living rooms in use during an event
    unused_floor: float = 16.0              # degC, any room not in use during an event
    bedroom_offset: float = 2.0             # K, bedrooms below living rooms
    smart_band: float = 0.5                 # K, proportional band of a smart valve head

    def floors(self, scenario: Scenario) -> np.ndarray:
        """Lowest room temperature in an event, (steps, zones) [degC]."""
        n = scenario.building.n_apartments
        in_use = np.repeat([self.event_floor, self.event_floor - self.bedroom_offset], n)
        if scenario.in_use is None:
            return np.tile(in_use, (len(scenario.inputs), 1))
        return np.where(scenario.in_use, in_use, self.unused_floor)

    def control(self, scenario: Scenario) -> Control:
        control = super().control(scenario)
        events = scenario.events
        # a valve is fully open at the floor and closed one band above it
        control.setpoint[events] = self.floors(scenario)[events] + self.smart_band
        control.band[events] = self.smart_band
        return control


@dataclass
class Shed(SmartValves):
    """M2: smart valve heads lower the room temperature during events."""

    code, name = "M2", "Shed"


@dataclass
class Shift(SmartValves):
    """M3: as M2, and every apartment plans its heating around each event in advance.

    The plan minimizes the heat cost of the apartment within its comfort limits (see
    :mod:`household_heating_flexibility.planner`). The valve heads follow it from ``window_before_h`` before an event to
    ``window_after_h`` after it."""

    normal_floor: float = 19.6              # degC, living rooms outside events
    preheat_limit: float = 24.0             # degC
    margin: float = 0.2                     # K, plans stay this far above every floor
    recovery_h: float = 2.0                 # the floor returns to normal over this time
    window_before_h: float = 6.0
    window_after_h: float = 4.0
    look_ahead_h: float = 24.0              # beyond the window, to value the stored heat
    setpoint_offset: float = 0.25           # K above the plan: valve half open on it

    code, name = "M3", "Shift"

    def control(self, scenario: Scenario) -> Control:
        from .planner import follow_plans
        return follow_plans(self, scenario, super().control(scenario))
