"""A scenario bundles everything a simulation needs except the demand response measure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .building import Building
from .gains import Gains
from .heating import HeatingSystem
from .inputs import Inputs


@dataclass
class Scenario:
    """A building with its heating system, residents, weather, heat cost, and events."""

    building: Building
    heating: HeatingSystem
    inputs: Inputs
    gains: Gains
    events: np.ndarray                      # bool per step, from events.find_events
    living_setpoint: float = 20.5           # degC, valve dial of the living rooms
    bedroom_setpoint: float = 18.4          # degC, valve dial of the bedrooms
    study_start: int = 0                    # first step of the study period, after the warm-up
    ground_temperature: float = 10.0        # degC
    # residents at home, arrays (steps, apartments) of bool; None: every room is always in use
    awake: np.ndarray | None = None
    asleep: np.ndarray | None = None
    # what the plans of M3 assume about the gains; None: the actual gains
    planning_gains: Gains | None = None

    def __post_init__(self):
        steps, zones = len(self.inputs), self.building.n_zones
        self.events = np.asarray(self.events, bool)
        if self.events.shape != (steps,):
            raise ValueError("events needs one value per time step")
        needed = "electricity_price" if self.heating.heat_pump else "heat_cost"
        if getattr(self.inputs, needed) is None:
            raise ValueError(f"this heating system needs inputs with {needed}")
        for name in ("gains", "planning_gains"):
            g = getattr(self, name)
            if g is not None and not (g.internal.shape == g.solar.shape == (steps, zones)):
                raise ValueError(f"{name} needs arrays of shape (steps, zones) = {(steps, zones)}")
        if (self.awake is None) != (self.asleep is None):
            raise ValueError("give both awake and asleep, or neither")
        if self.awake is not None:
            self.awake, self.asleep = np.asarray(self.awake, bool), np.asarray(self.asleep, bool)
            if not self.awake.shape == self.asleep.shape == (steps, self.building.n_apartments):
                raise ValueError("awake and asleep need shape (steps, apartments)")

    @property
    def heat_cost(self) -> np.ndarray:
        """Cost of heat per step [EUR/MWh]. For a heat pump, the electricity price over the COP on the
        heating curve."""
        pump, inputs = self.heating.heat_pump, self.inputs
        if pump is None:
            return inputs.heat_cost
        return inputs.electricity_price / pump.cop(self.heating.supply_setpoint(inputs.outdoor), inputs.outdoor)

    @property
    def in_use(self) -> np.ndarray | None:
        """Rooms in use per step and zone: living rooms while anyone is home and awake, bedrooms
        while anyone is asleep. None without time-use data."""
        return None if self.awake is None else np.hstack([self.awake, self.asleep])
