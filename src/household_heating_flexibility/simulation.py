"""Simulation of a scenario under a demand response measure."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .building import ThermalModel, ZoneState
from .inputs import STEP_HOURS
from .measures import Baseline
from .scenario import Scenario

SUBSTEPS = 15                # the heating system and the zones advance in 1-min steps


@dataclass
class Result:
    """Time series of one simulation. Heat is the mean over each step; temperatures have one more
    entry than there are steps, the state at the start of each step and at the end of the last."""

    measure: str
    time: np.ndarray                    # local start of each step, datetime64
    study_start: int
    events: np.ndarray                  # bool per step
    heat_cost: np.ndarray               # EUR/MWh, see Scenario.heat_cost
    substation_heat: np.ndarray         # W, (steps,), from the substation or the heat pump
    radiator_heat: np.ndarray           # W, (steps, zones), from the radiators to the rooms
    water_heat: np.ndarray              # W, (steps, zones), from the water to the radiators
    supply: np.ndarray                  # degC, (steps + 1,)
    operative: np.ndarray               # degC, (steps + 1, zones)
    air: np.ndarray                     # degC, (steps + 1, zones)
    mass: np.ndarray                    # degC, (steps + 1, zones)
    radiator: np.ndarray                # degC, (steps + 1, zones)
    # with a heat pump only
    electricity: np.ndarray | None = None           # W, (steps,)
    electricity_price: np.ndarray | None = None     # EUR/MWh

    @property
    def n_apartments(self) -> int:
        return self.operative.shape[1] // 2

    @property
    def living_room(self) -> np.ndarray:
        """Operative temperature of the living rooms, (steps + 1, apartments)."""
        return self.operative[:, :self.n_apartments]

    @property
    def bedroom(self) -> np.ndarray:
        """Operative temperature of the bedrooms, (steps + 1, apartments)."""
        return self.operative[:, self.n_apartments:]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)
                                     if getattr(self, f.name) is not None})

    @classmethod
    def load(cls, path: str | Path) -> Result:
        with np.load(path) as data:
            values = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        values["measure"], values["study_start"] = str(values["measure"]), int(values["study_start"])
        return cls(**values)


def simulate(scenario: Scenario, measure=None) -> Result:
    """Run ``scenario`` with ``measure`` (default: the baseline M0)."""
    measure = measure or Baseline()
    control = measure.control(scenario)
    building, heating, inputs = scenario.building, scenario.heating, scenario.inputs
    steps, zones = len(inputs), building.n_zones
    dt = STEP_HOURS * 3600.0 / SUBSTEPS
    model = ThermalModel(building, dt)
    curve = heating.supply_setpoint(inputs.outdoor)

    state = ZoneState.uniform(building, scenario.living_setpoint)
    supply = float(curve[0])
    radiator = 0.5 * (state.air + supply)
    trace = {name: np.empty((steps + 1, zones)) for name in ("operative", "air", "mass", "radiator")}
    trace["supply"] = np.empty(steps + 1)
    heat = {name: np.zeros((steps, zones)) for name in ("radiator_heat", "water_heat")}
    substation, electricity = np.zeros(steps), np.zeros(steps)
    pump = heating.heat_pump

    def record(t):
        trace["operative"][t], trace["air"][t], trace["mass"][t] = state.operative, state.air, state.mass
        trace["radiator"][t], trace["supply"][t] = radiator, supply

    record(0)
    for t in range(steps):
        if control.before_step is not None:
            control.before_step(t, state)
        prepared = model.prepare(inputs.outdoor[t], scenario.ground_temperature,
                                 scenario.gains.internal[t], scenario.gains.solar[t])
        setpoint, band = control.setpoint[t], control.band[t]
        supply_setpoint = min(curve[t], control.supply_limit[t])
        for _ in range(SUBSTEPS):
            valve = np.clip((setpoint - state.operative) / band, 0.0, 1.0)
            inflow = heating.radiator_inflow(supply, radiator, state.air, valve)
            output = heating.radiator_output(radiator, state.air)
            radiator = radiator + dt * (inflow - output) / heating.radiator_heat_capacity
            supply, power = heating.loop_step(supply, supply_setpoint, float(inflow.sum()), dt)
            state = model.step(state, prepared, output)
            heat["water_heat"][t] += inflow
            heat["radiator_heat"][t] += output
            substation[t] += power
            if pump:
                electricity[t] += power / pump.cop(supply, inputs.outdoor[t])
        record(t + 1)
    return Result(measure=measure.code, time=inputs.time.to_numpy(), study_start=scenario.study_start,
                  events=scenario.events.copy(), heat_cost=scenario.heat_cost.copy(),
                  substation_heat=substation / SUBSTEPS,
                  electricity=electricity / SUBSTEPS if pump else None,
                  electricity_price=inputs.electricity_price.copy() if pump else None,
                  **{name: values / SUBSTEPS for name, values in heat.items()}, **trace)
