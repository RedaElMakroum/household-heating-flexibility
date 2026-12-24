"""Heating system from the substation to the radiators.

The substation charges a loop that supplies one radiator per zone. A weather-compensated
heating curve sets the supply temperature, a proportional valve sets the water flow through
each radiator, and the radiator heats the room after EN 442. The loop and the radiators store
heat, so a radiator keeps heating the room after its valve closes. A central heat pump can take
the place of the substation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .building import Building
from .heat_pump import HeatPump

RHO_CP_WATER = 4.186e6       # J/(m3 K)
C_IRON = 450.0               # J/(kg K)


@dataclass(frozen=True)
class HeatingParameters:
    """Design values of the heating system."""

    supply_max: float = 90.0            # degC, supply at the design outdoor temperature
    supply_min: float = 63.0            # degC, supply at the heating threshold
    outdoor_design: float = -12.0       # degC
    outdoor_threshold: float = 16.0     # degC
    indoor_design: float = 20.0         # degC
    substation_band: float = 2.0        # K, full power this far below the heating curve
    loop_litres_per_kw: float = 4.0     # water in the pipes and the heat exchanger
    radiator_margin: float = 1.15       # radiator size over design heat loss
    radiator_exponent: float = 1.3      # EN 442
    rated_difference: float = 60.0      # K, mean water to room at rated output
    water_drop: float = 20.0            # K, supply to return at rated output
    radiator_litres_per_kw: float = 10.0
    radiator_iron_per_kw: float = 60.0  # kg


# Larger radiators that heat the building with water at 55 degC on the design day, for a heat pump.
# At half the temperature difference a radiator needs 2^1.3 times the size, and with it the water
# and the iron.
LOW_TEMPERATURE = HeatingParameters(supply_max=55.0, supply_min=35.0, rated_difference=30.0, water_drop=10.0,
                                    radiator_litres_per_kw=24.6, radiator_iron_per_kw=148.0)


@dataclass
class HeatingSystem:
    """Substation or heat pump, loop, and radiators of a building; size them with :meth:`sized_for`."""

    parameters: HeatingParameters
    capacity: float              # W, substation or heat pump
    loop_heat_capacity: float    # J/K
    radiator_constant: np.ndarray       # W/K^n per zone
    radiator_flow: np.ndarray           # W/K per zone, 2 m c_p at rated flow
    radiator_heat_capacity: np.ndarray  # J/K per zone
    heat_pump: HeatPump | None = None   # None: a substation

    def __post_init__(self):
        if self.heat_pump and self.parameters.supply_max > self.heat_pump.supply_limit:
            raise ValueError(f"the heating curve goes up to {self.parameters.supply_max} degC, but the heat pump "
                             f"only reaches {self.heat_pump.supply_limit} degC; see LOW_TEMPERATURE")

    @classmethod
    def sized_for(cls, building: Building,
                  parameters: HeatingParameters = HeatingParameters(),
                  heat_pump: HeatPump | None = None) -> HeatingSystem:
        """Radiators for each zone's design heat loss plus a margin, and a substation or heat pump
        for the design heat loss of the building. A renovated building that keeps its radiators takes the
        system sized for the building before the renovation."""
        p = parameters
        loss = building.design_heat_loss(p.indoor_design, p.outdoor_design)
        rated = p.radiator_margin * loss
        kw = rated / 1e3
        return cls(
            parameters=p,
            capacity=float(loss.sum()),
            loop_heat_capacity=p.loop_litres_per_kw * float(kw.sum()) / 1e3 * RHO_CP_WATER,
            radiator_constant=rated / p.rated_difference ** p.radiator_exponent,
            radiator_flow=2.0 * rated / p.water_drop,
            radiator_heat_capacity=kw * (p.radiator_litres_per_kw / 1e3 * RHO_CP_WATER
                                         + p.radiator_iron_per_kw * C_IRON),
            heat_pump=heat_pump)

    def supply_setpoint(self, outdoor) -> np.ndarray:
        """Heating curve: supply temperature [degC] for outdoor temperatures [degC]."""
        p = self.parameters
        cold = (p.outdoor_threshold - np.asarray(outdoor, float)) / (p.outdoor_threshold - p.outdoor_design)
        return p.supply_min + np.clip(cold, 0.0, 1.0) * (p.supply_max - p.supply_min)

    def radiator_output(self, water, air) -> np.ndarray:
        """Heat from radiators at mean water temperature ``water`` to rooms at ``air`` [W]."""
        difference = np.maximum(water - air, 0.0)
        return self.radiator_constant * difference ** self.parameters.radiator_exponent

    def radiator_inflow(self, supply: float, radiator, air, valve) -> np.ndarray:
        """Heat the water brings into the radiators at valve opening ``valve`` (0 to 1) [W].

        The return water cannot leave colder than the room, which limits the drop."""
        drop = np.minimum(supply - radiator, 0.5 * (supply - air))
        return valve * self.radiator_flow * np.maximum(drop, 0.0)

    def loop_step(self, supply: float, setpoint: float, draw: float, dt: float) -> tuple[float, float]:
        """Supply temperature after ``dt`` seconds and the heat of the substation or heat pump [W].

        The power rises linearly to its capacity as the supply temperature falls to
        ``substation_band`` below the setpoint. The loop reacts within a minute, so the step is
        implicit."""
        gain = dt * self.capacity / (self.parameters.substation_band * self.loop_heat_capacity)
        ahead = (supply + gain * setpoint - dt * draw / self.loop_heat_capacity) / (1.0 + gain)
        share = min(1.0, max(0.0, (setpoint - ahead) / self.parameters.substation_band))
        heat = self.capacity * share
        return supply + dt * (heat - draw) / self.loop_heat_capacity, heat
