"""Central heat pump that feeds the heating loop in place of the substation.

The coefficient of performance (COP) falls with the temperature lift from the heat source to the
supply water. The curves are those of When2Heat (Ruhnau, Hirth, and Praktiknjo 2019, Scientific
Data 6, 189, https://doi.org/10.1038/s41597-019-0199-y), fitted to manufacturers' data and
corrected to field measurements.

The heat pump adjusts its output freely between zero and its capacity. Minimum load, start-up,
backup heaters, and domestic hot water are not modeled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# COP = a + b lift + c lift^2, coefficients of When2Heat (input/cop/cop_parameters.csv)
COP_CURVES = {"air": (6.08, -0.0941, 0.000464),
              "ground": (10.29, -0.2084, 0.001322),
              "water": (9.99, -0.2049, 0.001249)}
SMALLEST_LIFT = 15.0         # K, the curves are constant below


@dataclass(frozen=True)
class HeatPump:
    """Heat pump with outdoor air, the ground, or groundwater as its heat source."""

    source: str = "air"                 # "air", "ground", or "water"
    source_temperature: float = 5.0     # degC, for ground and water: 10 degC less 5 K at the heat exchanger
    field_factor: float = 0.85          # COP in the field over the COP in manufacturers' data
    supply_limit: float = 70.0          # degC, highest supply temperature

    def __post_init__(self):
        if self.source not in COP_CURVES:
            raise ValueError(f"source needs to be one of {', '.join(COP_CURVES)}")

    def cop(self, supply, outdoor):
        """Heat per electricity at a supply and an outdoor temperature [degC]."""
        a, b, c = COP_CURVES[self.source]
        source = outdoor if self.source == "air" else self.source_temperature
        lift = np.maximum(np.asarray(supply, float) - source, SMALLEST_LIFT)
        return self.field_factor * (a + b * lift + c * lift ** 2)
