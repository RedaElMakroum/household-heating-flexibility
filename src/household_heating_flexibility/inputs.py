"""Weather, heat generation cost, and electricity price on one clock.

A time step is labeled by its start. Files carry UTC, and the model runs on local wall-clock
time because residents and tariffs follow it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

STEP_HOURS = 0.25            # length of a time step
STEPS_PER_HOUR = 4

COLUMNS = {"outdoor": "outdoor_temperature_degC", "global_horizontal": "ghi_W_per_m2",
           "direct_normal": "dni_W_per_m2", "diffuse_horizontal": "dhi_W_per_m2",
           "heat_cost": "heat_cost_EUR_per_MWh", "electricity_price": "electricity_price_EUR_per_MWh"}
OPTIONAL = ("heat_cost", "electricity_price")


@dataclass
class Inputs:
    """Time series of a simulation, one value per 15-min step.

    A substation needs the heat cost and a heat pump the electricity price; the other may be None."""

    time_utc: pd.DatetimeIndex          # naive, in UTC
    time: pd.DatetimeIndex              # naive, local wall clock
    outdoor: np.ndarray                 # degC
    global_horizontal: np.ndarray       # W/m2
    direct_normal: np.ndarray           # W/m2
    diffuse_horizontal: np.ndarray      # W/m2
    heat_cost: np.ndarray | None = None             # EUR/MWh, marginal heat generation cost
    electricity_price: np.ndarray | None = None     # EUR/MWh

    def __post_init__(self):
        n = len(self.time_utc)
        for f in fields(self)[2:]:
            if f.name in OPTIONAL and getattr(self, f.name) is None:
                continue
            values = np.asarray(getattr(self, f.name), float)
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError(f"{f.name}: needs {n} finite values, one per time step")
            setattr(self, f.name, values)
        if n > 1 and not (np.diff(self.time_utc.asi8) == np.diff(self.time_utc.asi8)[0]).all():
            raise ValueError("time steps are not evenly spaced")

    @classmethod
    def from_csv(cls, path: str | Path, timezone: str = "Europe/Vienna") -> Inputs:
        """Read a file with the columns ``time_utc`` (ISO 8601, start of the step) and those in
        :data:`COLUMNS`. The heat cost and the electricity price are optional."""
        table = pd.read_csv(path, dtype=str)            # float() below reads every digit exactly
        stamps = pd.DatetimeIndex(pd.to_datetime(table["time_utc"], utc=True))
        if len(stamps) > 1 and stamps[1] - stamps[0] != pd.Timedelta(hours=STEP_HOURS):
            raise ValueError("the model needs 15-min time steps")
        return cls(time_utc=stamps.tz_localize(None),
                   time=stamps.tz_convert(timezone).tz_localize(None),
                   **{name: np.array([float(x) for x in table[column]]) for name, column in COLUMNS.items()
                      if name not in OPTIONAL or column in table})

    def __len__(self) -> int:
        return len(self.time_utc)

    def index_of(self, local_time: str) -> int:
        """Position of the step that starts at ``local_time`` (wall clock)."""
        found = np.flatnonzero(self.time == pd.Timestamp(local_time))
        if not len(found):
            raise KeyError(f"no time step starts at {local_time}")
        return int(found[0])
