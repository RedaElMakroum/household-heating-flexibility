"""Households and their time use.

A household is described by one weekday and one weekend diary. Each diary counts, for the 96
quarter hours from 04:00 to 04:00 of the next day, how many members are at home awake and how many
are at home asleep. Living rooms are in use while someone is at home and awake, bedrooms while
someone is asleep.

Diaries can come from any time-use survey. The package holds a few invented households
(``data/example_households.csv``) that show the format; replace them with your own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .building import Building
from .gains import INTERNAL_GAINS

SLOTS = 96                   # quarter hours in a day
DIARY_START_H = 4            # a diary runs from 04:00 to 04:00
HEAT_AWAKE = 70.0            # W, person awake at rest (ASHRAE Fundamentals)
HEAT_ASLEEP = 50.0           # W, person asleep
HEAT_BASE = 40.0             # W per apartment, appliances that are always on


@dataclass
class Households:
    """A set of households; diaries are arrays (households, 2, 96), weekday first."""

    name: np.ndarray
    type: np.ndarray
    weight: np.ndarray
    awake: np.ndarray                   # members at home and awake
    asleep: np.ndarray                  # members at home and asleep

    @classmethod
    def from_csv(cls, path: str | Path) -> Households:
        """Read a file with two rows per household (``day`` = weekday, weekend) and the columns
        household, type, weight, day, awake, asleep. The last two are strings of 96 digits, the
        number of members in each quarter hour from 04:00."""
        table = pd.read_csv(path, dtype=str, comment="#")
        names = table["household"].drop_duplicates().to_numpy()
        days = {day: table[table["day"] == day].set_index("household") for day in ("weekday", "weekend")}
        for day, rows in days.items():
            if not rows.index.is_unique or set(rows.index) != set(names):
                raise ValueError(f"every household needs exactly one {day} row")
        weekday, weekend = (days[d].loc[names] for d in ("weekday", "weekend"))

        def diary(column):
            for text in table[column]:
                if len(text) != SLOTS or not text.isdigit():
                    raise ValueError(f"{column}: a diary needs {SLOTS} digits")
            return np.array([[[int(c) for c in rows[column].iloc[i]] for rows in (weekday, weekend)]
                             for i in range(len(names))], dtype=np.int8)

        return cls(name=names, type=weekday["type"].to_numpy(str),
                   weight=np.array([float(w) for w in weekday["weight"]]), awake=diary("awake"), asleep=diary("asleep"))

    def __len__(self) -> int:
        return len(self.name)


@dataclass
class Occupancy:
    """Residents of every apartment over a simulation, arrays (steps, apartments)."""

    type: np.ndarray                    # household type per apartment
    household: np.ndarray               # position in Households per apartment
    members_awake: np.ndarray
    members_asleep: np.ndarray

    @property
    def awake(self) -> np.ndarray:
        return self.members_awake > 0

    @property
    def asleep(self) -> np.ndarray:
        return self.members_asleep > 0


def household_types(n_apartments: int, mix: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """Household type of every apartment: the mix rounded to whole apartments, in random order."""
    exact = np.array(list(mix.values())) * n_apartments
    count = np.floor(exact).astype(int)
    count[np.argsort(-(exact - count))[:n_apartments - count.sum()]] += 1
    return rng.permutation(np.repeat(list(mix), count))


def balanced_types(n_apartments: int, sample: int, mix: dict[str, float], seed: int = 0) -> np.ndarray:
    """Household types of sample ``sample`` (from 0) in a batch that spreads them over the building.

    Consecutive samples shift the same order of types by one apartment. Over ``n_apartments``
    samples, each type thus lives in each apartment as often as it occurs in the mix, so that
    differences between types do not come from where they live."""
    cycle, shift = divmod(sample, n_apartments)
    return np.roll(household_types(n_apartments, mix, np.random.default_rng([seed, n_apartments, cycle])),
                   shift)


def draw_occupancy(households: Households, types: np.ndarray, time: pd.DatetimeIndex,
                   rng: np.random.Generator, holidays=()) -> Occupancy:
    """Draw a household of the given type for every apartment, by weight, and repeat its weekday
    diary on every weekday and its weekend diary on weekends and ``holidays`` (ISO dates)."""
    day = (time - pd.Timedelta(hours=DIARY_START_H)).normalize()
    slot = ((time.hour - DIARY_START_H) % 24) * 4 + time.minute // 15
    weekend = ((day.day_of_week >= 5) | day.strftime("%Y-%m-%d").isin(list(holidays))).astype(int)
    awake, asleep = (np.zeros((len(time), len(types)), np.int8) for _ in range(2))
    drawn = np.zeros(len(types), int)
    for a, kind in enumerate(types):
        pool = np.flatnonzero(households.type == kind)
        if not len(pool):
            raise ValueError(f"no household of type {kind!r}")
        weight = households.weight[pool]
        drawn[a] = pool[rng.choice(len(pool), p=weight / weight.sum())]
        awake[:, a] = households.awake[drawn[a]][weekend, slot]
        asleep[:, a] = households.asleep[drawn[a]][weekend, slot]
    return Occupancy(type=np.asarray(types), household=drawn, members_awake=awake, members_asleep=asleep)


def internal_gains(building: Building, occupancy: Occupancy, activity_heat: float) -> np.ndarray:
    """Internal gains (steps, zones) [W] from the residents and their appliances.

    ``activity_heat`` [W] is released in the living room while anyone is awake, see
    :func:`calibrate_activity_heat`."""
    n = building.n_apartments
    day = (HEAT_BASE * building.day_share + HEAT_AWAKE * occupancy.members_awake
           + activity_heat * occupancy.awake)
    night = np.broadcast_to(HEAT_BASE * (1.0 - building.day_share) + HEAT_ASLEEP * occupancy.members_asleep,
                            (len(occupancy.members_asleep), n))
    return np.hstack([day, night])


def calibrate_activity_heat(households: Households, mix: dict[str, float], apartment_area: float,
                            gains_per_area: float = INTERNAL_GAINS) -> float:
    """Heat from activities [W] with which the mean gains over the household mix equal
    ``gains_per_area``, so constant and time-use occupancy bring the same heat on average."""
    people = active = 0.0
    for kind, share in mix.items():
        of_type = households.type == kind
        weight = households.weight[of_type] / households.weight[of_type].sum()
        mean = lambda x: float(weight @ x[of_type].reshape(of_type.sum(), -1).mean(axis=1))
        people += share * (HEAT_AWAKE * mean(households.awake) + HEAT_ASLEEP * mean(households.asleep))
        active += share * mean(households.awake > 0)
    return (gains_per_area * apartment_area - HEAT_BASE - people) / active
