"""A ready-made case: a Viennese apartment block from 1919 to 1944 (TABULA AT.N.AB.02), 5 to 18 January 2026.

    S1  original envelope,   constant occupancy
    S2  original envelope,   time-use occupancy
    S3  renovated envelope,  constant occupancy
    S4  renovated envelope,  time-use occupancy

The building has 16 apartments on four stories. The renovated building keeps the radiators and the
substation of the original one.
"""

from __future__ import annotations

from importlib import resources

import numpy as np

from .building import Building, Envelope
from .events import find_events
from .gains import constant_occupancy, solar_gains, surface_irradiance
from .heating import HeatingSystem
from .inputs import Inputs
from .measures import Baseline, Cap, Shed, Shift
from .occupancy import Households, Occupancy, balanced_types, calibrate_activity_heat, draw_occupancy, internal_gains
from .scenario import Scenario
from .simulation import Result, simulate

ORIGINAL = Envelope(u_wall=1.90, u_window=2.20, u_roof=0.80, u_floor=0.71, g_window=0.75,
                    air_change_rate=0.625)
RENOVATED = Envelope(u_wall=0.35, u_window=1.40, u_roof=0.20, u_floor=0.40, g_window=0.60,
                     air_change_rate=0.46875)
ENVELOPES = {"original": ORIGINAL, "renovated": RENOVATED}

# valve dials (living room, bedroom) at which rooms settle at 20 and 18 degC in M0
SETPOINTS = {"original": (20.54, 18.4), "renovated": (20.12, 18.1)}
# lowest supply temperature cap that keeps every living room at 18 degC, in steps of 5 K
CAPS = {"original": 65.0, "renovated": 30.0}

SCENARIOS = {"S1": ("original", "constant"), "S2": ("original", "time-use"),
             "S3": ("renovated", "constant"), "S4": ("renovated", "time-use")}

# Vienna Hohe Warte
LATITUDE, LONGITUDE, UTC_OFFSET = 48.25, 16.36, 1.0
# The inputs start on 3 January for the warm-up. The study period counts from four hours before
# midnight on 5 January, so that the heat M3 stores for the event at 00:30 is included.
STUDY_START = "2026-01-04T20:00"
HOLIDAYS = ("2026-01-06",)

# household types in Austrian municipal housing (EU-SILC 2020)
HOUSEHOLD_MIX = {"retired_single": 0.18, "retired_couple": 0.07, "working_single": 0.17,
                 "working_adults": 0.15, "family": 0.28, "other": 0.15}
_FIRST_SEED = 5


def data_file(name: str):
    """Path of a data file that ships with the package."""
    return resources.files("household_heating_flexibility") / "data" / name


def load_inputs() -> Inputs:
    """Weather, heat generation cost, and day-ahead electricity price in Vienna from 3 to 18 January 2026."""
    return Inputs.from_csv(data_file("vienna_january_2026.csv"))


def example_households() -> Households:
    """Twelve invented households, two of each type. They are not survey data."""
    return Households.from_csv(data_file("example_households.csv"))


def residents(households: Households, sample: int = 0, apartments: int = 16) -> Occupancy:
    """Household sample ``sample`` (from 0): the residents of every apartment over the simulation."""
    types = balanced_types(apartments, sample, HOUSEHOLD_MIX, seed=_FIRST_SEED)
    return draw_occupancy(households, types, load_inputs().time,
                          np.random.default_rng(_FIRST_SEED + sample), HOLIDAYS)


def scenario(code: str, households: Households | None = None, sample: int = 0,
             activity_heat: float | None = None) -> Scenario:
    """Scenario S1 to S4. S2 and S4 need ``households``; ``sample`` picks one of the samples of
    :func:`residents`. ``activity_heat`` [W] is calibrated to the households by default."""
    envelope, occupancy = SCENARIOS[code]
    if occupancy == "time-use" and households is None:
        raise ValueError(f"{code} needs households, for example case_study.example_households()")
    inputs = load_inputs()
    study_start = inputs.index_of(STUDY_START)
    building = Building(ENVELOPES[envelope])
    irradiance = surface_irradiance(inputs, LATITUDE, LONGITUDE, UTC_OFFSET)
    gains = constant_occupancy(building, solar_gains(building, irradiance))
    living, bedroom = SETPOINTS[envelope]
    settings = dict(building=building, heating=HeatingSystem.sized_for(Building(ORIGINAL)), inputs=inputs,
                    gains=gains, events=find_events(inputs.heat_cost, study_start),
                    living_setpoint=living, bedroom_setpoint=bedroom, study_start=study_start)
    if occupancy == "time-use":
        if activity_heat is None:
            activity_heat = calibrate_activity_heat(households, HOUSEHOLD_MIX, building.apartment_area)
        home = residents(households, sample, building.n_apartments)
        # the valve heads know who is at home, but the plans of M3 assume constant gains
        settings |= dict(gains=gains.with_internal(internal_gains(building, home, activity_heat)),
                         planning_gains=gains, awake=home.awake, asleep=home.asleep)
    return Scenario(**settings)


def measures(code: str) -> dict:
    """The measures M0 to M3 with the settings of this case for scenario ``code``."""
    envelope, _ = SCENARIOS[code]
    return {m.code: m for m in (Baseline(), Cap(CAPS[envelope]), Shed(), Shift())}


def run(code: str, **kwargs) -> dict[str, Result]:
    """Simulate a scenario with M0 to M3; ``kwargs`` go to :func:`scenario`."""
    case = scenario(code, **kwargs)
    return {name: simulate(case, measure) for name, measure in measures(code).items()}
