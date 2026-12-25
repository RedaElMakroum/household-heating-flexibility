"""household-heating-flexibility: Simulation of household-level demand response in district-heated apartment buildings.

Simulates the rooms, the radiators, and the central heat supply (a district heating substation or a
heat pump) of a multi-apartment building and compares demand response measures by their flexibility,
their cost, and the comfort of the residents.
"""

from . import case_study, metrics, sharing
from .building import Building, Envelope
from .events import event_spans, find_events
from .gains import Gains, constant_occupancy, solar_gains, surface_irradiance
from .heat_pump import HeatPump
from .heating import LOW_TEMPERATURE, HeatingParameters, HeatingSystem
from .inputs import Inputs
from .measures import Baseline, Cap, Control, Shed, Shift
from .occupancy import Households, Occupancy
from .scenario import Scenario
from .simulation import Result, simulate

__version__ = "0.1.1"

__all__ = ["LOW_TEMPERATURE", "Baseline", "Building", "Cap", "Control", "Envelope", "Gains", "HeatPump",
           "HeatingParameters", "HeatingSystem", "Households", "Inputs", "Occupancy", "Result", "Scenario", "Shed",
           "Shift", "case_study", "constant_occupancy", "event_spans", "find_events", "metrics", "sharing",
           "simulate", "solar_gains", "surface_irradiance"]
