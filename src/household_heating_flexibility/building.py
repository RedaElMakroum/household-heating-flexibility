"""Thermal model of a multi-apartment building.

Every apartment has a day zone (living room, south) and a night zone (bedroom,
north). Each zone is the resistance-capacitance network of the simple hourly
method of ISO 13790 with a heat capacity on the air node as well: a mass node, an
air node, and a surface node without heat capacity. The mass nodes of neighboring
zones are coupled through party walls, floor slabs, and the partition between the
day and the night zone.

Arrays over zones hold all day zones first and then all night zones. Apartment
``a`` sits at ``a = story * columns + column``, counted from the ground floor and
from the west, and its zones are ``a`` and ``a + n_apartments``.

Units: W, K, degC, m, J, and seconds unless a name says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RHO_CP_AIR = 1200.0          # J/(m3 K), volumetric heat capacity of air
H_MS = 9.1                   # W/(m2 K), mass to surface node (ISO 13790, 12.2.2)
H_IS = 3.45                  # W/(m2 K), surface to air node (ISO 13790, 7.2.2.2)
SURFACE_AREA_RATIO = 4.5     # total surface area per floor area (ISO 13790, 7.2.2.2)
AIR_SHARE = 0.3              # weight of the air in the operative temperature


@dataclass(frozen=True)
class Envelope:
    """U-values and material properties of a building.

    The default heat capacity, mass area ratio, and slab coupling are calibrated to an
    EnergyPlus model of a solid brick building from 1919 to 1944.
    """

    u_wall: float                           # W/(m2 K)
    u_window: float                         # W/(m2 K)
    u_roof: float                           # W/(m2 K)
    u_floor: float                          # W/(m2 K), floor above the cellar
    g_window: float                         # solar transmittance of the glazing
    air_change_rate: float                  # 1/h, infiltration and ventilation
    mass_heat_capacity: float = 1.1e6       # J/(K m2 floor area), mass node
    mass_area_ratio: float = 4.4            # effective mass area per floor area
    air_heat_capacity: float = 1.0e4        # J/(K m2 floor area), air node
    u_party_wall: float = 1.5               # W/(m2 K)
    slab_coupling: float = 2.0              # W/(K m2 floor area)
    partition_conductance: float = 30.0     # W/K, between day and night zone


@dataclass
class Building:
    """A block of ``columns`` x ``stories`` equal apartments behind one envelope.

    Apartments in the end columns have an exterior gable wall, those on the top story a
    roof, and those on the ground floor a floor above the cellar. All have a south and a
    north facade.
    """

    envelope: Envelope
    columns: int = 4
    stories: int = 4
    apartment_area: float = 50.0            # m2
    story_height: float = 3.2               # m
    apartment_width: float | None = None    # m along the facade; default: square
    window_share: float = 0.14              # share of each facade
    day_share: float = 0.55                 # day zone's share of the floor area

    # derived, one value per zone
    floor_area: np.ndarray = field(init=False)
    roof_area: np.ndarray = field(init=False)
    ground_area: np.ndarray = field(init=False)
    wall_area: dict = field(init=False)     # by orientation, without windows
    window_area: dict = field(init=False)   # by orientation
    h_outdoor: np.ndarray = field(init=False)   # mass node to outdoor air (walls, roof)
    h_ground: np.ndarray = field(init=False)    # mass node to ground
    h_window: np.ndarray = field(init=False)    # surface node to outdoor air
    h_air: np.ndarray = field(init=False)       # air node to outdoor air (air change)
    h_mass_surface: np.ndarray = field(init=False)
    h_surface_air: np.ndarray = field(init=False)
    c_mass: np.ndarray = field(init=False)
    c_air: np.ndarray = field(init=False)
    mass_coupling: np.ndarray = field(init=False)   # (zones, zones), between mass nodes

    def __post_init__(self):
        if self.columns < 1 or self.stories < 1:
            raise ValueError("a building needs at least one column and one story")
        env, n = self.envelope, self.n_apartments
        width = self.apartment_width or float(np.sqrt(self.apartment_area))
        depth = self.apartment_area / width
        column = np.tile(np.arange(self.columns), self.stories)
        story = np.repeat(np.arange(self.stories), self.columns)
        share = np.repeat([self.day_share, 1.0 - self.day_share], n)
        both = lambda per_apartment: np.tile(per_apartment, 2) * share

        facade, gable = width * self.story_height, depth * self.story_height
        day = np.repeat([1.0, 0.0], n)
        self.floor_area = self.apartment_area * share
        self.roof_area = both(self.apartment_area * (story == self.stories - 1))
        self.ground_area = both(self.apartment_area * (story == 0))
        self.window_area = {"S": self.window_share * facade * day,
                            "N": self.window_share * facade * (1.0 - day)}
        self.wall_area = {"S": (1.0 - self.window_share) * facade * day,
                          "N": (1.0 - self.window_share) * facade * (1.0 - day),
                          "W": both(gable * (column == 0)),
                          "E": both(gable * (column == self.columns - 1))}

        self.h_mass_surface = H_MS * env.mass_area_ratio * self.floor_area
        self.h_surface_air = H_IS * self.surface_area
        self.h_window = env.u_window * sum(self.window_area.values())
        self.h_air = RHO_CP_AIR * self.floor_area * self.story_height * env.air_change_rate / 3600.0
        self.c_mass = env.mass_heat_capacity * self.floor_area
        self.c_air = env.air_heat_capacity * self.floor_area

        # ISO 13790, 12.2.2: U A of the opaque parts is the link from the outside to the mass
        # node in series with the link from the mass to the surface node
        outdoor = env.u_wall * sum(self.wall_area.values()) + env.u_roof * self.roof_area
        ground = env.u_floor * self.ground_area
        total = outdoor + ground
        if np.any(total >= self.h_mass_surface):
            raise ValueError("opaque heat loss exceeds the mass to surface conductance of ISO 13790")
        series = 1.0 / (1.0 - total / self.h_mass_surface)
        self.h_outdoor, self.h_ground = outdoor * series, ground * series

        self.mass_coupling = np.zeros((2 * n, 2 * n))
        party = env.u_party_wall * gable * share
        slab = env.slab_coupling * self.floor_area
        for a in range(n):
            self._couple(a, a + n, env.partition_conductance)
            for zone in (a, a + n):
                if column[a] + 1 < self.columns:
                    self._couple(zone, zone + 1, party[zone])
                if story[a] + 1 < self.stories:
                    self._couple(zone, zone + self.columns, slab[zone])

    def _couple(self, i: int, j: int, conductance: float) -> None:
        self.mass_coupling[i, j] = self.mass_coupling[j, i] = conductance

    @property
    def n_apartments(self) -> int:
        return self.columns * self.stories

    @property
    def n_zones(self) -> int:
        return 2 * self.n_apartments

    @property
    def heated_area(self) -> float:
        return self.n_apartments * self.apartment_area

    @property
    def surface_area(self) -> np.ndarray:
        return SURFACE_AREA_RATIO * self.floor_area

    @property
    def mass_area(self) -> np.ndarray:
        return self.envelope.mass_area_ratio * self.floor_area

    def design_heat_loss(self, indoor: float = 20.0, outdoor: float = -12.0) -> np.ndarray:
        """Heat loss of each zone [W] at design conditions, neighbors heated."""
        return (self.h_outdoor + self.h_ground + self.h_window + self.h_air) * (indoor - outdoor)


@dataclass
class ZoneState:
    """Node temperatures of every zone [degC]."""

    mass: np.ndarray
    air: np.ndarray
    surface: np.ndarray

    @classmethod
    def uniform(cls, building: Building, temperature: float) -> ZoneState:
        return cls(*(np.full(building.n_zones, float(temperature)) for _ in range(3)))

    @property
    def operative(self) -> np.ndarray:
        return AIR_SHARE * self.air + (1.0 - AIR_SHARE) * self.surface


class NetworkCoefficients:
    """Heat balance of the mass and air nodes after eliminating the surface node.

    The surface node has no heat capacity, so its temperature follows from the mass, air, and
    outdoor temperatures and its gain. Inserting it leaves, for every zone,

        C_m dT_m/dt = k_mm T_m + k_ma T_a + f_m
        C_a dT_a/dt = k_ma T_m + k_aa T_a + f_a + Phi_radiator

    with the forcing terms from :meth:`forcing`. Couplings between mass nodes come on top.
    """

    def __init__(self, building: Building):
        ms, sa, w = building.h_mass_surface, building.h_surface_air, building.h_window
        self.ms, self.sa, self.w = ms, sa, w
        self.total = ms + w + sa
        self.k_mm = -ms * (w + sa) / self.total - building.h_outdoor - building.h_ground
        self.k_ma = ms * sa / self.total
        self.k_aa = -sa * (ms + w) / self.total - building.h_air
        self.mass_outdoor = ms * w / self.total + building.h_outdoor
        self.mass_ground = building.h_ground
        self.air_outdoor = sa * w / self.total + building.h_air
        # shares of the radiative gains that reach the mass and the surface node
        # (ISO 13790, Annex C.2)
        self.to_mass = building.mass_area / building.surface_area
        self.to_surface = 1.0 - self.to_mass - w / (H_MS * building.surface_area)

    def forcing(self, outdoor, ground, internal, solar):
        """(f_mass, f_air, surface gain) [W] per zone, without the radiator heat.

        ``internal`` and ``solar`` have the zones on the last axis; ``outdoor`` and ``ground``
        broadcast against them. Half of the internal gains go to the air, the rest and the solar
        gains to the surfaces and the mass.
        """
        radiative = 0.5 * internal + solar
        surface = self.to_surface * radiative
        f_mass = (self.mass_outdoor * outdoor + self.mass_ground * ground
                  + self.to_mass * radiative + self.ms / self.total * surface)
        f_air = self.air_outdoor * outdoor + 0.5 * internal + self.sa / self.total * surface
        return f_mass, f_air, surface

    def surface(self, mass, air, outdoor, gain):
        """Temperature of the surface node [degC]."""
        return (self.ms * mass + self.w * outdoor + self.sa * air + gain) / self.total


class ThermalModel:
    """Advances all zones of a building together with a Crank-Nicolson step of ``dt`` seconds."""

    def __init__(self, building: Building, dt: float):
        self.building, self.dt = building, dt
        self.coefficients = k = NetworkCoefficients(building)
        n = building.n_zones
        coupling = building.mass_coupling
        matrix = np.block([
            [np.diag(k.k_mm) + coupling - np.diag(coupling.sum(axis=1)), np.diag(k.k_ma)],
            [np.diag(k.k_ma), np.diag(k.k_aa)]])
        storage = np.diag(np.concatenate([building.c_mass, building.c_air]) / dt)
        implicit = np.linalg.inv(storage - 0.5 * matrix)
        self._transition = implicit @ (storage + 0.5 * matrix)
        self._input = implicit
        self._radiator = implicit[:, n:]
        self._n = n

    def prepare(self, outdoor, ground, internal, solar):
        """Forcing of a step with constant weather and gains, for :meth:`step`."""
        f_mass, f_air, gain = self.coefficients.forcing(outdoor, ground, internal, solar)
        return self._input @ np.concatenate([f_mass, f_air]), outdoor, gain

    def step(self, state: ZoneState, prepared, radiator: np.ndarray) -> ZoneState:
        """One step with the radiators giving ``radiator`` [W] to each zone."""
        forcing, outdoor, gain = prepared
        x = (self._transition @ np.concatenate([state.mass, state.air]) + forcing
             + self._radiator @ radiator)
        if not np.all(np.abs(x) < 100.0):          # also catches NaN
            raise FloatingPointError("zone temperatures left the range of -100 to 100 degC")
        mass, air = x[:self._n], x[self._n:]
        surface = self.coefficients.surface(0.5 * (mass + state.mass), 0.5 * (air + state.air),
                                            outdoor, gain)
        return ZoneState(mass, air, surface)
