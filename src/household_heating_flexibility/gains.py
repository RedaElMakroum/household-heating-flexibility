"""Solar and internal heat gains of the zones."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .building import Building
from .inputs import Inputs

GLAZED_SHARE = 0.7           # of a window opening (TABULA)
SHADING = 0.6                # by surrounding buildings and fixtures (TABULA)
NON_NORMAL = 0.9             # incidence on the glazing (ISO 13790, 11.4.2)
ABSORPTANCE = 0.6            # solar absorptance of walls and roof (ISO 52016-1)
R_SURFACE = 0.04             # m2 K/W, external surface resistance (ISO 6946)
H_RADIATIVE = 4.5            # W/(m2 K), external radiative coefficient (ISO 13790)
SKY_DIFFERENCE = 11.0        # K, outdoor air to sky (ISO 13790)
ALBEDO = 0.2
INTERNAL_GAINS = 3.0         # W/m2 (TABULA)

# (azimuth from north, tilt) in degrees
SURFACES = {"S": (180.0, 90.0), "E": (90.0, 90.0), "N": (0.0, 90.0), "W": (270.0, 90.0),
            "roof": (0.0, 0.0)}


@dataclass
class Gains:
    """Heat gains per step and zone [W], arrays (steps, zones)."""

    internal: np.ndarray
    solar: np.ndarray

    def with_internal(self, internal: np.ndarray) -> Gains:
        return replace(self, internal=np.broadcast_to(internal, self.solar.shape))


def sun_position(time: pd.DatetimeIndex, latitude: float, longitude: float, utc_offset: float):
    """Zenith and azimuth (from north, clockwise) in degrees at standard time ``time``."""
    day = time.day_of_year.to_numpy()
    hour = (time.hour + time.minute / 60.0 + time.second / 3600.0).to_numpy()
    g = 2 * np.pi / 365.0 * (day - 1 + (hour - 12) / 24)
    equation_of_time = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                                 - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    declination = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
                   - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
                   - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    solar_time = hour * 60 + equation_of_time + 4 * longitude - 60 * utc_offset      # minutes
    angle = np.radians(solar_time / 4 - 180)
    phi = np.radians(latitude)
    cos_zenith = np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(angle)
    zenith = np.arccos(np.clip(cos_zenith, -1, 1))
    azimuth = np.degrees(np.arctan2(np.sin(angle), np.cos(angle) * np.sin(phi)
                                    - np.tan(declination) * np.cos(phi))) + 180
    return np.degrees(zenith), azimuth % 360


def extraterrestrial_normal(time: pd.DatetimeIndex) -> np.ndarray:
    """Extraterrestrial irradiance normal to the beam [W/m2]."""
    b = 2 * np.pi * time.day_of_year.to_numpy() / 365.0
    return 1361.0 * (1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b)
                     + 0.000719 * np.cos(2 * b) + 0.000077 * np.sin(2 * b))


def surface_irradiance(inputs: Inputs, latitude: float, longitude: float, utc_offset: float,
                       averaging: str = "1h") -> dict[str, np.ndarray]:
    """Irradiance on the facades and the roof per step [W/m2], after Hay and Davies (1980).

    ``averaging``: the interval over which the weather data averages the irradiance. The sun is
    placed at the middle of the interval that contains each step."""
    middle = inputs.time_utc.floor(averaging) + pd.Timedelta(averaging) / 2
    time = middle + pd.Timedelta(hours=utc_offset)
    zenith, azimuth = sun_position(time, latitude, longitude, utc_offset)
    extra = extraterrestrial_normal(time)
    direct, diffuse = inputs.direct_normal, inputs.diffuse_horizontal
    cos_zenith = np.cos(np.radians(zenith))
    up = cos_zenith > 0.065                          # sun more than about 4 degrees high
    anisotropy = np.where(up, direct / extra, 0.0)
    out = {}
    for name, (surface_azimuth, tilt) in SURFACES.items():
        z, t = np.radians(zenith), np.radians(tilt)
        cos_incidence = np.clip(np.cos(z) * np.cos(t) + np.sin(z) * np.sin(t)
                                * np.cos(np.radians(azimuth - surface_azimuth)), 0, None)
        beam = np.where(up, direct * cos_incidence, 0.0)
        ratio = np.where(up, cos_incidence / np.maximum(cos_zenith, 0.065), 0.0)
        sky = diffuse * ((1 - anisotropy) * (1 + np.cos(t)) / 2 + anisotropy * ratio)
        ground = inputs.global_horizontal * ALBEDO * (1 - np.cos(t)) / 2
        out[name] = beam + sky + ground
    return out


def solar_gains(building: Building, irradiance: dict[str, np.ndarray],
                sky_difference: float = SKY_DIFFERENCE, wall_shading: float = SHADING) -> np.ndarray:
    """Solar gains through windows and opaque surfaces minus the radiation to the sky [W],
    array (steps, zones). ``irradiance`` comes from :func:`surface_irradiance`."""
    env = building.envelope
    window = env.g_window * GLAZED_SHARE * SHADING * NON_NORMAL
    opaque = ABSORPTANCE * R_SURFACE
    gains = opaque * env.u_roof * np.outer(irradiance["roof"], building.roof_area)
    for side, area in building.window_area.items():
        gains += window * np.outer(irradiance[side], area)
    for side, area in building.wall_area.items():
        gains += opaque * env.u_wall * wall_shading * np.outer(irradiance[side], area)
    vertical = (env.u_wall * sum(building.wall_area.values())
                + env.u_window * sum(building.window_area.values()))
    sky = R_SURFACE * H_RADIATIVE * sky_difference * (0.5 * vertical + env.u_roof * building.roof_area)
    return gains - sky


def constant_occupancy(building: Building, solar: np.ndarray,
                       internal_per_area: float = INTERNAL_GAINS) -> Gains:
    """Gains with constant internal gains per floor area [W/m2]."""
    internal = np.broadcast_to(internal_per_area * building.floor_area, solar.shape)
    return Gains(internal=internal, solar=solar)
