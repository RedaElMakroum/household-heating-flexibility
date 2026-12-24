"""Physics of the building and the heating system."""

import numpy as np
import pytest

from household_heating_flexibility import Building, HeatingSystem, case_study
from household_heating_flexibility.building import ThermalModel, ZoneState


@pytest.fixture
def building():
    return Building(case_study.ORIGINAL)


def test_geometry(building):
    assert building.n_apartments == 16 and building.n_zones == 32
    assert building.floor_area.sum() == pytest.approx(800.0)
    assert building.roof_area.sum() == building.ground_area.sum() == pytest.approx(200.0)
    facades = 2 * 16 * 50 ** 0.5 * 3.2
    assert sum(a.sum() for a in building.window_area.values()) == pytest.approx(0.14 * facades)
    walls = sum(a.sum() for a in building.wall_area.values())
    assert walls == pytest.approx(0.86 * facades + 2 * 4 * 50 ** 0.5 * 3.2)
    np.testing.assert_array_equal(building.mass_coupling, building.mass_coupling.T)


def test_design_heat_loss_is_symmetric(building):
    loss = building.design_heat_loss().reshape(2, 4, 4)         # day or night, story, column
    np.testing.assert_allclose(loss, loss[:, :, ::-1])
    assert loss[0, 0, 0] > loss[0, 0, 1] > loss[0, 1, 1]        # corner, ground floor, interior


@pytest.mark.parametrize("dt", [60.0, 900.0])
def test_energy_balance(building, dt):
    """Heat in minus heat out equals the change of the stored heat in every step."""
    rng = np.random.default_rng(0)
    n = building.n_zones
    state = ZoneState(*(rng.uniform(15.0, 24.0, n) for _ in range(3)))
    internal, solar, radiator = (rng.uniform(0.0, 800.0, n) for _ in range(3))
    outdoor, ground = -5.0, 10.0
    model = ThermalModel(building, dt)
    after = model.step(state, model.prepare(outdoor, ground, internal, solar), radiator)

    mass, air = 0.5 * (state.mass + after.mass), 0.5 * (state.air + after.air)
    stored = (building.c_mass * (after.mass - state.mass) + building.c_air * (after.air - state.air)).sum() / dt
    lost = (building.h_outdoor * (mass - outdoor) + building.h_ground * (mass - ground)
            + building.h_window * (after.surface - outdoor) + building.h_air * (air - outdoor)).sum()
    # ISO 13790, Annex C.2: a part of the radiative gains leaves through the windows at once
    k = model.coefficients
    radiative = 0.5 * internal + solar
    gains = (0.5 * internal + (k.to_mass + k.to_surface) * radiative + radiator).sum()
    assert stored == pytest.approx(gains - lost, rel=1e-9)


def test_design_heat_loss_is_enough(building):
    """Without gains, radiators at the design heat loss hold at least 20 degC in a design winter."""
    model = ThermalModel(building, 3600.0)
    none = np.zeros(building.n_zones)
    step = model.prepare(-12.0, -12.0, none, none)
    state = ZoneState.uniform(building, 20.0)
    for _ in range(5000):
        state = model.step(state, step, building.design_heat_loss())
    assert 20.0 < state.operative.mean() < 23.0


def test_radiators_stop_when_the_valve_closes_and_the_water_cools(building):
    heating = HeatingSystem.sized_for(building)
    n = building.n_zones
    room, water = np.full(n, 20.0), np.full(n, 60.0)
    assert (heating.radiator_inflow(80.0, water, room, np.zeros(n)) == 0).all()
    assert (heating.radiator_output(water, room) > 0).all()
    assert (heating.radiator_output(room, room) == 0).all()


def test_heating_curve(building):
    heating = HeatingSystem.sized_for(building)
    np.testing.assert_allclose(heating.supply_setpoint([-20.0, -12.0, 2.0, 16.0, 25.0]), [90, 90, 76.5, 63, 63])


def test_loop_never_exceeds_the_substation(building):
    heating = HeatingSystem.sized_for(building)
    _, heat = heating.loop_step(supply=20.0, setpoint=90.0, draw=2e5, dt=60.0)
    assert heat == heating.capacity
    _, heat = heating.loop_step(supply=80.0, setpoint=60.0, draw=0.0, dt=60.0)
    assert heat == 0.0


def test_impossible_building():
    with pytest.raises(ValueError):
        Building(case_study.ORIGINAL, columns=0)
