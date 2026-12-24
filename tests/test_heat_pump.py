"""Central heat pump in place of the substation."""

import dataclasses

import numpy as np
import pytest

from household_heating_flexibility import (
    LOW_TEMPERATURE,
    Building,
    Cap,
    HeatingSystem,
    HeatPump,
    Inputs,
    Result,
    Scenario,
    Shed,
    Shift,
    case_study,
    find_events,
    metrics,
    simulate,
)


def test_cop_by_hand():
    # When2Heat curves at a lift of 45 K, times 0.85
    assert HeatPump("air").cop(45.0, 0.0) == pytest.approx(0.85 * (6.08 - 0.0941 * 45 + 0.000464 * 45 ** 2))
    assert HeatPump("ground").cop(50.0, -10.0) == pytest.approx(0.85 * (10.29 - 0.2084 * 45 + 0.001322 * 45 ** 2))


@pytest.mark.parametrize("source", ["air", "ground", "water"])
def test_cop_falls_with_the_supply_temperature(source):
    cop = HeatPump(source).cop(np.arange(25.0, 71.0), outdoor=-12.0)
    assert (np.diff(cop) < 0).all() and cop.min() > 1.0


def test_unknown_source():
    with pytest.raises(ValueError, match="air"):
        HeatPump("sea")


def test_heating_curve_within_reach_of_the_heat_pump():
    with pytest.raises(ValueError, match="only reaches"):
        HeatingSystem.sized_for(Building(case_study.RENOVATED), heat_pump=HeatPump())


def test_low_temperature_radiators_cover_the_design_heat_loss():
    building = Building(case_study.RENOVATED)
    heating = HeatingSystem.sized_for(building, LOW_TEMPERATURE)
    mean_water = LOW_TEMPERATURE.supply_max - 0.5 * LOW_TEMPERATURE.water_drop
    np.testing.assert_allclose(heating.radiator_output(mean_water, 20.0), 1.15 * building.design_heat_loss())


@pytest.fixture(scope="module")
def scenario():
    """S3 with a heat pump, from 3 to 8 January, and events from the electricity price."""
    case = case_study.scenario("S3")
    n, start = 5 * 96, case.study_start
    inputs = Inputs(**{f.name: getattr(case.inputs, f.name)[:n] for f in dataclasses.fields(Inputs)})
    gains = dataclasses.replace(case.gains, internal=case.gains.internal[:n], solar=case.gains.solar[:n])
    inputs.heat_cost = None
    return dataclasses.replace(
        case, inputs=inputs, gains=gains, events=find_events(inputs.electricity_price, start),
        heating=HeatingSystem.sized_for(case.building, LOW_TEMPERATURE, HeatPump()))


@pytest.fixture(scope="module")
def runs(scenario):
    return {m.code if m else "M0": simulate(scenario, m) for m in (None, Cap(35.0), Shed(), Shift())}


def test_heat_pump_keeps_the_rooms_warm(runs):
    assert metrics.coldest_living_room(runs["M0"]) > 19.0


def test_electricity_and_cost(runs):
    m0 = runs["M0"]
    assert 2.0 < metrics.mean_cop(m0) < 4.0
    np.testing.assert_array_equal(m0.electricity > 0, m0.substation_heat > 0)
    study = slice(m0.study_start, None)
    cost = (m0.electricity * m0.electricity_price)[study].sum() * 0.25 / 1e6
    assert metrics.operator_cost(m0) == pytest.approx(cost)
    # the cost of heat that the plans of M3 use is close to what the heat costs
    assert (m0.heat_cost * m0.substation_heat)[study].sum() * 0.25 / 1e6 == pytest.approx(cost, rel=0.03)


def test_measures_avoid_electricity_and_cost(runs):
    for code in ("M1", "M2", "M3"):
        assert metrics.electricity_reduction(runs[code], runs["M0"]) > 0
        assert metrics.operator_cost(runs[code]) < metrics.operator_cost(runs["M0"])


def test_saved_runs_keep_the_electricity(runs, tmp_path):
    runs["M0"].save(tmp_path / "run.npz")
    np.testing.assert_array_equal(Result.load(tmp_path / "run.npz").electricity, runs["M0"].electricity)


def test_price_and_cost_are_only_needed_where_used(scenario):
    with pytest.raises(ValueError, match="heat_cost"):
        dataclasses.replace(scenario, heating=HeatingSystem.sized_for(scenario.building))
    without = dataclasses.replace(scenario.inputs, electricity_price=None)
    with pytest.raises(ValueError, match="electricity_price"):
        dataclasses.replace(scenario, inputs=without)


def test_district_heating_has_no_electricity():
    case = case_study.scenario("S3")
    assert isinstance(case, Scenario) and case.heating.heat_pump is None
    np.testing.assert_array_equal(case.heat_cost, case.inputs.heat_cost)
