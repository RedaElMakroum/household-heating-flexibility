"""The ready-made case S1 and S3 reproduces reference runs.

The reference comes from the research code this package was derived from. That code solved the plans of M3 with
Gurobi; the package uses HiGHS."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from household_heating_flexibility import case_study, event_spans, metrics, sharing, simulate

REFERENCE = Path(__file__).parent / "reference"
HOURLY = pd.read_csv(REFERENCE / "hourly.csv").set_index(["scenario", "measure"])
TOTALS = pd.read_csv(REFERENCE / "totals.csv").set_index(["scenario", "measure"])


@pytest.fixture(scope="module", params=["S1", "S3"])
def runs(request):
    return request.param, case_study.run(request.param)


@pytest.mark.parametrize("measure", ["M0", "M1", "M2", "M3"])
def test_simulation_matches_reference(runs, measure):
    scenario, results = runs
    result, reference = results[measure], HOURLY.loc[(scenario, measure)]
    hourly = result.substation_heat.reshape(-1, 4).mean(axis=1)
    living = result.living_room[:-1:4].mean(axis=1)
    np.testing.assert_allclose(hourly, reference["substation_heat_W"], atol=1.0)
    np.testing.assert_allclose(living, reference["mean_living_room_degC"], atol=1e-3)

    total = TOTALS.loc[(scenario, measure)]
    assert metrics.heat_use(result) == pytest.approx(total["heat_use_MWh"], rel=1e-5)
    assert metrics.operator_cost(result) == pytest.approx(total["operator_cost_EUR"], rel=1e-5)
    assert metrics.peak_load(result) == pytest.approx(total["peak_load_kW"], rel=1e-5)
    assert metrics.event_heat(result) == pytest.approx(total["event_heat_kWh"], rel=1e-5)


def test_events_of_the_study_period():
    scenario = case_study.scenario("S1")
    spans = event_spans(scenario.events[scenario.study_start:])
    assert len(spans) == 14
    assert sum(end - start for start, end in spans) / 4 == 167.5
    assert scenario.inputs.time[scenario.study_start] == pd.Timestamp(case_study.STUDY_START)


def test_renovated_building_keeps_the_heating_system():
    original, renovated = case_study.scenario("S1"), case_study.scenario("S3")
    assert original.heating.capacity == pytest.approx(86_545.75, abs=0.01)
    assert renovated.heating.capacity == original.heating.capacity


def test_sharing_schemes(runs):
    """All schemes but the flat tariff pass on the operator's cost reduction, no more and no less."""
    _, results = runs
    m0, m3 = results["M0"], results["M3"]
    saved = metrics.operator_cost(m0) - metrics.operator_cost(m3)
    loss = metrics.comfort_loss(m3, m0)
    for paid in (sharing.dynamic_tariff(m3, m0), sharing.equal_rebate(saved, 16),
                 sharing.comfort_rebate(saved, loss)):
        assert paid.sum() == pytest.approx(saved)
    avoided = metrics.heat_use(m0) - metrics.heat_use(m3)
    assert sharing.flat_tariff(m3, m0).sum() == pytest.approx(sharing.ENERGY_PRICE * avoided)


def test_load_reduction_adds_up(runs):
    _, results = runs
    m0, m2 = results["M0"], results["M2"]
    total = metrics.load_reduction(m2, m0)
    assert metrics.load_reduction_per_event(m2, m0).sum() == pytest.approx(total)
    change = 1e3 * (metrics.heat_use(m2) - metrics.heat_use(m0))
    assert metrics.load_increase(m2, m0) - total == pytest.approx(change)


def test_time_use_scenario_runs_with_the_invented_households():
    households = case_study.example_households()
    scenario = case_study.scenario("S2", households=households)
    runs = {name: simulate(scenario, measure) for name, measure in case_study.measures("S2").items()
            if name in ("M0", "M2")}
    assert metrics.load_reduction(runs["M2"], runs["M0"]) > 0
    violations = metrics.comfort_violations(runs["M0"], scenario.in_use)
    assert violations.shape == (16,) and (violations == 0).all()


def test_time_use_scenario_needs_households():
    with pytest.raises(ValueError, match="needs households"):
        case_study.scenario("S4")
