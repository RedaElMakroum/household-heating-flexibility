"""Events, households, plans, and metrics."""

import numpy as np
import pandas as pd
import pytest

from household_heating_flexibility import (
    Building,
    Households,
    Inputs,
    Result,
    case_study,
    event_spans,
    find_events,
    metrics,
    sharing,
)
from household_heating_flexibility.building import NetworkCoefficients, ZoneState
from household_heating_flexibility.occupancy import (
    balanced_types,
    calibrate_activity_heat,
    draw_occupancy,
    internal_gains,
)
from household_heating_flexibility.planner import ApartmentModel, comfort_floor, planning_windows


def test_events_take_whole_plateaus_and_bridge_short_gaps():
    cost = np.full(96, 20.0)
    cost[20:31], cost[34:43] = 55.0, 54.8          # one plateau with a gap of 45 min
    cost[60] = 55.0                                # a single step is too short
    assert event_spans(find_events(cost)) == [(20, 43)]


def test_event_spans_at_the_edges():
    assert event_spans([True, False, True, True]) == [(0, 1), (2, 4)]
    assert event_spans([False, False]) == []


@pytest.fixture(scope="module")
def households():
    return case_study.example_households()


def test_example_households_are_complete(households):
    assert set(households.type) == set(case_study.HOUSEHOLD_MIX)
    at_home = households.awake + households.asleep
    assert at_home.shape == (12, 2, 96) and at_home.min() >= 0 and at_home.max() <= 4


def test_every_type_lives_everywhere_equally_often():
    samples = np.array([balanced_types(16, s, case_study.HOUSEHOLD_MIX) for s in range(16)])
    for kind in case_study.HOUSEHOLD_MIX:
        assert len(set((samples == kind).sum(axis=0))) == 1


def test_diaries_follow_the_calendar(households):
    time = pd.date_range("2026-01-02T00:00", "2026-01-07T23:45", freq="15min")
    home = draw_occupancy(households, np.array(["working_single"]), time, np.random.default_rng(0), ["2026-01-06"])
    h = home.household[0]
    noon = lambda day: home.members_awake[time == f"{day}T12:00", 0][0]
    slot = (12 - 4) * 4
    weekday, weekend = households.awake[h, :, slot]
    assert [noon(f"2026-01-0{d}") for d in (2, 3, 4, 5, 6, 7)] == [weekday, weekend, weekend, weekday, weekend, weekday]
    # the first hours of Saturday still belong to Friday's diary
    assert home.members_asleep[time == "2026-01-03T03:45", 0][0] == households.asleep[h, 0, 95]


def test_activity_heat_keeps_the_mean_gains(households):
    mix, building = case_study.HOUSEHOLD_MIX, Building(case_study.ORIGINAL)
    heat = calibrate_activity_heat(households, mix, 50.0)
    time = pd.date_range("2026-01-05T04:00", periods=96, freq="15min")
    mean = 0.0
    for kind, share in mix.items():
        for day in range(2):
            for i in np.flatnonzero(households.type == kind):
                one = Households(households.name[[i]], households.type[[i]], households.weight[[i]],
                                 households.awake[[i]][:, [day, day]], households.asleep[[i]][:, [day, day]])
                home = draw_occupancy(one, np.repeat(kind, 16), time, np.random.default_rng(0))
                mean += share / 4 * internal_gains(building, home, heat).sum() / 96 / 16
    assert mean == pytest.approx(150.0)             # 3 W/m2 on 50 m2


def test_household_file_is_checked(tmp_path):
    path = tmp_path / "households.csv"
    row = "a,other,1,{},{},{}\n"
    path.write_text("household,type,weight,day,awake,asleep\n" + row.format("weekday", "0" * 96, "1" * 96))
    with pytest.raises(ValueError, match="weekend"):
        Households.from_csv(path)
    path.write_text(path.read_text() + row.format("weekend", "0" * 95, "1" * 96))
    with pytest.raises(ValueError, match="96 digits"):
        Households.from_csv(path)


def test_inputs_are_checked(tmp_path):
    path = tmp_path / "inputs.csv"
    table = pd.read_csv(case_study.data_file("vienna_january_2026.csv"))
    table.iloc[::4].to_csv(path, index=False)
    with pytest.raises(ValueError, match="15-min"):
        Inputs.from_csv(path)
    table.loc[3, "heat_cost_EUR_per_MWh"] = np.nan
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="finite"):
        Inputs.from_csv(path)


def test_floor_returns_to_normal_after_an_event():
    events = np.zeros(12, bool)
    events[2:5] = True
    floor = comfort_floor(events, normal=19.0, event=18.0, recovery=3)
    np.testing.assert_allclose(floor, [19, 19, 18, 18, 18, 18.25, 18.5, 18.75, 19, 19, 19, 19])


def test_windows_do_not_start_inside_the_previous_event():
    events = np.zeros(200, bool)
    events[40:60] = events[70:90] = True
    first, second = planning_windows(events, before=24, after=16, look_ahead=96)
    assert first == (16, 76, 76)                    # no look-ahead: the next plan starts at step 60
    assert second == (60, 106, 200)


def test_plan_shifts_heat_out_of_the_expensive_hours():
    building = Building(case_study.RENOVATED)
    coefficients = NetworkCoefficients(building)
    steps, zones = 48, np.array([5, 21])
    model = ApartmentModel(building, coefficients, 5, steps)
    outdoor, none = np.zeros(steps), np.zeros((steps, building.n_zones))
    f_mass, f_air, gain = coefficients.forcing(outdoor[:, None], 10.0, none, none)
    free = model.free_run(ZoneState.uniform(building, 20.0), f_mass[:, zones], f_air[:, zones], gain[:, zones],
                          outdoor)
    lower, upper = np.tile([19.6, 17.0], (steps, 1)), np.full((steps, 2), 24.0)
    limit = np.full((steps, 2), 1500.0)
    cost = np.where(np.arange(steps) < 24, 20.0, 60.0)
    planned, solved = model.plan(free, cost, lower, upper, limit)
    flat, _ = model.plan(free, np.full(steps, 20.0), lower, upper, limit)
    assert solved and (planned >= lower - 1e-6).all() and (planned <= upper + 1e-6).all()
    assert planned[23, 0] > flat[23, 0] + 0.1       # warmer before the cost rises


def result(substation, living, bedroom, events, cost=20.0):
    """A Result of one apartment with constant heat and given temperatures."""
    steps = len(substation)
    heat = np.repeat(np.asarray(substation, float)[:, None] / 2, 2, axis=1)
    operative = np.column_stack([np.r_[20.0, living], np.r_[18.0, bedroom]])
    return Result(measure="M0", time=np.arange(steps), study_start=0, events=np.array(events, bool),
                  heat_cost=np.full(steps, cost), substation_heat=np.asarray(substation, float), radiator_heat=heat,
                  water_heat=heat, supply=np.full(steps + 1, 60.0), operative=operative, air=operative,
                  mass=operative, radiator=operative)


def test_comfort_metrics_by_hand():
    m0 = result([4000] * 4, [20] * 4, [18] * 4, [0, 1, 1, 0])
    m2 = result([4000, 0, 0, 6000], [20, 19, 17, 20], [18, 17, 15, 18], [0, 1, 1, 0])
    assert metrics.load_reduction(m2, m0) == pytest.approx(2.0)                     # kWh
    assert metrics.load_increase(m2, m0) == pytest.approx(0.5)
    assert metrics.comfort_loss(m2, m0)[0] == pytest.approx((1 + 3 + 1 + 3) * 0.25)
    assert metrics.comfort_violations(m2)[0] == 0.25                                # both rooms, counted once
    awake_only = np.tile([True, False], (4, 1))
    assert metrics.comfort_loss(m2, m0, awake_only)[0] == pytest.approx((1 + 3) * 0.25)


def test_rebates_without_comfort_loss_are_equal():
    np.testing.assert_allclose(sharing.comfort_rebate(8.0, np.zeros(4)), 2.0)
    np.testing.assert_allclose(sharing.comfort_rebate(8.0, np.array([1.0, 3.0])), [2.0, 6.0])


def test_results_survive_saving(tmp_path):
    original = result([1000, 2000], [20, 19], [18, 17], [0, 1])
    original.save(tmp_path / "run.npz")
    loaded = Result.load(tmp_path / "run.npz")
    assert loaded.measure == "M0" and loaded.study_start == 0
    np.testing.assert_array_equal(loaded.operative, original.operative)
