"""Demand response with a heat pump: the renovated Viennese building with larger radiators and a
central air-source heat pump instead of district heating.

The events follow the day-ahead electricity price of January 2026, without grid fees and taxes. Runs
in about 15 seconds."""

from household_heating_flexibility import (
    LOW_TEMPERATURE,
    Baseline,
    Building,
    Cap,
    HeatingSystem,
    HeatPump,
    Scenario,
    Shed,
    Shift,
    case_study,
    constant_occupancy,
    find_events,
    metrics,
    simulate,
    solar_gains,
    surface_irradiance,
)

inputs = case_study.load_inputs()       # your own file needs the column electricity_price_EUR_per_MWh
building = Building(case_study.RENOVATED)
heating = HeatingSystem.sized_for(building, LOW_TEMPERATURE, heat_pump=HeatPump("air"))
irradiance = surface_irradiance(inputs, latitude=48.25, longitude=16.36, utc_offset=1.0)
study_start = inputs.index_of("2026-01-05T00:00")

scenario = Scenario(building=building, heating=heating, inputs=inputs,
                    gains=constant_occupancy(building, solar_gains(building, irradiance)),
                    events=find_events(inputs.electricity_price, study_start), study_start=study_start)

m0 = simulate(scenario, Baseline())
print(f"M0 Baseline: {metrics.electricity_use(m0):.2f} MWh of electricity, mean COP {metrics.mean_cop(m0):.2f}, "
      f"{metrics.operator_cost(m0):.0f} EUR")
for measure in (Cap(35.0), Shed(), Shift()):
    result = simulate(scenario, measure)
    avoided = metrics.electricity_reduction(result, m0)
    share = avoided / metrics.event_electricity(m0)
    print(f"{measure.code} {measure.name}: avoids {avoided:.0f} kWh ({share:.0%}) of the electricity "
          f"during events, saves {metrics.operator_cost(m0) - metrics.operator_cost(result):.0f} EUR, "
          f"mean COP {metrics.mean_cop(result):.2f}, "
          f"coldest living room {metrics.coldest_living_room(result):.1f} degC")
