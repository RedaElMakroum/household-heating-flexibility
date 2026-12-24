"""Simulate demand response in a small building of your own.

Six apartments on three stories, in the weather and at the heat generation cost of Vienna in
January 2026. Runs in a few seconds."""

from household_heating_flexibility import (
    Baseline,
    Building,
    Cap,
    Envelope,
    HeatingSystem,
    Scenario,
    Shed,
    case_study,
    constant_occupancy,
    find_events,
    metrics,
    sharing,
    simulate,
    solar_gains,
    surface_irradiance,
)

inputs = case_study.load_inputs()       # or Inputs.from_csv("your_file.csv")
envelope = Envelope(u_wall=0.90, u_window=1.60, u_roof=0.40, u_floor=0.60, g_window=0.65,
                    air_change_rate=0.5)
building = Building(envelope, columns=2, stories=3, apartment_area=70.0)
irradiance = surface_irradiance(inputs, latitude=48.25, longitude=16.36, utc_offset=1.0)
study_start = inputs.index_of("2026-01-05T00:00")       # the days before warm the building up

scenario = Scenario(building=building, heating=HeatingSystem.sized_for(building), inputs=inputs,
                    gains=constant_occupancy(building, solar_gains(building, irradiance)),
                    events=find_events(inputs.heat_cost, study_start), study_start=study_start)

m0 = simulate(scenario, Baseline())
print(f"M0 Baseline: {metrics.heat_use(m0):.2f} MWh, {metrics.operator_cost(m0):.0f} EUR")
for measure in (Cap(60.0), Shed()):
    result = simulate(scenario, measure)
    avoided = metrics.load_reduction(result, m0)
    print(f"{measure.code} {measure.name}: avoids {avoided:.0f} kWh ({avoided / metrics.event_heat(m0):.0%}) "
          f"during events, saves the operator {metrics.operator_cost(m0) - metrics.operator_cost(result):.0f} EUR "
          f"and the residents {sharing.flat_tariff(result, m0).sum():.0f} EUR at a flat tariff, "
          f"coldest living room {metrics.coldest_living_room(result):.1f} degC")
