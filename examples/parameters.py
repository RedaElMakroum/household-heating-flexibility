"""Change the settings of a measure and see what they do.

Uses the ready-made case S1: the original building, with every room in use all the time. Sweeps the
supply temperature that M1 allows during events and the lowest living room temperature that M2
allows. Runs in a few seconds."""

from household_heating_flexibility import Baseline, Cap, Shed, case_study, metrics, simulate

scenario = case_study.scenario("S1")
m0 = simulate(scenario, Baseline())


def report(label, result):
    avoided = metrics.load_reduction(result, m0)
    saved = metrics.operator_cost(m0) - metrics.operator_cost(result)
    print(f"{label:30}{avoided:7.0f} kWh {avoided / metrics.event_heat(m0):5.0%}{saved:12.0f} EUR"
          f"{metrics.coldest_living_room(result):17.1f} degC")


print(f"{'':30}{'avoided in events':>17}{'operator saves':>16}{'coldest living room':>22}")
for supply in (75.0, 70.0, 65.0, 60.0):
    report(f"M1 Cap, supply at {supply:.0f} degC", simulate(scenario, Cap(supply)))
for floor in (19.0, 18.0, 17.0):
    report(f"M2 Shed, rooms down to {floor:.0f} degC", simulate(scenario, Shed(event_floor=floor)))
