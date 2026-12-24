"""Households with their own daily routines, and how the savings of load shedding are shared.

Uses the ready-made case with the twelve invented example households. For real results, give
Households.from_csv a file of your own diaries in the format of data/example_households.csv."""

from household_heating_flexibility import Baseline, Shed, case_study, metrics, sharing, simulate

households = case_study.example_households()
scenario = case_study.scenario("S2", households=households)
residents = case_study.residents(households)

m0, m2 = simulate(scenario, Baseline()), simulate(scenario, Shed())
loss = metrics.comfort_loss(m2, m0, scenario.in_use)
saved = metrics.operator_cost(m0) - metrics.operator_cost(m2)
flat = sharing.flat_tariff(m2, m0)
rebate = sharing.comfort_rebate(saved, loss)

print(f"M2 Shed avoids {metrics.load_reduction(m2, m0):.0f} kWh during events and saves the operator {saved:.0f} EUR")
print(f"{'apartment':>9}  {'household':16}{'comfort loss':>14}{'flat tariff':>13}{'comfort rebate':>16}")
for a, kind in enumerate(residents.type):
    print(f"{a:9d}  {kind:16}{loss[a]:10.0f} K h{flat[a]:9.2f} EUR{rebate[a]:12.2f} EUR")
