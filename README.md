# household-heating-flexibility: Simulation of household-level demand response in district-heated apartment buildings

[![tests](https://github.com/RedaElMakroum/household-heating-flexibility/actions/workflows/tests.yml/badge.svg)](https://github.com/RedaElMakroum/household-heating-flexibility/actions/workflows/tests.yml) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RedaElMakroum/household-heating-flexibility/blob/main/examples/explore.ipynb) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25629789.svg)](https://doi.org/10.5281/zenodo.25629789)

An open-source Python package that simulates how demand response and load shifting in the heating of an apartment building affect every household. A thermal RC model covers the rooms, the radiators, and the central heating of a multi-apartment building in 1-min steps. The heat comes from a district heating substation or a central heat pump. The package compares measures that move heat use away from expensive hours by their flexibility, their cost, and the comfort of the residents, and it shares the cost reduction among the households.

![Overview: a building, weather and heat cost, events, and households go in. Three measures, Cap, Shed, and Shift, act during demand response events, and four schemes share the savings. The outputs show the heat load and indoor temperature around one event, and the share of heat each measure avoids in the original and the renovated building.](https://raw.githubusercontent.com/RedaElMakroum/household-heating-flexibility/main/docs/overview.png)

*Both charts show the ready-made case with every room always in use (`S1` and `S3`). The indoor temperature is the mean of all living rooms.*

| | Measure | During a demand response event |
|---|---|---|
| M0 | `Baseline` | thermostatic valves at their usual setting |
| M1 | `Cap` | the operator limits the supply temperature of the heating loop |
| M2 | `Shed` | smart valve heads let the rooms cool down to a lower temperature |
| M3 | `Shift` | as M2, and every apartment pre-heats along a cost-optimal plan |

## When to use it

The package answers questions such as:

- How much heating load can an apartment building shed or shift during expensive hours, and how cold do the rooms get?
- What does pre-heating add over only turning the heating down?
- How do renovation, the size of the building, or the routines of the residents change the flexibility?
- How can the savings be shared fairly among the households?
- How much electricity can a central heat pump avoid when prices are high?

It does not cover heat pumps in single apartments, floor heating, domestic hot water, or cooling. It models one rectangular block of equal apartments at a time.

## Install

Python 3.10 or newer. No commercial solver is needed: the plans of M3 are linear programs solved with HiGHS through SciPy.

```bash
pip install household-heating-flexibility
```

To get the examples and the tests as well, clone the repository:

```bash
git clone https://github.com/RedaElMakroum/household-heating-flexibility.git
cd household-heating-flexibility
pip install .
```

## Quick start

The package comes with a ready-made case: a Viennese apartment block with 16 apartments, from 1919 to 1944, in the weather and at the heat generation cost of 5 to 18 January 2026.

```python
from household_heating_flexibility import case_study, metrics

runs = case_study.run("S1")             # original building, every room always in use, M0 to M3, about 12 s
m0, m3 = runs["M0"], runs["M3"]
print(metrics.load_reduction(m3, m0))   # 2497 kWh avoided during the events
print(metrics.operator_cost(m0) - metrics.operator_cost(m3))    # 107 EUR
```

The case has four scenarios: the original (`S1`, `S2`) and a renovated envelope (`S3`, `S4`), each with every room always in use (`S1`, `S3`) or with households that follow daily routines (`S2`, `S4`).

A building of your own takes a few more lines:

```python
from household_heating_flexibility import (
    Baseline, Building, Envelope, HeatingSystem, Scenario, Shed, case_study, constant_occupancy,
    find_events, metrics, simulate, solar_gains, surface_irradiance)

inputs = case_study.load_inputs()               # or Inputs.from_csv("your_file.csv")
envelope = Envelope(u_wall=0.90, u_window=1.60, u_roof=0.40, u_floor=0.60, g_window=0.65, air_change_rate=0.5)
building = Building(envelope, columns=2, stories=3, apartment_area=70.0)
irradiance = surface_irradiance(inputs, latitude=48.25, longitude=16.36, utc_offset=1.0)
start = inputs.index_of("2026-01-05T00:00")     # the days before warm the building up

scenario = Scenario(building=building, heating=HeatingSystem.sized_for(building), inputs=inputs,
                    gains=constant_occupancy(building, solar_gains(building, irradiance)),
                    events=find_events(inputs.heat_cost, start), study_start=start)
m0, m2 = simulate(scenario, Baseline()), simulate(scenario, Shed())
print(metrics.load_reduction(m2, m0))           # 910 kWh avoided during the events
```

## Heat pump

A central heat pump can take the place of the substation. It needs a lower supply temperature and larger radiators, which `LOW_TEMPERATURE` sets, and the events usually follow the electricity price:

```python
from household_heating_flexibility import LOW_TEMPERATURE, HeatPump

heating = HeatingSystem.sized_for(building, LOW_TEMPERATURE, heat_pump=HeatPump("air"))     # or "ground", "water"
scenario = Scenario(building=building, heating=heating, inputs=inputs, gains=scenario.gains,
                    events=find_events(inputs.electricity_price, start), study_start=start)
m0, m2 = simulate(scenario, Baseline()), simulate(scenario, Shed())
print(metrics.electricity_reduction(m2, m0))    # 302 kWh of electricity avoided during the events
```

The efficiency follows published curves for the temperature lift from the heat source to the supply water, so a lower supply temperature saves electricity. The model is simple: the heat pump adjusts its output freely up to its capacity, without a minimum load, start-up losses, or a backup heater. It has not been compared with measurements of a real building.

## Examples

- `examples/explore.ipynb` is a notebook with plots: change the building, the measures, or the heat source and see what happens. It also runs in [Google Colab](https://colab.research.google.com/github/RedaElMakroum/household-heating-flexibility/blob/main/examples/explore.ipynb). On your computer, install it with `pip install ".[notebook]"`.
- `examples/quick_start.py` sets up a building of your own and compares M1 and M2.
- `examples/parameters.py` changes the supply cap of M1 and the lowest room temperature of M2 and shows the effect on flexibility, cost, and comfort.
- `examples/heat_pump.py` heats the renovated Viennese building with an air-source heat pump and compares M1, M2, and M3 at the electricity price.
- `examples/time_use.py` gives every apartment a household with its own daily routine and shares the savings among them.

## Parameters

A simulation is a `Scenario` and a measure: `simulate(scenario, measure)` returns a `Result` that the functions in `metrics` and `sharing` evaluate. These are the parameters you will most likely want to change. Every class lists all of its parameters, with units, in its source.

| Where | Parameter | Default | Meaning |
|---|---|---|---|
| `Envelope` | `u_wall`, `u_window`, `u_roof`, `u_floor` | required | U-values [W/(m² K)]; `u_floor` is the floor above the cellar |
| | `g_window` | required | solar transmittance of the glazing |
| | `air_change_rate` | required | infiltration and ventilation [1/h] |
| | `mass_heat_capacity` | 1.1e6 | heat capacity of the thermal mass [J/(K m²) floor area] |
| `Building` | `columns`, `stories` | 4, 4 | apartments along the facade and on top of each other |
| | `apartment_area` | 50 | floor area of an apartment [m²] |
| | `story_height` | 3.2 | [m] |
| | `window_share` | 0.14 | share of each facade |
| | `day_share` | 0.55 | share of the floor area in the day zone (living room); the rest is the night zone (bedroom) |
| `HeatingParameters` | `supply_max`, `supply_min` | 90, 63 | supply temperature at the design outdoor temperature and at the heating threshold [°C] |
| | `outdoor_design`, `outdoor_threshold` | −12, 16 | [°C] |
| | `radiator_margin` | 1.15 | radiator size over the design heat loss |
| `HeatPump` | `source` | `"air"` | heat source: `"air"`, `"ground"`, or `"water"` |
| | `source_temperature` | 5 | for ground and water [°C] |
| | `field_factor` | 0.85 | efficiency in the field over the efficiency in manufacturers' data |
| `Scenario` | `living_setpoint`, `bedroom_setpoint` | 20.5, 18.4 | valve dials [°C] |
| | `study_start` | 0 | first step that counts; the steps before warm the building up |
| | `awake`, `asleep` | none | who is at home, arrays (steps, apartments); none means every room is always in use |
| `find_events` | `share` | 0.2 | heat counts as expensive from the cost that this share of the steps reaches; if the cost stays flat at that level, the events cover more than this share |
| | `longest_gap_h`, `shortest_event_h` | 1, 0.5 | shorter gaps are merged, shorter events are dropped [h] |
| `Cap` | `supply_temperature` | required | supply temperature during events [°C] |
| `Shed`, `Shift` | `event_floor` | 18 | lowest living room temperature during an event [°C] |
| | `unused_floor` | 16 | lowest temperature of a room nobody uses [°C] |
| | `bedroom_offset` | 2 | bedrooms this far below the living rooms [K] |
| `Shift` | `preheat_limit` | 24 | highest temperature when pre-heating [°C] |
| | `normal_floor` | 19.6 | lowest living room temperature outside events [°C] |
| | `window_before_h`, `window_after_h` | 6, 4 | the plan starts this long before an event and ends this long after it [h] |
| `sharing` | `energy_price` | 101.41 | flat tariff for heat [EUR/MWh]; the default is one for district heating |
| | `consumption_share` | 0.7 | share of the heating bill split by consumption; the rest is split equally among the apartments |

For a building of your own, follow `examples/quick_start.py`: an `Envelope` goes into a `Building`, `HeatingSystem.sized_for(building)` sizes the radiators and the substation or heat pump, and the `Scenario` adds the weather, the cost, and the events. For other weather or prices, give `Inputs.from_csv` a file with the columns of `src/household_heating_flexibility/data/vienna_january_2026.csv`: time in UTC, outdoor temperature, global horizontal, direct normal, and diffuse horizontal irradiance, and heat generation cost or electricity price, in 15-min steps labeled by their start. A substation needs the heat cost, and a heat pump the electricity price.

Households for `S2` and `S4` or your own scenarios come from a file of diaries in the format of `src/household_heating_flexibility/data/example_households.csv`. Each household has one weekday and one weekend diary that counts, for every quarter hour, how many members are at home awake and asleep. The twelve example households are invented and show the format only.

## Modules

| Module | Content |
|---|---|
| `building` | thermal model of the zones, after ISO 13790 |
| `heating`, `heat_pump` | substation or heat pump, loop, valves, and radiators |
| `gains`, `occupancy` | solar gains, internal gains, and the time use of households |
| `events` | demand response events from the heat generation cost or the electricity price |
| `measures`, `planner` | M0 to M3, and the heating plans of M3 |
| `simulation` | runs a scenario with a measure |
| `metrics` | flexibility, cost, and comfort |
| `sharing` | flat tariff, dynamic tariff, equal rebate, and comfort rebate |
| `case_study` | the ready-made Viennese case |

## Tests

```bash
pip install ".[test]"
pytest
```

The tests check the geometry, the energy balance, the heating system, the heat pump, the events, the households, and the plans, and that the ready-made scenarios `S1` and `S3` reproduce reference runs of the research code this package was derived from. They take about half a minute.

## Data

- Weather: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), based on ERA5 of the Copernicus Climate Change Service.
- Heat generation cost: the marginal cost of heat in the [Hotmaps district heating dispatch model](https://github.com/tuw-eeg/hotmapsDispatch) (GPL, not included), which we ran with the plants of Vienna's network in the winter 2025/26, Austrian day-ahead electricity prices from [energy-charts.info](https://energy-charts.info) (CC BY 4.0), and gas prices from the World Bank Commodity Price Data.
- Electricity price: Austrian day-ahead price from Bundesnetzagentur | SMARD.de via [energy-charts.info](https://energy-charts.info) (CC BY 4.0), without grid fees and taxes.
- Heat pump efficiency: curves of [When2Heat](https://doi.org/10.1038/s41597-019-0199-y) (Ruhnau, Hirth, and Praktiknjo 2019).
- Building: TABULA archetype AT.N.AB.02, Austrian apartment blocks from 1919 to 1944.
- Household types in the ready-made case: Austrian municipal housing in EU-SILC 2020.
- Flat tariff: Wien Energie, 2025/26, including VAT.

## Contributing

Questions, bug reports, and ideas are welcome as [issues](https://github.com/RedaElMakroum/household-heating-flexibility/issues), see `CONTRIBUTING.md`.

## Citation and licence

The package was developed for the paper *Modeling Household-Level Effects of Demand Response in District-Heated Multi-Apartment Buildings* (El Makroum and Kranzl, in preparation). If you use it, please cite the paper and the software:

```bibtex
@software{elmakroum_household_heating_flexibility,
  author    = {El Makroum, Reda},
  title     = {household-heating-flexibility: Simulation of household-level demand response in district-heated apartment buildings},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25629789}
}
```

This DOI always leads to the latest version. Zenodo also lists one for each version.

MIT, see `LICENSE`. The zone model goes back to RC_BuildingSimulator of ETH Zurich, which asks to be cited in research, see `THIRD_PARTY_NOTICES`.

This work was supported by the European Climate, Infrastructure and Environment Executive Agency (CINEA) through the Horizon Europe projects FLEXGEO (grant agreement 101147576) and PEDvolution (grant agreement 101138472).
