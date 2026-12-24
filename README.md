# household-heating-flexibility

Simulates the heating flexibility of apartment buildings, household by household. The model covers the rooms, the radiators, and the central heating of a multi-apartment building in 1-min steps, from the substation through the loop to the radiators of every apartment. It compares measures that move heat use away from expensive hours by their flexibility, their cost, and the comfort of the residents, and it shares the cost reduction among the households.

![Overview: a building, weather and heat cost, events, and households go in. Three measures, Cap, Shed, and Shift, act during demand response events, and four schemes share the savings. The outputs show the heat load and indoor temperature around one event, and the share of heat each measure avoids in the original and the renovated building.](docs/overview.png)

*Both charts show the ready-made case with every room always in use (`S1` and `S3`). The indoor temperature is the mean of all living rooms.*

| | Measure | During a demand response event |
|---|---|---|
| M0 | `Baseline` | thermostatic valves at their usual setting |
| M1 | `Cap` | the operator limits the supply temperature at the substation |
| M2 | `Shed` | smart valve heads let the rooms cool down to a lower temperature |
| M3 | `Shift` | as M2, and every apartment pre-heats along a cost-optimal plan |

## Install

Python 3.10 or newer. No commercial solver is needed: the plans of M3 are linear programs solved with HiGHS through SciPy.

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

## Examples

- `examples/quick_start.py` sets up a building of your own and compares M1 and M2.
- `examples/parameters.py` changes the supply cap of M1 and the lowest room temperature of M2 and shows the effect on flexibility, cost, and comfort.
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
| `sharing` | `energy_price` | 101.41 | flat tariff [EUR/MWh] |
| | `consumption_share` | 0.7 | share of the heating bill split by consumption; the rest is split equally among the apartments |

For a building of your own, follow `examples/quick_start.py`: an `Envelope` goes into a `Building`, `HeatingSystem.sized_for(building)` sizes the radiators and the substation, and the `Scenario` adds the weather, the heat cost, and the events. For other weather or prices, give `Inputs.from_csv` a file with the columns of `src/household_heating_flexibility/data/vienna_january_2026.csv`: time in UTC, outdoor temperature, global horizontal, direct normal, and diffuse horizontal irradiance, and heat generation cost, in 15-min steps labeled by their start.

Households for `S2` and `S4` or your own scenarios come from a file of diaries in the format of `src/household_heating_flexibility/data/example_households.csv`. Each household has one weekday and one weekend diary that counts, for every quarter hour, how many members are at home awake and asleep. The twelve example households are invented and show the format only.

## Modules

| Module | Content |
|---|---|
| `building` | thermal model of the zones, after ISO 13790 |
| `heating` | substation, loop, valves, and radiators |
| `gains`, `occupancy` | solar gains, internal gains, and the time use of households |
| `events` | demand response events from the heat generation cost |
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

The tests check the geometry, the energy balance, the heating system, the events, the households, and the plans, and that the ready-made scenarios `S1` and `S3` reproduce reference runs of the research code this package was derived from. They take about half a minute.

## Data

- Weather: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), based on ERA5 of the Copernicus Climate Change Service.
- Heat generation cost: the marginal cost of heat in the [Hotmaps district heating dispatch model](https://github.com/tuw-eeg/hotmapsDispatch) (GPL, not included), which we ran with the plants of Vienna's network in the winter 2025/26, Austrian day-ahead electricity prices from [energy-charts.info](https://energy-charts.info) (CC BY 4.0), and gas prices from the World Bank Commodity Price Data.
- Building: TABULA archetype AT.N.AB.02, Austrian apartment blocks from 1919 to 1944.
- Household types in the ready-made case: Austrian municipal housing in EU-SILC 2020.
- Flat tariff: Wien Energie, 2025/26, including VAT.

## Citation and licence

The package was developed for the paper *Modeling Household-Level Effects of Demand Response in District-Heated Multi-Apartment Buildings* (El Makroum and Kranzl, in preparation). If you use it, please cite the paper and the software, see `CITATION.cff`.

MIT, see `LICENSE`. The zone model goes back to RC_BuildingSimulator of ETH Zurich, which asks to be cited in research, see `THIRD_PARTY_NOTICES`.

This work was supported by the European Climate, Infrastructure and Environment Executive Agency (CINEA) through the Horizon Europe projects FLEXGEO (grant agreement 101147576) and PEDvolution (grant agreement 101138472).
