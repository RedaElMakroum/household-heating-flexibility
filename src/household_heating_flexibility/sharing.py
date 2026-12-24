"""Sharing the cost reduction with the residents.

Every function returns the cost reduction of each apartment against M0 [EUR]. Charges that are the
same in all measures (the monthly charge per floor area and the fixed charge of the dynamic
tariff) cancel. Bills follow the Austrian Heating Costs Billing Act (HeizKG): 70 % by consumption
and 30 % by floor area. Consumption is the heat from the radiators, which heat cost allocators
measure. The default price of the flat tariff is one for district heating; with a heat pump, give
the price of heat in your building.
"""

from __future__ import annotations

import numpy as np

from .metrics import heat_use, operator_cost
from .simulation import Result

ENERGY_PRICE = 101.4106      # EUR/MWh, Wien Energie 2025/26, including VAT
CONSUMPTION_SHARE = 0.7


def billing_shares(result: Result, consumption_share: float = CONSUMPTION_SHARE) -> np.ndarray:
    """Share of the building's heat bill that each of the equal apartments pays."""
    heat = result.radiator_heat[result.study_start:].sum(axis=0).reshape(2, -1).sum(axis=0)
    return consumption_share * heat / heat.sum() + (1.0 - consumption_share) / len(heat)


def flat_bills(result: Result, energy_price: float = ENERGY_PRICE) -> np.ndarray:
    """Energy part of the bills at the flat tariff [EUR]."""
    return energy_price * heat_use(result) * billing_shares(result)


def fixed_charge(baseline: Result, energy_price: float = ENERGY_PRICE) -> float:
    """Fixed charge of the dynamic tariff for the building [EUR]. With it, the residents pay the
    same in M0 under both tariffs."""
    return energy_price * heat_use(baseline) - operator_cost(baseline)


def flat_tariff(result: Result, baseline: Result, energy_price: float = ENERGY_PRICE) -> np.ndarray:
    """The residents pay the same price for all heat and save on the heat they avoid."""
    return flat_bills(baseline, energy_price) - flat_bills(result, energy_price)


def dynamic_tariff(result: Result, baseline: Result) -> np.ndarray:
    """The residents pay the heat generation cost and a fixed charge."""
    return (operator_cost(baseline) * billing_shares(baseline)
            - operator_cost(result) * billing_shares(result))


def equal_rebate(total: float, n_apartments: int) -> np.ndarray:
    """``total`` [EUR], usually the cost reduction of the operator, in equal shares."""
    return np.full(n_apartments, total / n_apartments)


def comfort_rebate(total: float, loss: np.ndarray) -> np.ndarray:
    """``total`` [EUR] in proportion to the comfort loss from :func:`metrics.comfort_loss`."""
    loss = np.asarray(loss, float)
    return total * loss / loss.sum() if loss.sum() > 0 else equal_rebate(total, len(loss))
