"""Heating plan of one apartment around an event, the core of M3.

Before each event, every apartment solves one linear program. It knows its own thermal model, the
weather, the heat generation cost, and the current temperature of its neighbors, which it assumes
to stay constant. It does not know the loop and the substation.

The plan also looks beyond its window, at most ``look_ahead_h`` and at most until the next plan
starts, so heat left in the building has a value. All steps in the look-ahead have the same cost,
and the valve heads do not follow the plan there.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import toeplitz
from scipy.optimize import linprog

from .building import AIR_SHARE, Building, NetworkCoefficients, ZoneState
from .events import event_spans
from .inputs import STEP_HOURS, STEPS_PER_HOUR

# The objective is in (EUR/MWh) / 1000 x W. Multiplied by 0.25 h / 1000, it is in EUR.
COST_SCALE = 1e-3
RAMP_PENALTY = 0.002         # per W change between steps, 5e-7 EUR/W; breaks ties between steps
                             # of equal cost
COMFORT_PENALTY = 1.0e6      # per K and step; makes the comfort limits effectively hard
WATER_DROP_TO_MEAN = 10.0    # K, supply to mean radiator water at rated flow
ROOM_FOR_LIMIT = 20.0        # degC, room temperature assumed for the radiator limit


class ApartmentModel:
    """Discrete model of one apartment, state ``[mass, air]`` of the day and then the night zone."""

    def __init__(self, building: Building, coefficients: NetworkCoefficients, apartment: int,
                 horizon: int):
        k = coefficients
        self.zones = z = np.array([apartment, apartment + building.n_apartments])
        coupling = building.mass_coupling[z]
        partition = coupling[0, z[1]]
        self.neighbors = coupling.copy()               # conductance to the other apartments
        self.neighbors[:, z] = 0.0

        matrix = np.zeros((4, 4))
        for i, zone in enumerate(z):
            m, a = 2 * i, 2 * i + 1
            matrix[m, m] = k.k_mm[zone] - coupling[i].sum()
            matrix[m, a] = matrix[a, m] = k.k_ma[zone]
            matrix[a, a] = k.k_aa[zone]
        matrix[0, 2] = matrix[2, 0] = partition
        capacity = np.column_stack([building.c_mass[z], building.c_air[z]]).ravel()
        storage = np.diag(capacity / (STEP_HOURS * 3600.0))
        self.input = np.linalg.inv(storage - 0.5 * matrix)
        self.transition = self.input @ (storage + 0.5 * matrix)

        # operative temperature from the states after and before a step (the surface node uses
        # their mean) and, directly, from the outdoor temperature and the gains
        surface = (1.0 - AIR_SHARE) / k.total[z]
        self.after, self.before = np.zeros((2, 4)), np.zeros((2, 4))
        for i, zone in enumerate(z):
            self.after[i, 2 * i] = self.before[i, 2 * i] = 0.5 * surface[i] * k.ms[zone]
            self.before[i, 2 * i + 1] = 0.5 * surface[i] * k.sa[zone]
            self.after[i, 2 * i + 1] = AIR_SHARE + self.before[i, 2 * i + 1]
        self.outdoor, self.gain = surface * k.w[z], surface

        # response[i][j]: operative temperature of zone i to heat in zone j
        self.response = [[None, None], [None, None]]
        for j in range(2):
            x = np.zeros((horizon + 1, 4))
            x[1] = self.input[:, 2 * j + 1]
            for t in range(1, horizon):
                x[t + 1] = self.transition @ x[t]
            for i in range(2):
                impulse = x[1:] @ self.after[i] + x[:-1] @ self.before[i]
                self.response[i][j] = toeplitz(impulse, np.zeros(horizon))

    def free_run(self, state: ZoneState, f_mass, f_air, gain, outdoor) -> np.ndarray:
        """Operative temperature (steps, 2) without heating; inputs are (steps, 2) or (steps,)."""
        steps = len(outdoor)
        x = np.empty((steps + 1, 4))
        x[0] = np.column_stack([state.mass[self.zones], state.air[self.zones]]).ravel()
        neighbors = self.neighbors @ state.mass
        forcing = np.empty((steps, 4))
        forcing[:, 0::2], forcing[:, 1::2] = f_mass + neighbors, f_air
        pushed = forcing @ self.input.T
        for t in range(steps):
            x[t + 1] = self.transition @ x[t] + pushed[t]
        return (x[1:] @ self.after.T + x[:-1] @ self.before.T
                + np.outer(outdoor, self.outdoor) + gain * self.gain)

    def plan(self, free: np.ndarray, cost, lower, upper, limit) -> tuple[np.ndarray, bool]:
        """Operative temperatures (steps, 2) of the cheapest plan, and whether it was solved.

        ``free``: temperatures without heating, ``cost``: heat cost per step, ``lower`` and
        ``upper``: comfort limits, ``limit``: largest radiator heat [W]. All but ``cost`` are
        arrays (steps, 2)."""
        h = len(cost)
        response = [[self.response[i][j][:h, :h] for j in range(2)] for i in range(2)]
        one, change = sparse.identity(h), sparse.identity(h) - sparse.eye(h, k=-1)
        # variables: heat per zone; for each zone the shortfall below and the excess above its
        # comfort limits; and the absolute change in heat per zone
        rows = []
        for i in range(2):
            heat = [sparse.csc_array(response[i][j]) for j in range(2)]
            slack = [[None] * 4, [None] * 4]
            slack[0][2 * i + 1] = slack[1][2 * i] = -one
            rows.append([*heat, *slack[0], None, None])
            rows.append([-heat[0], -heat[1], *slack[1], None, None])
        for i in range(2):
            ramp = [None, None]
            ramp[i] = -one
            for sign in (1.0, -1.0):
                heat = [None, None]
                heat[i] = sign * change
                rows.append([*heat, None, None, None, None, *ramp])
        right = [x for i in range(2) for x in (upper[:, i] - free[:, i], free[:, i] - lower[:, i])]
        solution = linprog(
            np.concatenate([COST_SCALE * cost, COST_SCALE * cost, np.full(4 * h, COMFORT_PENALTY),
                            np.full(2 * h, RAMP_PENALTY)]),
            A_ub=sparse.block_array(rows, format="csc"),
            b_ub=np.concatenate([*right, np.zeros(4 * h)]),
            bounds=([(0.0, float(q)) for q in limit.T.ravel()] + [(0.0, None)] * (6 * h)),
            method="highs")
        heat = np.clip(solution.x[:2 * h].reshape(2, h).T, 0.0, limit) if solution.success else limit
        rise = np.column_stack([sum(response[i][j] @ heat[:, j] for j in range(2)) for i in range(2)])
        return free + rise, bool(solution.success)


def comfort_floor(events: np.ndarray, normal: float, event: float, recovery: int) -> np.ndarray:
    """Lower comfort limit of the living rooms per step: ``event`` during events, then back to
    ``normal`` in equal increments over ``recovery`` steps."""
    floor = np.where(events, event, normal)
    for _, end in event_spans(events):
        for k in range(1, recovery + 1):
            t = end - 1 + k
            if t < len(events) and not events[t]:
                floor[t] = min(floor[t], event + (normal - event) * k / (recovery + 1))
    return floor


def planning_windows(events: np.ndarray, before: int, after: int, look_ahead: int):
    """(start, end of the window, end of the look-ahead) of every plan. A window never starts
    before the previous event has ended."""
    steps, spans = len(events), event_spans(events)
    starts = [max(s - before, previous, 0)
              for (s, _), previous in zip(spans, [0] + [e for _, e in spans])]
    windows = []
    for k, (start, (_, event_end)) in enumerate(zip(starts, spans)):
        end = min(event_end + after, steps)
        following = starts[k + 1] if k + 1 < len(starts) else steps
        windows.append((start, end, max(end, min(end + look_ahead, following, steps))))
    return windows


def follow_plans(measure, scenario, control):
    """Let the valve heads of ``control`` follow the plans of every apartment (M3)."""
    building, heating, inputs = scenario.building, scenario.heating, scenario.inputs
    events, n = scenario.events, building.n_apartments
    windows = {w[0]: w for w in planning_windows(
        events, round(measure.window_before_h * STEPS_PER_HOUR),
        round(measure.window_after_h * STEPS_PER_HOUR), round(measure.look_ahead_h * STEPS_PER_HOUR))}
    if not windows:
        return control

    floor = comfort_floor(events, measure.normal_floor, measure.event_floor,
                          round(measure.recovery_h * STEPS_PER_HOUR))[:, None]
    lower = np.hstack([np.repeat(floor, n, axis=1), np.repeat(floor - measure.bedroom_offset, n, axis=1)])
    lower[events] = measure.floors(scenario)[events]
    lower += measure.margin
    upper = np.full_like(lower, measure.preheat_limit)
    supply = heating.supply_setpoint(inputs.outdoor)[:, None]
    limit = heating.radiator_output(supply - WATER_DROP_TO_MEAN, ROOM_FOR_LIMIT)

    coefficients = NetworkCoefficients(building)
    gains = scenario.planning_gains or scenario.gains
    f_mass, f_air, surface_gain = coefficients.forcing(
        inputs.outdoor[:, None], scenario.ground_temperature, gains.internal, gains.solar)
    horizon = max(last - start for start, _, last in windows.values())
    models = [ApartmentModel(building, coefficients, a, horizon) for a in range(n)]
    event_setpoint = control.setpoint.copy()

    def before_step(t: int, state: ZoneState) -> None:
        if t not in windows:
            return
        _, end, last = windows[t]
        cost = inputs.heat_cost[t:last].copy()
        if last > end:
            cost[end - t:] = cost[end - t:].mean()
        steps = np.arange(t, end)
        outside = ~events[steps]
        for a, model in enumerate(models):
            at = np.ix_(range(t, last), model.zones)
            free = model.free_run(state, f_mass[at], f_air[at], surface_gain[at],
                                  inputs.outdoor[t:last])
            planned, solved = model.plan(free, cost, lower[at], upper[at], limit[at])
            if not solved:
                warnings.warn(f"no plan for apartment {a} at {inputs.time[t]}: heating at the limit",
                              RuntimeWarning, stacklevel=2)
            follow = planned[:end - t] + measure.setpoint_offset
            out, during = steps[outside], steps[~outside]
            control.setpoint[np.ix_(out, model.zones)] = follow[outside]
            control.band[np.ix_(out, model.zones)] = measure.smart_band
            if scenario.in_use is not None:
                # the plan may warm a room in the event before its residents return
                control.setpoint[np.ix_(during, model.zones)] = np.maximum(
                    event_setpoint[np.ix_(during, model.zones)], follow[~outside])

    control.before_step = before_step
    return control
