"""Energy-minimising RO set-point search under effluent constraints.

Decision variables: applied feed pressure ``P`` (bar) and feed flow ``Qf``
(m3/h), each within user bounds. Problem solved::

    minimise    SEC(P, Qf)                         [kWh/m3 permeate]
    subject to  Cp(P, Qf)  <= Cp_max               [mg/L]
                r(P, Qf)   >= r_min                [-]
                r * Qf     >= Qp_min   (optional)  [m3/h]
                P_lo <= P <= P_hi,  Qf_lo <= Qf <= Qf_hi

``Cp``, ``r`` (recovery) and ``SEC`` come from an *evaluator*: either the
physics simulator (:func:`physics_evaluator`) or a trained surrogate
(:func:`surrogate_evaluator`). The global search uses
``scipy.optimize.differential_evolution`` with nonlinear constraints; for
smooth evaluators the result can be refined with SLSQP.

The saving relative to a baseline set-point is::

    saving      = SEC_baseline - SEC_optimum       [kWh/m3]
    saving_pct  = 100 * saving / SEC_baseline      [%]
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from scipy.optimize import NonlinearConstraint, differential_evolution, minimize

from .simulator import ROInputs, simulate
from .surrogate import SurrogateModel

#: ``(pressure_bar, feed_flow_m3_h) -> (permeate_tds_mg_l, recovery, sec_kwh_m3)``
Evaluator = Callable[[float, float], tuple[float, float, float]]

_FEASIBILITY_TOLERANCE = 1e-6


def physics_evaluator(base: ROInputs) -> Evaluator:
    """Evaluator backed by the physics simulator.

    ``base`` supplies the feed TDS, temperature and membrane/equipment
    parameters; its pressure and feed flow are replaced at each evaluation.
    """

    def evaluate(pressure_bar: float, feed_flow_m3_h: float) -> tuple[float, float, float]:
        result = simulate(
            replace(base, pressure_bar=pressure_bar, feed_flow_m3_h=feed_flow_m3_h)
        )
        return result.permeate_tds_mg_l, result.recovery, result.sec_kwh_m3

    return evaluate


def surrogate_evaluator(
    model: SurrogateModel, feed_tds_mg_l: float, temperature_c: float
) -> Evaluator:
    """Evaluator backed by a trained surrogate at fixed feed TDS and temperature."""

    def evaluate(pressure_bar: float, feed_flow_m3_h: float) -> tuple[float, float, float]:
        return model.predict_point(
            feed_tds_mg_l, temperature_c, pressure_bar, feed_flow_m3_h
        )

    return evaluate


@dataclass(frozen=True)
class OperatingPoint:
    """A set-point with its evaluated performance and constraint status."""

    pressure_bar: float
    feed_flow_m3_h: float
    permeate_tds_mg_l: float
    recovery: float
    permeate_flow_m3_h: float
    sec_kwh_m3: float
    feasible: bool


@dataclass(frozen=True)
class OptimizationResult:
    """Outcome of :func:`optimize_setpoint`.

    ``success`` is True only if the reported optimum satisfies every
    constraint. ``sec_saving_kwh_m3`` and ``sec_saving_percent`` are None
    when no baseline was supplied.
    """

    optimum: OperatingPoint
    baseline: OperatingPoint | None
    sec_saving_kwh_m3: float | None
    sec_saving_percent: float | None
    max_permeate_tds_mg_l: float
    min_recovery: float
    min_permeate_flow_m3_h: float | None
    pressure_bounds_bar: tuple[float, float]
    flow_bounds_m3_h: tuple[float, float]
    success: bool
    message: str
    n_evaluations: int

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain dictionary (JSON serialisable)."""
        return asdict(self)


def _check_bounds(name: str, bounds: tuple[float, float]) -> tuple[float, float]:
    """Validate a ``(low, high)`` pair of positive finite numbers."""
    try:
        low, high = (float(b) for b in bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a (low, high) pair of numbers") from exc
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{name} must be finite, got ({low}, {high})")
    if low <= 0 or high <= low:
        raise ValueError(f"{name} must satisfy 0 < low < high, got ({low}, {high})")
    return low, high


def optimize_setpoint(
    evaluator: Evaluator,
    pressure_bounds: tuple[float, float],
    flow_bounds: tuple[float, float],
    max_permeate_tds_mg_l: float,
    min_recovery: float,
    min_permeate_flow_m3_h: float | None = None,
    baseline: tuple[float, float] | None = None,
    refine: bool = True,
    seed: int = 0,
    maxiter: int = 100,
    popsize: int = 20,
) -> OptimizationResult:
    """Find the pressure and feed flow that minimise specific energy.

    Parameters
    ----------
    evaluator : callable ``(pressure_bar, feed_flow_m3_h) ->
        (permeate_tds_mg_l, recovery, sec_kwh_m3)``.
    pressure_bounds : (low, high) applied pressure, bar.
    flow_bounds : (low, high) feed flow, m3/h.
    max_permeate_tds_mg_l : permeate TDS limit, mg/L (> 0).
    min_recovery : minimum recovery, fraction in [0, 1).
    min_permeate_flow_m3_h : optional minimum permeate production, m3/h.
    baseline : optional current set-point ``(pressure_bar, feed_flow_m3_h)``
        used to report the saving; it need not lie inside the bounds.
    refine : if True, polish the differential-evolution result with SLSQP.
        Use for smooth evaluators (physics); tree-based surrogates are
        piecewise constant, so gradient refinement has no effect on them.
    seed : random seed of the differential-evolution search.
    maxiter, popsize : differential-evolution generations and population
        multiplier.

    Returns
    -------
    OptimizationResult
    """
    p_bounds = _check_bounds("pressure_bounds", pressure_bounds)
    q_bounds = _check_bounds("flow_bounds", flow_bounds)
    if not max_permeate_tds_mg_l > 0:
        raise ValueError(
            f"max_permeate_tds_mg_l must be > 0, got {max_permeate_tds_mg_l}"
        )
    if not 0.0 <= min_recovery < 1.0:
        raise ValueError(f"min_recovery must be in [0, 1), got {min_recovery}")
    if min_permeate_flow_m3_h is not None and not min_permeate_flow_m3_h > 0:
        raise ValueError(
            f"min_permeate_flow_m3_h must be > 0, got {min_permeate_flow_m3_h}"
        )
    if maxiter < 1 or popsize < 1:
        raise ValueError("maxiter and popsize must be >= 1")
    min_qp = 0.0 if min_permeate_flow_m3_h is None else min_permeate_flow_m3_h

    @lru_cache(maxsize=None)
    def cached(pressure: float, flow: float) -> tuple[float, float, float]:
        return evaluator(pressure, flow)

    def clipped(x: np.ndarray) -> tuple[float, float]:
        return (
            float(min(max(x[0], p_bounds[0]), p_bounds[1])),
            float(min(max(x[1], q_bounds[0]), q_bounds[1])),
        )

    # Fail early with a clear message if the evaluator cannot be computed on
    # the search box (for example pressure below the simulator's valid range).
    for corner in ((p, q) for p in p_bounds for q in q_bounds):
        try:
            cached(*corner)
        except ValueError as exc:
            raise ValueError(
                f"the model cannot be evaluated at pressure={corner[0]} bar, "
                f"feed flow={corner[1]} m3/h: {exc}"
            ) from exc

    def objective(x: np.ndarray) -> float:
        return cached(*clipped(x))[2]

    def constraint_values(x: np.ndarray) -> np.ndarray:
        pressure, flow = clipped(x)
        cp, recovery, _ = cached(pressure, flow)
        return np.array([cp, recovery, recovery * flow])

    def make_point(pressure: float, flow: float) -> OperatingPoint:
        cp, recovery, sec = cached(pressure, flow)
        qp = recovery * flow
        feasible = (
            cp <= max_permeate_tds_mg_l * (1 + _FEASIBILITY_TOLERANCE)
            and recovery >= min_recovery - _FEASIBILITY_TOLERANCE
            and qp >= min_qp * (1 - _FEASIBILITY_TOLERANCE)
        )
        return OperatingPoint(pressure, flow, cp, recovery, qp, sec, feasible)

    de_result = differential_evolution(
        objective,
        bounds=[p_bounds, q_bounds],
        constraints=(
            NonlinearConstraint(
                constraint_values,
                lb=[-np.inf, min_recovery, min_qp],
                ub=[max_permeate_tds_mg_l, np.inf, np.inf],
            ),
        ),
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-8,
        polish=False,
    )
    best = make_point(*clipped(de_result.x))

    if refine:
        slsqp = minimize(
            objective,
            x0=np.array([best.pressure_bar, best.feed_flow_m3_h]),
            method="SLSQP",
            bounds=[p_bounds, q_bounds],
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda x: 1.0
                    - constraint_values(x)[0] / max_permeate_tds_mg_l,
                },
                {"type": "ineq", "fun": lambda x: constraint_values(x)[1] - min_recovery},
                {"type": "ineq", "fun": lambda x: constraint_values(x)[2] - min_qp},
            ],
            options={"maxiter": 200, "ftol": 1e-10},
        )
        candidate = make_point(*clipped(slsqp.x))
        if (candidate.feasible, -candidate.sec_kwh_m3) > (
            best.feasible,
            -best.sec_kwh_m3,
        ):
            best = candidate

    if best.feasible:
        message = "feasible optimum found"
    else:
        message = (
            "no set-point satisfying all constraints was found within the bounds; "
            "the reported point is the best compromise found and is NOT feasible"
        )

    baseline_point = None
    saving = None
    saving_pct = None
    if baseline is not None:
        base_p, base_q = (float(v) for v in baseline)
        if not (base_p > 0 and base_q > 0):
            raise ValueError("baseline pressure and feed flow must be > 0")
        try:
            baseline_point = make_point(base_p, base_q)
        except ValueError as exc:
            raise ValueError(f"the baseline set-point cannot be evaluated: {exc}") from exc
        saving = baseline_point.sec_kwh_m3 - best.sec_kwh_m3
        saving_pct = 100.0 * saving / baseline_point.sec_kwh_m3
        if not baseline_point.feasible:
            message += (
                "; the baseline set-point violates the constraints, so the "
                "saving is not a like-for-like comparison"
            )

    return OptimizationResult(
        optimum=best,
        baseline=baseline_point,
        sec_saving_kwh_m3=saving,
        sec_saving_percent=saving_pct,
        max_permeate_tds_mg_l=float(max_permeate_tds_mg_l),
        min_recovery=float(min_recovery),
        min_permeate_flow_m3_h=min_permeate_flow_m3_h,
        pressure_bounds_bar=p_bounds,
        flow_bounds_m3_h=q_bounds,
        success=best.feasible,
        message=message,
        n_evaluations=cached.cache_info().misses,
    )
