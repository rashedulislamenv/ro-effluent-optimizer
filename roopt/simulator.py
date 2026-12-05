"""Steady-state single-stage reverse-osmosis (RO) model.

The stage is treated as one lumped membrane element described by the
solution-diffusion model with film-theory concentration polarisation.

Units used throughout
---------------------
* flow: m3/h
* concentration (TDS, as NaCl equivalent): mg/L
* pressure: bar (gauge)
* temperature: degrees Celsius
* membrane area: m2
* water flux ``Jw``: L m-2 h-1 (LMH)
* water permeability ``A``: L m-2 h-1 bar-1, referenced to 25 C
* salt permeability ``B``: L m-2 h-1, referenced to 25 C
* mass-transfer coefficient ``k``: L m-2 h-1 (1 LMH = 2.778e-7 m/s)
* specific energy consumption (SEC): kWh per m3 of permeate

Model equations
---------------
Water flux (solution-diffusion)::

    Jw = A_T * (dP - dPi)
    dP  = P_feed - dP_drop / 2 - P_permeate
    dPi = pi(Cm) - pi(Cp)

Salt flux and permeate concentration::

    Js = B_T * (Cm - Cp),        Cp = Js / Jw

Osmotic pressure (van 't Hoff, TDS as NaCl)::

    pi = i * (C / M_NaCl) * R * T,   i = 2, M_NaCl = 58 443 mg/mol,
                                     R = 0.0831446 L bar mol-1 K-1

Concentration polarisation (film model)::

    (Cm - Cp) / (Cb_avg - Cp) = exp(Jw / k)

Bulk feed-side concentration ``Cb_avg`` is the log-mean (default) or the
arithmetic mean of the feed and brine concentrations.

Mass balances::

    Qf = Qp + Qb,        Qf * Cf = Qp * Cp + Qb * Cb

Temperature correction of the permeabilities::

    TCF = exp[ K * (1/298.15 - 1/(273.15 + T)) ],
    K = 2640 for T >= 25 C, K = 3020 for T < 25 C

Energy::

    W_pump = P_feed * Qf / 36                      (hydraulic power, kW)
    W_erd  = eta_erd * (P_feed - dP_drop) * Qb / 36
    SEC    = (W_pump - W_erd) / (eta_pump * Qp)

where 1 bar m3 = 1/36 kWh.

The coupled equations are solved by nested bracketed root finding (Brent's
method): an inner iteration for ``Cp`` at a given flux and an outer iteration
for the flux itself.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import pandas as pd
from scipy.optimize import brentq

#: Universal gas constant, L bar mol-1 K-1.
R_GAS_L_BAR_PER_MOL_K = 0.0831446
#: Molar mass of NaCl, mg/mol.
NACL_MOLAR_MASS_MG_PER_MOL = 58443.0
#: van 't Hoff factor for fully dissociated NaCl.
VANT_HOFF_FACTOR = 2.0
#: Conversion from bar m3 to kWh.
KWH_PER_BAR_M3 = 1.0 / 36.0
#: Reference temperature of the A and B coefficients, K.
REFERENCE_TEMPERATURE_K = 298.15

BULK_AVERAGE_METHODS = ("log-mean", "arithmetic")


@dataclass(frozen=True)
class ROInputs:
    """Operating point and membrane parameters of a single RO stage.

    Attributes
    ----------
    feed_flow_m3_h : feed flow rate, m3/h (> 0).
    feed_tds_mg_l : feed total dissolved solids as NaCl equivalent, mg/L (> 0).
    pressure_bar : applied feed pressure at the stage inlet, bar gauge.
    temperature_c : feed temperature, C (0 < T < 50).
    membrane_area_m2 : total active membrane area, m2 (> 0).
    a_lmh_bar : water permeability A at 25 C, L m-2 h-1 bar-1 (> 0).
    b_lmh : salt permeability B at 25 C, L m-2 h-1 (>= 0).
    mass_transfer_lmh : feed-side mass-transfer coefficient k, L m-2 h-1 (> 0).
    pump_efficiency : overall high-pressure pump efficiency, 0 < eta <= 1.
    erd_efficiency : fraction of the brine hydraulic energy returned to the
        feed by an energy-recovery device, 0 <= eta <= 1 (0 = no device).
    pressure_drop_bar : feed-channel pressure drop across the stage, bar (>= 0).
    permeate_pressure_bar : permeate back-pressure, bar (>= 0).
    correct_b_for_temperature : if True the same temperature correction
        factor is applied to B as to A; if False B is kept at its 25 C value.
    bulk_average : ``"log-mean"`` or ``"arithmetic"`` averaging of the feed and
        brine concentrations.
    """

    feed_flow_m3_h: float
    feed_tds_mg_l: float
    pressure_bar: float
    temperature_c: float = 25.0
    membrane_area_m2: float = 260.0
    a_lmh_bar: float = 3.0
    b_lmh: float = 0.3
    mass_transfer_lmh: float = 100.0
    pump_efficiency: float = 0.80
    erd_efficiency: float = 0.0
    pressure_drop_bar: float = 0.5
    permeate_pressure_bar: float = 0.0
    correct_b_for_temperature: bool = True
    bulk_average: str = "log-mean"

    def validate(self) -> None:
        """Raise ``ValueError`` with a clear message if any input is invalid."""
        numeric = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("correct_b_for_temperature", "bulk_average")
        }
        for name, value in numeric.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        for name in (
            "feed_flow_m3_h",
            "feed_tds_mg_l",
            "pressure_bar",
            "membrane_area_m2",
            "a_lmh_bar",
            "mass_transfer_lmh",
        ):
            if numeric[name] <= 0:
                raise ValueError(f"{name} must be > 0, got {numeric[name]}")
        for name in ("b_lmh", "pressure_drop_bar", "permeate_pressure_bar"):
            if numeric[name] < 0:
                raise ValueError(f"{name} must be >= 0, got {numeric[name]}")
        if not 0.0 < self.temperature_c < 50.0:
            raise ValueError(
                f"temperature_c must be between 0 and 50 C, got {self.temperature_c}"
            )
        if not 0.0 < self.pump_efficiency <= 1.0:
            raise ValueError(
                f"pump_efficiency must be in (0, 1], got {self.pump_efficiency}"
            )
        if not 0.0 <= self.erd_efficiency <= 1.0:
            raise ValueError(
                f"erd_efficiency must be in [0, 1], got {self.erd_efficiency}"
            )
        if self.bulk_average not in BULK_AVERAGE_METHODS:
            raise ValueError(
                f"bulk_average must be one of {BULK_AVERAGE_METHODS}, "
                f"got {self.bulk_average!r}"
            )
        if self.pressure_drop_bar >= self.pressure_bar:
            raise ValueError(
                "pressure_drop_bar must be smaller than pressure_bar "
                f"({self.pressure_drop_bar} >= {self.pressure_bar})"
            )
        if self.transmembrane_pressure_bar <= 0:
            raise ValueError(
                "mean transmembrane pressure (pressure_bar - pressure_drop_bar/2 "
                "- permeate_pressure_bar) must be > 0, got "
                f"{self.transmembrane_pressure_bar:.4g} bar"
            )

    @property
    def transmembrane_pressure_bar(self) -> float:
        """Mean hydraulic pressure difference dP = P - dP_drop/2 - P_perm, bar."""
        return (
            self.pressure_bar
            - 0.5 * self.pressure_drop_bar
            - self.permeate_pressure_bar
        )


@dataclass(frozen=True)
class ROResult:
    """Converged steady-state solution of the RO stage.

    All concentrations are mg/L, flows m3/h, pressures bar, powers kW.
    ``recovery`` and ``salt_rejection`` are fractions (0-1).
    """

    permeate_flow_m3_h: float
    brine_flow_m3_h: float
    recovery: float
    permeate_tds_mg_l: float
    brine_tds_mg_l: float
    salt_rejection: float
    sec_kwh_m3: float
    water_flux_lmh: float
    salt_flux_g_m2_h: float
    bulk_average_tds_mg_l: float
    membrane_wall_tds_mg_l: float
    polarisation_factor: float
    osmotic_pressure_difference_bar: float
    net_driving_pressure_bar: float
    temperature_correction_factor: float
    pump_power_kw: float
    erd_recovered_power_kw: float
    solver_iterations: int

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain dictionary (JSON serialisable)."""
        return asdict(self)


def osmotic_pressure_bar(tds_mg_l: float, temperature_c: float) -> float:
    """Osmotic pressure from the van 't Hoff equation, bar.

    ``pi = i * (C / M_NaCl) * R * T`` with TDS taken as NaCl equivalent,
    ``C`` in mg/L, ``M_NaCl`` in mg/mol and ``T`` in kelvin.
    """
    if tds_mg_l < 0:
        raise ValueError(f"tds_mg_l must be >= 0, got {tds_mg_l}")
    molarity = tds_mg_l / NACL_MOLAR_MASS_MG_PER_MOL
    return (
        VANT_HOFF_FACTOR
        * molarity
        * R_GAS_L_BAR_PER_MOL_K
        * (temperature_c + 273.15)
    )


def temperature_correction_factor(temperature_c: float) -> float:
    """Temperature correction factor (TCF) for membrane permeability.

    ``TCF = exp[K * (1/298.15 - 1/(273.15 + T))]`` with ``K = 2640`` for
    ``T >= 25 C`` and ``K = 3020`` for ``T < 25 C``. TCF = 1 at 25 C.
    """
    if not 0.0 < temperature_c < 50.0:
        raise ValueError(
            f"temperature_c must be between 0 and 50 C, got {temperature_c}"
        )
    k = 2640.0 if temperature_c >= 25.0 else 3020.0
    return math.exp(
        k * (1.0 / REFERENCE_TEMPERATURE_K - 1.0 / (temperature_c + 273.15))
    )


def _bulk_average(cf: float, cb: float, method: str) -> float:
    """Average feed-side bulk concentration between inlet ``cf`` and outlet ``cb``."""
    if method == "arithmetic":
        return 0.5 * (cf + cb)
    if cb - cf <= 1e-12 * cf:
        return cf
    return (cb - cf) / math.log(cb / cf)


def _concentrations_at_flux(
    jw: float, inp: ROInputs, b_t: float
) -> tuple[float, float, float]:
    """Solve the salt balance at a fixed water flux ``jw`` (> 0, LMH).

    Returns ``(Cp, Cb_avg, Cm)`` in mg/L. Combining ``Cp = B (Cm - Cp) / Jw``
    with the film model gives ``Cp = g * Cb_avg`` where
    ``g = B e / (Jw + B e)`` and ``e = exp(Jw / k)``; ``Cb_avg`` itself
    depends on ``Cp`` through the brine mass balance, so ``Cp`` is found by
    bracketed root finding on ``[0, Cf]``.
    """
    cf = inp.feed_tds_mg_l
    recovery = jw * inp.membrane_area_m2 / 1000.0 / inp.feed_flow_m3_h
    e = math.exp(jw / inp.mass_transfer_lmh)
    g = b_t * e / (jw + b_t * e)

    def residual(cp: float) -> float:
        cb = (cf - recovery * cp) / (1.0 - recovery)
        return g * _bulk_average(cf, cb, inp.bulk_average) - cp

    cp = brentq(residual, 0.0, cf, xtol=1e-10, rtol=1e-12)
    cb = (cf - recovery * cp) / (1.0 - recovery)
    c_avg = _bulk_average(cf, cb, inp.bulk_average)
    cm = cp + (c_avg - cp) * e
    return cp, c_avg, cm


def simulate(inputs: ROInputs) -> ROResult:
    """Solve the steady-state RO stage for one operating point.

    Parameters
    ----------
    inputs : validated :class:`ROInputs`.

    Returns
    -------
    ROResult
        Permeate flow, recovery, permeate and brine TDS, salt rejection,
        specific energy consumption and intermediate quantities.

    Raises
    ------
    ValueError
        If the inputs are invalid.
    """
    inputs.validate()
    tcf = temperature_correction_factor(inputs.temperature_c)
    a_t = inputs.a_lmh_bar * tcf
    b_t = inputs.b_lmh * tcf if inputs.correct_b_for_temperature else inputs.b_lmh
    dp = inputs.transmembrane_pressure_bar
    temp = inputs.temperature_c

    def flux_residual(jw: float) -> float:
        """A_T (dP - dPi(Jw)) - Jw; positive at Jw = 0, decreasing in Jw."""
        if jw == 0.0:
            return a_t * dp
        cp, _, cm = _concentrations_at_flux(jw, inputs, b_t)
        dpi = osmotic_pressure_bar(cm, temp) - osmotic_pressure_bar(cp, temp)
        return a_t * (dp - dpi) - jw

    # Upper bracket: flux cannot exceed the osmotic-free flux A_T dP, must
    # leave some brine (recovery < 1), and is capped so exp(Jw/k) cannot
    # overflow for very small mass-transfer coefficients.
    flux_all_feed = inputs.feed_flow_m3_h * 1000.0 / inputs.membrane_area_m2
    jw_upper = min(
        a_t * dp, flux_all_feed * (1.0 - 1e-9), 600.0 * inputs.mass_transfer_lmh
    )
    if flux_residual(jw_upper) > 0.0:
        raise ValueError(
            "no steady-state solution with recovery below 100 %: the feed flow "
            "is too small for this membrane area and pressure"
        )
    jw, info = brentq(
        flux_residual, 0.0, jw_upper, xtol=1e-10, rtol=1e-12, full_output=True
    )

    cp, c_avg, cm = _concentrations_at_flux(jw, inputs, b_t)
    qf = inputs.feed_flow_m3_h
    cf = inputs.feed_tds_mg_l
    qp = jw * inputs.membrane_area_m2 / 1000.0
    qb = qf - qp
    cb = (qf * cf - qp * cp) / qb
    dpi = osmotic_pressure_bar(cm, temp) - osmotic_pressure_bar(cp, temp)

    pump_hydraulic_kw = inputs.pressure_bar * qf * KWH_PER_BAR_M3
    erd_kw = (
        inputs.erd_efficiency
        * (inputs.pressure_bar - inputs.pressure_drop_bar)
        * qb
        * KWH_PER_BAR_M3
    )
    pump_electrical_kw = (pump_hydraulic_kw - erd_kw) / inputs.pump_efficiency

    return ROResult(
        permeate_flow_m3_h=qp,
        brine_flow_m3_h=qb,
        recovery=qp / qf,
        permeate_tds_mg_l=cp,
        brine_tds_mg_l=cb,
        salt_rejection=1.0 - cp / cf,
        sec_kwh_m3=pump_electrical_kw / qp,
        water_flux_lmh=jw,
        salt_flux_g_m2_h=b_t * (cm - cp) / 1000.0,
        bulk_average_tds_mg_l=c_avg,
        membrane_wall_tds_mg_l=cm,
        polarisation_factor=cm / c_avg,
        osmotic_pressure_difference_bar=dpi,
        net_driving_pressure_bar=dp - dpi,
        temperature_correction_factor=tcf,
        pump_power_kw=pump_electrical_kw,
        erd_recovered_power_kw=erd_kw,
        solver_iterations=info.iterations,
    )


#: Numeric :class:`ROInputs` fields that may be supplied as CSV columns.
NUMERIC_INPUT_FIELDS: tuple[str, ...] = tuple(
    f.name
    for f in fields(ROInputs)
    if f.name not in ("correct_b_for_temperature", "bulk_average")
)


def simulate_table(points: pd.DataFrame, **fixed: Any) -> pd.DataFrame:
    """Simulate every row of a table of operating points.

    Parameters
    ----------
    points : DataFrame whose columns are named after numeric
        :class:`ROInputs` fields (for example ``feed_flow_m3_h``,
        ``feed_tds_mg_l``, ``pressure_bar``, ``temperature_c``). Other
        columns are carried through unchanged.
    **fixed : :class:`ROInputs` fields applied to every row; a column of the
        same name in ``points`` takes precedence.

    Returns
    -------
    DataFrame
        The input table with one column per :class:`ROResult` field appended.
    """
    if len(points) == 0:
        raise ValueError("the table of operating points is empty")
    varying = [c for c in points.columns if c in NUMERIC_INPUT_FIELDS]
    provided = set(varying) | set(fixed)
    missing = [
        name
        for name in ("feed_flow_m3_h", "feed_tds_mg_l", "pressure_bar")
        if name not in provided
    ]
    if missing:
        raise ValueError(f"missing required input column(s): {', '.join(missing)}")

    rows = []
    for row_number, (_, row) in enumerate(points.iterrows(), start=1):
        kwargs = dict(fixed)
        try:
            kwargs.update({name: float(row[name]) for name in varying})
            rows.append(simulate(ROInputs(**kwargs)).to_dict())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {row_number}: {exc}") from exc
    results = pd.DataFrame(rows, index=points.index)
    return pd.concat([points, results], axis=1)
