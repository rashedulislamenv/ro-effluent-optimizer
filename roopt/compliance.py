"""Effluent monitoring compliance check against user-supplied permit limits.

Definitions used by this module (permits differ; check yours):

* **Daily value** of a parameter: arithmetic mean of all samples of that
  parameter taken on one calendar day.
* **Daily maximum limit** ``daily_max``: exceeded when
  ``daily value > daily_max``.
* **Daily minimum limit** ``daily_min`` (optional, e.g. pH): violated when
  ``daily value < daily_min``.
* **Monthly average limit** ``monthly_avg``: exceeded when the arithmetic
  mean of the daily values of a calendar month is greater than
  ``monthly_avg``.
* **Compliance rate**::

      rate_pct = 100 * (periods without exceedance) / (periods monitored)

  computed separately for days and for months.
* **Longest exceedance run**: the largest number of consecutive *monitored*
  days (days that have a daily value) on which a daily limit was exceeded.

Limits are read from a JSON file of the form::

    {
      "parameters": {
        "tds_mg_l": {"daily_max": 2100, "monthly_avg": 1800},
        "ph":       {"daily_min": 6.0, "daily_max": 9.0}
      }
    }

Limit values are in the same units as the corresponding CSV column.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

_LIMIT_KEYS = ("daily_max", "daily_min", "monthly_avg")

EXCEEDANCE_COLUMNS = [
    "parameter",
    "limit_type",
    "period",
    "value",
    "limit",
    "exceedance",
]


@dataclass(frozen=True)
class ParameterLimit:
    """Permit limits of one monitored parameter (None = no such limit)."""

    daily_max: float | None = None
    daily_min: float | None = None
    monthly_avg: float | None = None


@dataclass(frozen=True)
class ComplianceReport:
    """Result of :func:`check_compliance`.

    Attributes
    ----------
    exceedances : one row per exceedance with columns ``parameter``,
        ``limit_type`` (``daily_max``, ``daily_min`` or ``monthly_avg``),
        ``period`` (``YYYY-MM-DD`` or ``YYYY-MM``), ``value``, ``limit`` and
        ``exceedance`` (amount beyond the limit, always positive).
    summary : one row per parameter with monitoring counts, exceedance
        counts, compliance rates in percent and the longest exceedance run.
    """

    exceedances: pd.DataFrame
    summary: pd.DataFrame


def parse_limits(raw: Any) -> dict[str, ParameterLimit]:
    """Validate a decoded limits document and return limits per parameter."""
    if not isinstance(raw, dict) or not isinstance(raw.get("parameters"), dict):
        raise ValueError('limits must be a JSON object with a "parameters" object')
    if not raw["parameters"]:
        raise ValueError('limits "parameters" is empty')
    limits: dict[str, ParameterLimit] = {}
    for name, spec in raw["parameters"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"limits for {name!r} must be an object")
        unknown = sorted(set(spec) - set(_LIMIT_KEYS))
        if unknown:
            raise ValueError(
                f"unknown limit key(s) for {name!r}: {', '.join(unknown)}; "
                f"allowed keys are {', '.join(_LIMIT_KEYS)}"
            )
        if not spec:
            raise ValueError(f"no limits given for {name!r}")
        values: dict[str, float] = {}
        for key, value in spec.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"limit {name}.{key} must be a finite number")
            values[key] = float(value)
        if (
            "daily_min" in values
            and "daily_max" in values
            and values["daily_min"] > values["daily_max"]
        ):
            raise ValueError(f"{name}: daily_min is greater than daily_max")
        limits[name] = ParameterLimit(**values)
    return limits


def load_limits(path: str | Path) -> dict[str, ParameterLimit]:
    """Read and validate a permit-limits JSON file."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return parse_limits(raw)


def _longest_run(flags: pd.Series) -> tuple[int, str | None, str | None]:
    """Longest run of True values in a date-indexed boolean series.

    Returns ``(length, first date, last date)`` with ISO dates, or
    ``(0, None, None)`` if there is no True value.
    """
    best_len, best_start, best_end = 0, None, None
    run_len, run_start = 0, None
    for day, flag in flags.items():
        if flag:
            if run_len == 0:
                run_start = day
            run_len += 1
            if run_len > best_len:
                best_len, best_start, best_end = run_len, run_start, day
        else:
            run_len = 0
    if best_len == 0:
        return 0, None, None
    return best_len, best_start.date().isoformat(), best_end.date().isoformat()


def check_compliance(
    data: pd.DataFrame,
    limits: dict[str, ParameterLimit],
    date_column: str = "date",
) -> ComplianceReport:
    """Check a monitoring time series against permit limits.

    Parameters
    ----------
    data : DataFrame with a date (or timestamp) column and one numeric
        column per monitored parameter. Missing values are ignored.
    limits : mapping column name -> :class:`ParameterLimit`.
    date_column : name of the date column.

    Returns
    -------
    ComplianceReport
    """
    if not limits:
        raise ValueError("no limits supplied")
    if date_column not in data.columns:
        raise ValueError(f"date column {date_column!r} not found in the data")
    missing = [name for name in limits if name not in data.columns]
    if missing:
        raise ValueError(
            f"parameter(s) in the limits but not in the data: {', '.join(missing)}"
        )
    try:
        days = pd.to_datetime(data[date_column]).dt.normalize()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"could not parse dates in {date_column!r}: {exc}") from exc
    if days.isna().any():
        raise ValueError(f"missing dates in column {date_column!r}")

    exceedance_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for name, limit in limits.items():
        try:
            values = pd.to_numeric(data[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"column {name!r} must be numeric: {exc}") from exc
        daily = values.groupby(days).mean().dropna().sort_index()
        if daily.empty:
            raise ValueError(f"column {name!r} has no numeric values")

        over = pd.Series(False, index=daily.index)
        has_daily_limit = limit.daily_max is not None or limit.daily_min is not None
        if limit.daily_max is not None:
            above = daily > limit.daily_max
            over |= above
            for day, value in daily[above].items():
                exceedance_rows.append(
                    {
                        "parameter": name,
                        "limit_type": "daily_max",
                        "period": day.date().isoformat(),
                        "value": float(value),
                        "limit": limit.daily_max,
                        "exceedance": float(value - limit.daily_max),
                    }
                )
        if limit.daily_min is not None:
            below = daily < limit.daily_min
            over |= below
            for day, value in daily[below].items():
                exceedance_rows.append(
                    {
                        "parameter": name,
                        "limit_type": "daily_min",
                        "period": day.date().isoformat(),
                        "value": float(value),
                        "limit": limit.daily_min,
                        "exceedance": float(limit.daily_min - value),
                    }
                )

        monthly = daily.groupby(daily.index.to_period("M")).mean()
        n_month_exceed = None
        monthly_rate = None
        if limit.monthly_avg is not None:
            month_over = monthly > limit.monthly_avg
            n_month_exceed = int(month_over.sum())
            monthly_rate = 100.0 * (1.0 - n_month_exceed / len(monthly))
            for month, value in monthly[month_over].items():
                exceedance_rows.append(
                    {
                        "parameter": name,
                        "limit_type": "monthly_avg",
                        "period": str(month),
                        "value": float(value),
                        "limit": limit.monthly_avg,
                        "exceedance": float(value - limit.monthly_avg),
                    }
                )

        run_len, run_start, run_end = _longest_run(over)
        n_daily_exceed = int(over.sum())
        summary_rows.append(
            {
                "parameter": name,
                "days_monitored": int(len(daily)),
                "daily_exceedances": n_daily_exceed if has_daily_limit else None,
                "daily_compliance_pct": (
                    100.0 * (1.0 - n_daily_exceed / len(daily))
                    if has_daily_limit
                    else None
                ),
                "months_monitored": int(len(monthly)),
                "monthly_exceedances": n_month_exceed,
                "monthly_compliance_pct": monthly_rate,
                "longest_exceedance_run_days": run_len if has_daily_limit else None,
                "longest_run_start": run_start,
                "longest_run_end": run_end,
            }
        )

    exceedances = pd.DataFrame(exceedance_rows, columns=EXCEEDANCE_COLUMNS)
    exceedances = exceedances.sort_values(
        ["parameter", "limit_type", "period"], ignore_index=True
    )
    summary = pd.DataFrame(summary_rows).astype(
        {
            "daily_exceedances": "Int64",
            "monthly_exceedances": "Int64",
            "longest_exceedance_run_days": "Int64",
        }
    )
    return ComplianceReport(exceedances=exceedances, summary=summary)
