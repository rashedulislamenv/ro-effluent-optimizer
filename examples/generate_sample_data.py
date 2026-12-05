"""Generate the SYNTHETIC sample data shipped in this directory.

Nothing produced here is a measurement from a real plant. The script is
seeded, so running it again reproduces the same files:

* ``operating_history_synthetic.csv`` - 500 "historical" operating points.
  Feed TDS, temperature, pressure and feed flow are drawn uniformly at
  random; permeate TDS, recovery and SEC are computed with
  ``roopt.simulator`` (default membrane parameters) and multiplied by
  Gaussian "measurement" noise (3 %, 1 % and 2 % standard deviation).
* ``new_operating_points.csv`` - five operating points for the predict tool.
* ``effluent_monitoring_synthetic.csv`` - one year of daily effluent values
  (TDS, COD, TSS, pH) from first-order autoregressive random series with an
  inserted high-TDS episode and a few missing values.

Usage (from the repository root)::

    python examples/generate_sample_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from roopt.simulator import ROInputs, simulate  # noqa: E402

SEED = 20260101
N_OPERATING_POINTS = 500


def make_operating_history(rng: np.random.Generator) -> pd.DataFrame:
    """Simulate random operating points and add multiplicative noise."""
    rows = []
    for _ in range(N_OPERATING_POINTS):
        feed_tds = rng.uniform(2000.0, 8000.0)
        temperature = rng.uniform(15.0, 35.0)
        pressure = rng.uniform(10.0, 22.0)
        feed_flow = rng.uniform(8.0, 16.0)
        result = simulate(
            ROInputs(
                feed_flow_m3_h=feed_flow,
                feed_tds_mg_l=feed_tds,
                pressure_bar=pressure,
                temperature_c=temperature,
            )
        )
        rows.append(
            {
                "feed_tds_mg_l": round(feed_tds, 1),
                "temperature_c": round(temperature, 2),
                "pressure_bar": round(pressure, 2),
                "feed_flow_m3_h": round(feed_flow, 2),
                "permeate_tds_mg_l": round(
                    result.permeate_tds_mg_l * rng.normal(1.0, 0.03), 2
                ),
                "recovery": round(
                    min(result.recovery * rng.normal(1.0, 0.01), 0.99), 4
                ),
                "sec_kwh_m3": round(result.sec_kwh_m3 * rng.normal(1.0, 0.02), 4),
            }
        )
    return pd.DataFrame(rows)


def make_new_points() -> pd.DataFrame:
    """Five operating points inside the range of the synthetic history."""
    return pd.DataFrame(
        {
            "feed_tds_mg_l": [3000.0, 4000.0, 5000.0, 6000.0, 7000.0],
            "temperature_c": [20.0, 25.0, 25.0, 30.0, 28.0],
            "pressure_bar": [12.0, 14.0, 16.0, 18.0, 20.0],
            "feed_flow_m3_h": [10.0, 10.0, 11.0, 12.0, 12.0],
        }
    )


def _ar1(rng: np.random.Generator, n: int, mean: float, sd: float, phi: float) -> np.ndarray:
    """First-order autoregressive series with stationary mean and std."""
    values = np.empty(n)
    deviation = rng.normal(0.0, sd)
    innovation_sd = sd * np.sqrt(1.0 - phi**2)
    for i in range(n):
        deviation = phi * deviation + rng.normal(0.0, innovation_sd)
        values[i] = mean + deviation
    return values


def make_effluent_monitoring(rng: np.random.Generator) -> pd.DataFrame:
    """One year of synthetic daily effluent monitoring values."""
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    n = len(dates)
    tds = _ar1(rng, n, mean=1500.0, sd=220.0, phi=0.7)
    episode = (dates >= "2025-08-10") & (dates <= "2025-08-24")
    tds[episode] += 650.0
    cod = np.clip(_ar1(rng, n, mean=150.0, sd=40.0, phi=0.5), 20.0, None)
    tss = np.clip(_ar1(rng, n, mean=45.0, sd=18.0, phi=0.4), 2.0, None)
    ph = _ar1(rng, n, mean=7.6, sd=0.55, phi=0.6)
    frame = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "tds_mg_l": np.round(tds, 0),
            "cod_mg_l": np.round(cod, 1),
            "tss_mg_l": np.round(tss, 1),
            "ph": np.round(ph, 2),
        }
    )
    for column in ("cod_mg_l", "tss_mg_l"):
        frame.loc[rng.choice(n, size=6, replace=False), column] = np.nan
    return frame


def main() -> None:
    """Write the three synthetic CSV files next to this script."""
    rng = np.random.default_rng(SEED)
    outputs = {
        "operating_history_synthetic.csv": make_operating_history(rng),
        "new_operating_points.csv": make_new_points(),
        "effluent_monitoring_synthetic.csv": make_effluent_monitoring(rng),
    }
    for name, frame in outputs.items():
        frame.to_csv(HERE / name, index=False)
        print(f"wrote {name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
