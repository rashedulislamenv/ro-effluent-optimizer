"""Exercise every roopt tool on the SYNTHETIC sample data in this directory.

Usage (from the repository root)::

    python examples/run_demo.py

The trained model is written to a temporary directory and removed at the end.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from roopt import (  # noqa: E402
    OptimizationResult,
    ROInputs,
    SurrogateModel,
    check_compliance,
    load_limits,
    optimize_setpoint,
    physics_evaluator,
    simulate,
    surrogate_evaluator,
    train_surrogate,
)

FEED_TDS_MG_L = 5000.0
TEMPERATURE_C = 25.0
BASELINE = (18.0, 11.0)  # pressure (bar), feed flow (m3/h)
CONSTRAINTS = {
    "pressure_bounds": (10.0, 22.0),
    "flow_bounds": (8.0, 16.0),
    "max_permeate_tds_mg_l": 150.0,
    "min_recovery": 0.60,
    "min_permeate_flow_m3_h": 6.0,
    "baseline": BASELINE,
}


def demo_simulate() -> None:
    print("=== 1. simulate: single-stage RO, physics model ===")
    result = simulate(
        ROInputs(
            feed_flow_m3_h=10.0,
            feed_tds_mg_l=FEED_TDS_MG_L,
            pressure_bar=15.0,
            temperature_c=TEMPERATURE_C,
        )
    )
    print(f"permeate flow   {result.permeate_flow_m3_h:8.3f} m3/h")
    print(f"recovery        {100 * result.recovery:8.2f} %")
    print(f"permeate TDS    {result.permeate_tds_mg_l:8.1f} mg/L")
    print(f"salt rejection  {100 * result.salt_rejection:8.2f} %")
    print(f"brine TDS       {result.brine_tds_mg_l:8.1f} mg/L")
    print(f"SEC             {result.sec_kwh_m3:8.3f} kWh/m3")
    salt_in = 10.0 * FEED_TDS_MG_L
    salt_out = (
        result.permeate_flow_m3_h * result.permeate_tds_mg_l
        + result.brine_flow_m3_h * result.brine_tds_mg_l
    )
    print(f"salt balance error {abs(salt_in - salt_out) / salt_in:.2e} (relative)")


def demo_surrogate(model_path: Path) -> SurrogateModel:
    print("\n=== 2. train / predict: gradient-boosting surrogate ===")
    history = pd.read_csv(HERE / "operating_history_synthetic.csv")
    model = train_surrogate(history)
    print(f"trained on {model.n_samples} synthetic rows, {model.cv_folds}-fold CV:")
    for target, metric in model.cv_metrics.items():
        print(f"  {target:18s} R2 = {metric['r2']:.3f}   MAE = {metric['mae']:.4g}")
    model.save(model_path)
    reloaded = SurrogateModel.load(model_path)
    new_points = pd.read_csv(HERE / "new_operating_points.csv")
    print(reloaded.predict(new_points).round(3).to_string(index=False))
    return reloaded


def _print_optimum(label: str, result: OptimizationResult) -> None:
    opt, base = result.optimum, result.baseline
    print(f"[{label}] {result.message}")
    print(
        f"  optimum : P = {opt.pressure_bar:.2f} bar, Qf = {opt.feed_flow_m3_h:.2f} m3/h"
        f" -> permeate TDS {opt.permeate_tds_mg_l:.1f} mg/L, recovery "
        f"{100 * opt.recovery:.1f} %, SEC {opt.sec_kwh_m3:.3f} kWh/m3"
    )
    print(
        f"  baseline: P = {base.pressure_bar:.2f} bar, Qf = {base.feed_flow_m3_h:.2f} m3/h"
        f" -> permeate TDS {base.permeate_tds_mg_l:.1f} mg/L, recovery "
        f"{100 * base.recovery:.1f} %, SEC {base.sec_kwh_m3:.3f} kWh/m3"
    )
    print(
        f"  SEC saving vs baseline: {result.sec_saving_kwh_m3:.3f} kWh/m3 "
        f"({result.sec_saving_percent:.1f} %)"
    )


def demo_optimize(model: SurrogateModel) -> None:
    print("\n=== 3. optimize: minimum SEC subject to permeate TDS and recovery ===")
    base = ROInputs(
        feed_flow_m3_h=BASELINE[1],
        feed_tds_mg_l=FEED_TDS_MG_L,
        pressure_bar=BASELINE[0],
        temperature_c=TEMPERATURE_C,
    )
    physics = optimize_setpoint(physics_evaluator(base), refine=True, **CONSTRAINTS)
    _print_optimum("physics", physics)
    surrogate = optimize_setpoint(
        surrogate_evaluator(model, FEED_TDS_MG_L, TEMPERATURE_C),
        refine=False,
        **CONSTRAINTS,
    )
    _print_optimum("surrogate", surrogate)
    check = simulate(
        ROInputs(
            feed_flow_m3_h=surrogate.optimum.feed_flow_m3_h,
            feed_tds_mg_l=FEED_TDS_MG_L,
            pressure_bar=surrogate.optimum.pressure_bar,
            temperature_c=TEMPERATURE_C,
        )
    )
    print(
        "  physics model at the surrogate optimum: permeate TDS "
        f"{check.permeate_tds_mg_l:.1f} mg/L, recovery {100 * check.recovery:.1f} %, "
        f"permeate flow {check.permeate_flow_m3_h:.2f} m3/h, "
        f"SEC {check.sec_kwh_m3:.3f} kWh/m3"
    )


def demo_compliance() -> None:
    print("\n=== 4. compliance: synthetic monitoring vs ILLUSTRATIVE limits ===")
    monitoring = pd.read_csv(HERE / "effluent_monitoring_synthetic.csv")
    limits = load_limits(HERE / "example_permit_limits_illustrative.json")
    report = check_compliance(monitoring, limits)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(report.summary.round(2).to_string(index=False))
        print(f"\n{len(report.exceedances)} exceedances; first five:")
        print(report.exceedances.head(5).round(2).to_string(index=False))


def main() -> None:
    demo_simulate()
    with tempfile.TemporaryDirectory() as tmp:
        model = demo_surrogate(Path(tmp) / "surrogate.joblib")
    demo_optimize(model)
    demo_compliance()


if __name__ == "__main__":
    main()
