"""Command-line interface: ``python -m roopt.cli <tool> ...`` (or ``roopt <tool> ...``).

Subcommands: ``simulate``, ``train``, ``predict``, ``optimize``, ``compliance``.
Tabular input and output are CSV; single results and reports are JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from . import __version__
from .compliance import check_compliance, load_limits
from .optimizer import optimize_setpoint, physics_evaluator, surrogate_evaluator
from .simulator import BULK_AVERAGE_METHODS, ROInputs, simulate, simulate_table
from .surrogate import SurrogateModel, train_surrogate

_DEFAULTS = {f.name: f.default for f in fields(ROInputs)}


def _read_csv(path: str) -> pd.DataFrame:
    """Read a CSV file, raising ``FileNotFoundError`` with a clear message."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"input file not found: {path}")
    return pd.read_csv(path)


def _emit_json(payload: dict[str, Any], output: str | None) -> None:
    """Write ``payload`` as JSON to ``output`` (if given) and to stdout."""
    text = json.dumps(payload, indent=2)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    print(text)


def _rounded(payload: Any, digits: int = 6) -> Any:
    """Round every float in a nested structure for readable output."""
    if isinstance(payload, float):
        return round(payload, digits)
    if isinstance(payload, dict):
        return {k: _rounded(v, digits) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_rounded(v, digits) for v in payload]
    return payload


def _add_plant_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the membrane and equipment options shared by simulate and optimize."""
    group = parser.add_argument_group("membrane and equipment")
    group.add_argument("--area", type=float, default=_DEFAULTS["membrane_area_m2"],
                       help="membrane area, m2 (default: %(default)s)")
    group.add_argument("--a-coeff", type=float, default=_DEFAULTS["a_lmh_bar"],
                       help="water permeability A at 25 C, L m-2 h-1 bar-1 "
                            "(default: %(default)s)")
    group.add_argument("--b-coeff", type=float, default=_DEFAULTS["b_lmh"],
                       help="salt permeability B at 25 C, L m-2 h-1 "
                            "(default: %(default)s)")
    group.add_argument("--mass-transfer", type=float,
                       default=_DEFAULTS["mass_transfer_lmh"],
                       help="mass-transfer coefficient k, L m-2 h-1 "
                            "(default: %(default)s)")
    group.add_argument("--pump-efficiency", type=float,
                       default=_DEFAULTS["pump_efficiency"],
                       help="pump efficiency, 0-1 (default: %(default)s)")
    group.add_argument("--erd-efficiency", type=float,
                       default=_DEFAULTS["erd_efficiency"],
                       help="energy-recovery efficiency, 0-1 (default: %(default)s)")
    group.add_argument("--pressure-drop", type=float,
                       default=_DEFAULTS["pressure_drop_bar"],
                       help="feed-channel pressure drop, bar (default: %(default)s)")
    group.add_argument("--permeate-pressure", type=float,
                       default=_DEFAULTS["permeate_pressure_bar"],
                       help="permeate back-pressure, bar (default: %(default)s)")
    group.add_argument("--no-b-temperature-correction", action="store_true",
                       help="keep B at its 25 C value instead of scaling it "
                            "with the temperature correction factor")
    group.add_argument("--bulk-average", choices=BULK_AVERAGE_METHODS,
                       default=_DEFAULTS["bulk_average"],
                       help="feed/brine concentration averaging "
                            "(default: %(default)s)")


def _plant_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Translate the shared plant options into :class:`ROInputs` keywords."""
    return {
        "membrane_area_m2": args.area,
        "a_lmh_bar": args.a_coeff,
        "b_lmh": args.b_coeff,
        "mass_transfer_lmh": args.mass_transfer,
        "pump_efficiency": args.pump_efficiency,
        "erd_efficiency": args.erd_efficiency,
        "pressure_drop_bar": args.pressure_drop,
        "permeate_pressure_bar": args.permeate_pressure,
        "correct_b_for_temperature": not args.no_b_temperature_correction,
        "bulk_average": args.bulk_average,
    }


def _cmd_simulate(args: argparse.Namespace) -> int:
    kwargs = _plant_kwargs(args)
    operating = {
        "feed_flow_m3_h": args.feed_flow,
        "feed_tds_mg_l": args.feed_tds,
        "pressure_bar": args.pressure,
        "temperature_c": args.temperature,
    }
    kwargs.update({k: v for k, v in operating.items() if v is not None})
    if args.input:
        table = simulate_table(_read_csv(args.input), **kwargs)
        if args.output:
            table.to_csv(args.output, index=False)
            print(f"wrote {len(table)} rows to {args.output}")
        else:
            table.to_csv(sys.stdout, index=False, lineterminator="\n")
        return 0
    missing = [
        flag
        for flag, key in (
            ("--feed-flow", "feed_flow_m3_h"),
            ("--feed-tds", "feed_tds_mg_l"),
            ("--pressure", "pressure_bar"),
        )
        if key not in kwargs
    ]
    if missing:
        raise ValueError(
            f"{', '.join(missing)} required (or give --input with a CSV of "
            "operating points)"
        )
    _emit_json(_rounded(simulate(ROInputs(**kwargs)).to_dict()), args.output)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    model = train_surrogate(
        _read_csv(args.data),
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        cv_folds=args.cv_folds,
        random_state=args.seed,
    )
    model.save(args.model_out)
    summary = _rounded(model.summary())
    summary["model_file"] = args.model_out
    _emit_json(summary, args.metrics_out)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    model = SurrogateModel.load(args.model)
    predictions = model.predict(_read_csv(args.input))
    if args.output:
        predictions.to_csv(args.output, index=False)
        print(f"wrote {len(predictions)} rows to {args.output}")
    else:
        predictions.to_csv(sys.stdout, index=False, lineterminator="\n")
    n_outside = int((~predictions["within_training_range"]).sum())
    if n_outside:
        print(
            f"warning: {n_outside} row(s) lie outside the training range "
            "(extrapolation)",
            file=sys.stderr,
        )
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    pressure_bounds = (args.pressure_bounds[0], args.pressure_bounds[1])
    flow_bounds = (args.flow_bounds[0], args.flow_bounds[1])
    if (args.baseline_pressure is None) != (args.baseline_flow is None):
        raise ValueError(
            "--baseline-pressure and --baseline-flow must be given together"
        )
    baseline = (
        None
        if args.baseline_pressure is None
        else (args.baseline_pressure, args.baseline_flow)
    )
    if args.backend == "surrogate":
        if not args.model:
            raise ValueError("--model is required with --backend surrogate")
        model = SurrogateModel.load(args.model)
        for message in model.range_warnings(
            feed_tds_mg_l=args.feed_tds,
            temperature_c=args.temperature,
            pressure_bar=pressure_bounds,
            feed_flow_m3_h=flow_bounds,
        ):
            print(f"warning: {message}", file=sys.stderr)
        evaluator = surrogate_evaluator(model, args.feed_tds, args.temperature)
    else:
        base = ROInputs(
            feed_flow_m3_h=flow_bounds[0],
            feed_tds_mg_l=args.feed_tds,
            pressure_bar=pressure_bounds[0],
            temperature_c=args.temperature,
            **_plant_kwargs(args),
        )
        evaluator = physics_evaluator(base)
    result = optimize_setpoint(
        evaluator,
        pressure_bounds=pressure_bounds,
        flow_bounds=flow_bounds,
        max_permeate_tds_mg_l=args.max_permeate_tds,
        min_recovery=args.min_recovery,
        min_permeate_flow_m3_h=args.min_permeate_flow,
        baseline=baseline,
        refine=args.backend == "physics",
        seed=args.seed,
        maxiter=args.maxiter,
        popsize=args.popsize,
    )
    payload = {
        "backend": args.backend,
        "feed_tds_mg_l": args.feed_tds,
        "temperature_c": args.temperature,
        **result.to_dict(),
    }
    _emit_json(_rounded(payload), args.output)
    return 0 if result.success else 1


def _cmd_compliance(args: argparse.Namespace) -> int:
    report = check_compliance(
        _read_csv(args.data), load_limits(args.limits), date_column=args.date_column
    )
    if args.exceedances_out:
        report.exceedances.to_csv(args.exceedances_out, index=False)
    if args.summary_out:
        if args.summary_out.lower().endswith(".json"):
            records = json.loads(report.summary.to_json(orient="records"))
            Path(args.summary_out).write_text(
                json.dumps(records, indent=2) + "\n", encoding="utf-8"
            )
        else:
            report.summary.to_csv(args.summary_out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("Compliance summary")
        print(report.summary.round(2).to_string(index=False))
        print(f"\nExceedances: {len(report.exceedances)}")
        if len(report.exceedances) and not args.exceedances_out:
            print(report.exceedances.round(3).to_string(index=False))
    if args.exceedances_out:
        print(f"exceedance table written to {args.exceedances_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="roopt",
        description="Screening tools for reverse-osmosis treatment of industrial "
                    "wastewater: simulation, surrogate modelling, energy "
                    "optimisation and effluent compliance checking.",
    )
    parser.add_argument("--version", action="version", version=f"roopt {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="steady-state single-stage RO model")
    p.add_argument("--feed-flow", type=float, help="feed flow, m3/h")
    p.add_argument("--feed-tds", type=float, help="feed TDS as NaCl, mg/L")
    p.add_argument("--pressure", type=float, help="applied feed pressure, bar")
    p.add_argument("--temperature", type=float,
                   help=f"feed temperature, C (default: {_DEFAULTS['temperature_c']})")
    p.add_argument("--input", help="CSV of operating points (columns named "
                                   "feed_flow_m3_h, feed_tds_mg_l, pressure_bar, "
                                   "temperature_c, ...) for a batch run")
    p.add_argument("--output", help="output file (JSON for one point, CSV for "
                                    "a batch run)")
    _add_plant_arguments(p)
    p.set_defaults(func=_cmd_simulate)

    p = sub.add_parser("train", help="fit the gradient-boosting surrogate")
    p.add_argument("--data", required=True, help="historical operating data CSV")
    p.add_argument("--model-out", required=True, help="model file to write (joblib)")
    p.add_argument("--metrics-out", help="optional JSON file for the CV metrics")
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("predict", help="predict with a trained surrogate")
    p.add_argument("--model", required=True, help="model file written by train")
    p.add_argument("--input", required=True, help="CSV of operating points")
    p.add_argument("--output", help="CSV file to write (default: stdout)")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("optimize", help="minimum-energy set-point under constraints")
    p.add_argument("--backend", choices=("physics", "surrogate"), default="physics")
    p.add_argument("--model", help="surrogate model file (backend surrogate)")
    p.add_argument("--feed-tds", type=float, required=True,
                   help="feed TDS as NaCl, mg/L")
    p.add_argument("--temperature", type=float, default=_DEFAULTS["temperature_c"],
                   help="feed temperature, C (default: %(default)s)")
    p.add_argument("--pressure-bounds", type=float, nargs=2, required=True,
                   metavar=("LOW", "HIGH"), help="pressure search range, bar")
    p.add_argument("--flow-bounds", type=float, nargs=2, required=True,
                   metavar=("LOW", "HIGH"), help="feed-flow search range, m3/h")
    p.add_argument("--max-permeate-tds", type=float, required=True,
                   help="permeate TDS limit, mg/L")
    p.add_argument("--min-recovery", type=float, required=True,
                   help="minimum recovery, fraction 0-1")
    p.add_argument("--min-permeate-flow", type=float,
                   help="optional minimum permeate flow, m3/h")
    p.add_argument("--baseline-pressure", type=float,
                   help="baseline set-point pressure, bar")
    p.add_argument("--baseline-flow", type=float,
                   help="baseline set-point feed flow, m3/h")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--maxiter", type=int, default=100)
    p.add_argument("--popsize", type=int, default=20)
    p.add_argument("--output", help="optional JSON file for the result")
    _add_plant_arguments(p)
    p.set_defaults(func=_cmd_optimize)

    p = sub.add_parser("compliance", help="check monitoring data against limits")
    p.add_argument("--data", required=True, help="effluent monitoring CSV")
    p.add_argument("--limits", required=True, help="permit limits JSON")
    p.add_argument("--date-column", default="date")
    p.add_argument("--exceedances-out", help="CSV file for the exceedance table")
    p.add_argument("--summary-out", help="CSV or JSON file for the summary")
    p.set_defaults(func=_cmd_compliance)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return the process exit code.

    Exit codes: 0 success, 1 optimisation finished without a feasible
    set-point, 2 invalid input.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
