"""Tests for the command-line interface (roopt.cli)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from roopt.cli import main
from roopt.simulator import ROInputs, simulate
from test_surrogate import make_training_data

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run_cli(*argv: str) -> tuple[int, str, str]:
    """Run the CLI in-process and return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.history = cls.dir / "history.csv"
        make_training_data().to_csv(cls.history, index=False)
        cls.model = cls.dir / "model.joblib"
        cls.train_result = run_cli(
            "train", "--data", cls.history, "--model-out", cls.model,
            "--n-estimators", "80", "--cv-folds", "3",
            "--metrics-out", cls.dir / "metrics.json",
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_simulate_single_point(self):
        out_file = self.dir / "sim.json"
        code, out, _ = run_cli(
            "simulate", "--feed-flow", "10", "--feed-tds", "5000",
            "--pressure", "15", "--output", out_file,
        )
        self.assertEqual(code, 0)
        expected = simulate(ROInputs(10.0, 5000.0, 15.0))
        for payload in (json.loads(out), json.loads(out_file.read_text("utf-8"))):
            self.assertAlmostEqual(payload["recovery"], expected.recovery, places=6)
            self.assertAlmostEqual(payload["sec_kwh_m3"], expected.sec_kwh_m3, places=6)

    def test_simulate_batch(self):
        points = self.dir / "points.csv"
        pd.read_csv(self.history)[
            ["feed_tds_mg_l", "temperature_c", "pressure_bar", "feed_flow_m3_h"]
        ].head(4).to_csv(points, index=False)
        out_file = self.dir / "sim.csv"
        code, _, _ = run_cli("simulate", "--input", points, "--output", out_file)
        self.assertEqual(code, 0)
        table = pd.read_csv(out_file)
        self.assertEqual(len(table), 4)
        self.assertIn("permeate_tds_mg_l", table.columns)
        code, out, _ = run_cli("simulate", "--input", points)
        self.assertEqual(code, 0)
        self.assertEqual(len(pd.read_csv(io.StringIO(out))), 4)

    def test_simulate_errors(self):
        code, _, err = run_cli("simulate", "--feed-flow", "10")
        self.assertEqual(code, 2)
        self.assertIn("--feed-tds", err)
        code, _, err = run_cli(
            "simulate", "--feed-flow", "10", "--feed-tds", "5000", "--pressure", "-3"
        )
        self.assertEqual(code, 2)
        self.assertIn("pressure_bar", err)
        code, _, err = run_cli("simulate", "--input", self.dir / "absent.csv")
        self.assertEqual(code, 2)
        self.assertIn("not found", err)

    def test_train_outputs(self):
        code, out, _ = self.train_result
        self.assertEqual(code, 0)
        self.assertTrue(self.model.is_file())
        summary = json.loads(out)
        self.assertEqual(summary["n_samples"], 150)
        self.assertIn("r2", summary["cv_metrics"]["recovery"])
        saved = json.loads((self.dir / "metrics.json").read_text("utf-8"))
        self.assertEqual(saved["cv_metrics"], summary["cv_metrics"])

    def test_predict(self):
        out_file = self.dir / "pred.csv"
        code, _, _ = run_cli(
            "predict", "--model", self.model,
            "--input", EXAMPLES / "new_operating_points.csv", "--output", out_file,
        )
        self.assertEqual(code, 0)
        predictions = pd.read_csv(out_file)
        self.assertEqual(len(predictions), 5)
        self.assertIn("sec_kwh_m3", predictions.columns)
        code, _, err = run_cli(
            "predict", "--model", self.dir / "absent.joblib",
            "--input", EXAMPLES / "new_operating_points.csv",
        )
        self.assertEqual(code, 2)
        self.assertIn("not found", err)

    def test_optimize_physics(self):
        out_file = self.dir / "opt.json"
        code, out, _ = run_cli(
            "optimize", "--feed-tds", "5000",
            "--pressure-bounds", "10", "22", "--flow-bounds", "8", "16",
            "--max-permeate-tds", "150", "--min-recovery", "0.6",
            "--baseline-pressure", "18", "--baseline-flow", "11",
            "--maxiter", "30", "--popsize", "10", "--output", out_file,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["backend"], "physics")
        self.assertLessEqual(payload["optimum"]["permeate_tds_mg_l"], 150.001)
        self.assertGreater(payload["sec_saving_percent"], 0.0)
        self.assertEqual(json.loads(out_file.read_text("utf-8")), payload)

    def test_optimize_surrogate(self):
        code, out, _ = run_cli(
            "optimize", "--backend", "surrogate", "--model", self.model,
            "--feed-tds", "5000", "--pressure-bounds", "10", "22",
            "--flow-bounds", "8", "16", "--max-permeate-tds", "160",
            "--min-recovery", "0.55", "--maxiter", "20", "--popsize", "8",
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["backend"], "surrogate")
        self.assertIsNone(payload["baseline"])

    def test_optimize_exit_codes(self):
        code, out, _ = run_cli(
            "optimize", "--feed-tds", "5000",
            "--pressure-bounds", "10", "22", "--flow-bounds", "8", "16",
            "--max-permeate-tds", "1", "--min-recovery", "0.6",
            "--maxiter", "10", "--popsize", "5",
        )
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["success"])
        code, _, err = run_cli(
            "optimize", "--backend", "surrogate", "--feed-tds", "5000",
            "--pressure-bounds", "10", "22", "--flow-bounds", "8", "16",
            "--max-permeate-tds", "150", "--min-recovery", "0.6",
        )
        self.assertEqual(code, 2)
        self.assertIn("--model", err)
        code, _, err = run_cli(
            "optimize", "--feed-tds", "5000",
            "--pressure-bounds", "10", "22", "--flow-bounds", "8", "16",
            "--max-permeate-tds", "150", "--min-recovery", "0.6",
            "--baseline-pressure", "18",
        )
        self.assertEqual(code, 2)
        self.assertIn("together", err)

    def test_compliance(self):
        exceed_file = self.dir / "exceed.csv"
        summary_file = self.dir / "summary.json"
        code, out, _ = run_cli(
            "compliance",
            "--data", EXAMPLES / "effluent_monitoring_synthetic.csv",
            "--limits", EXAMPLES / "example_permit_limits_illustrative.json",
            "--exceedances-out", exceed_file, "--summary-out", summary_file,
        )
        self.assertEqual(code, 0)
        self.assertIn("Compliance summary", out)
        summary = json.loads(summary_file.read_text("utf-8"))
        self.assertEqual(
            [row["parameter"] for row in summary],
            ["tds_mg_l", "cod_mg_l", "tss_mg_l", "ph"],
        )
        exceedances = pd.read_csv(exceed_file)
        self.assertEqual(
            list(exceedances.columns),
            ["parameter", "limit_type", "period", "value", "limit", "exceedance"],
        )
        code, _, err = run_cli(
            "compliance",
            "--data", EXAMPLES / "effluent_monitoring_synthetic.csv",
            "--limits", self.dir / "absent.json",
        )
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
