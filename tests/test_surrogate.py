"""Tests for roopt.surrogate."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from roopt.simulator import ROInputs, simulate
from roopt.surrogate import FEATURES, TARGETS, SurrogateModel, train_surrogate


def make_training_data(n: int = 150, seed: int = 3) -> pd.DataFrame:
    """Noise-free simulator output over random operating points."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        point = {
            "feed_tds_mg_l": rng.uniform(2000, 8000),
            "temperature_c": rng.uniform(15, 35),
            "pressure_bar": rng.uniform(10, 22),
            "feed_flow_m3_h": rng.uniform(8, 16),
        }
        result = simulate(ROInputs(**point))
        point.update(
            permeate_tds_mg_l=result.permeate_tds_mg_l,
            recovery=result.recovery,
            sec_kwh_m3=result.sec_kwh_m3,
        )
        rows.append(point)
    return pd.DataFrame(rows)


class TestSurrogate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_training_data()
        cls.model = train_surrogate(cls.data, n_estimators=120, cv_folds=3)

    def test_cross_validation_metrics(self):
        self.assertEqual(set(self.model.cv_metrics), set(TARGETS))
        for target in TARGETS:
            metric = self.model.cv_metrics[target]
            self.assertGreater(metric["r2"], 0.8)
            self.assertLessEqual(metric["r2"], 1.0)
            self.assertGreater(metric["mae"], 0.0)
        self.assertEqual(self.model.n_samples, len(self.data))
        self.assertEqual(self.model.cv_folds, 3)

    def test_training_is_reproducible(self):
        again = train_surrogate(self.data, n_estimators=120, cv_folds=3)
        self.assertEqual(again.cv_metrics, self.model.cv_metrics)

    def test_predict_columns_and_range_flag(self):
        points = pd.DataFrame(
            {
                "feed_tds_mg_l": [5000.0, 50000.0],
                "temperature_c": [25.0, 25.0],
                "pressure_bar": [15.0, 15.0],
                "feed_flow_m3_h": [10.0, 10.0],
            }
        )
        out = self.model.predict(points)
        self.assertEqual(
            list(out.columns), [*FEATURES, *TARGETS, "within_training_range"]
        )
        self.assertEqual(list(out["within_training_range"]), [True, False])
        truth = simulate(ROInputs(10.0, 5000.0, 15.0))
        self.assertAlmostEqual(out.loc[0, "recovery"], truth.recovery, delta=0.1)
        cp, recovery, sec = self.model.predict_point(5000.0, 25.0, 15.0, 10.0)
        self.assertAlmostEqual(cp, out.loc[0, "permeate_tds_mg_l"], places=10)
        self.assertAlmostEqual(recovery, out.loc[0, "recovery"], places=10)
        self.assertAlmostEqual(sec, out.loc[0, "sec_kwh_m3"], places=10)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            self.model.save(path)
            loaded = SurrogateModel.load(path)
        points = self.data[list(FEATURES)].head(10)
        pd.testing.assert_frame_equal(self.model.predict(points), loaded.predict(points))
        self.assertEqual(loaded.cv_metrics, self.model.cv_metrics)
        self.assertEqual(loaded.feature_ranges, self.model.feature_ranges)

    def test_load_rejects_missing_and_foreign_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                SurrogateModel.load(Path(tmp) / "absent.joblib")
            foreign = Path(tmp) / "foreign.joblib"
            joblib.dump({"something": "else"}, foreign)
            with self.assertRaises(ValueError):
                SurrogateModel.load(foreign)

    def test_range_warnings(self):
        self.assertEqual(self.model.range_warnings(pressure_bar=(12.0, 20.0)), [])
        messages = self.model.range_warnings(
            pressure_bar=(5.0, 20.0), temperature_c=25.0, feed_tds_mg_l=90000.0
        )
        self.assertEqual(len(messages), 2)
        with self.assertRaises(ValueError):
            self.model.range_warnings(salinity=1.0)

    def test_training_input_validation(self):
        with self.assertRaisesRegex(ValueError, "recovery"):
            train_surrogate(self.data.drop(columns=["recovery"]))
        with_nan = self.data.copy()
        with_nan.loc[0, "pressure_bar"] = np.nan
        with self.assertRaisesRegex(ValueError, "pressure_bar"):
            train_surrogate(with_nan)
        with self.assertRaises(ValueError):
            train_surrogate(self.data.head(5))
        with self.assertRaises(ValueError):
            train_surrogate(self.data, cv_folds=1)
        with self.assertRaises(ValueError):
            train_surrogate(self.data, n_estimators=0)

    def test_predict_input_validation(self):
        with self.assertRaises(ValueError):
            self.model.predict(pd.DataFrame({"feed_tds_mg_l": [5000.0]}))
        with self.assertRaises(ValueError):
            self.model.predict(self.data[list(FEATURES)].head(0))
        with self.assertRaises(ValueError):
            self.model.predict_point(float("nan"), 25.0, 15.0, 10.0)


if __name__ == "__main__":
    unittest.main()
