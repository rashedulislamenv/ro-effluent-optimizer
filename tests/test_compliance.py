"""Tests for roopt.compliance."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from roopt.compliance import (
    ParameterLimit,
    check_compliance,
    load_limits,
    parse_limits,
)


def make_data() -> pd.DataFrame:
    """Ten January days and five February days with known exceedances."""
    dates = [f"2025-01-{d:02d}" for d in range(1, 11)] + [
        f"2025-02-{d:02d}" for d in range(1, 6)
    ]
    tds = [100, 120, 210, 220, 230, 150, 205, 100, 100, 100] + [190, 190, 190, 190, 190]
    ph = [7.0, 7.2, 5.5, 7.0, 9.5, 7.0, 7.0, np.nan, 7.0, 7.0] + [7.0] * 5
    return pd.DataFrame({"date": dates, "tds": tds, "ph": ph})


LIMITS = {
    "tds": ParameterLimit(daily_max=200.0, monthly_avg=160.0),
    "ph": ParameterLimit(daily_min=6.0, daily_max=9.0),
}


class TestCheckCompliance(unittest.TestCase):
    def setUp(self):
        self.report = check_compliance(make_data(), LIMITS)
        self.summary = self.report.summary.set_index("parameter")

    def test_daily_exceedances_and_rate(self):
        row = self.summary.loc["tds"]
        self.assertEqual(row["days_monitored"], 15)
        self.assertEqual(row["daily_exceedances"], 4)
        self.assertAlmostEqual(row["daily_compliance_pct"], 100 * 11 / 15, places=10)

    def test_longest_run(self):
        row = self.summary.loc["tds"]
        self.assertEqual(row["longest_exceedance_run_days"], 3)
        self.assertEqual(row["longest_run_start"], "2025-01-03")
        self.assertEqual(row["longest_run_end"], "2025-01-05")

    def test_monthly_average(self):
        # January mean = 153.5 (compliant), February mean = 190 (> 160)
        row = self.summary.loc["tds"]
        self.assertEqual(row["months_monitored"], 2)
        self.assertEqual(row["monthly_exceedances"], 1)
        self.assertAlmostEqual(row["monthly_compliance_pct"], 50.0, places=10)
        monthly = self.report.exceedances.query("limit_type == 'monthly_avg'")
        self.assertEqual(list(monthly["period"]), ["2025-02"])
        self.assertAlmostEqual(monthly["value"].iloc[0], 190.0, places=10)
        self.assertAlmostEqual(monthly["exceedance"].iloc[0], 30.0, places=10)

    def test_minimum_limit_and_missing_values(self):
        row = self.summary.loc["ph"]
        self.assertEqual(row["days_monitored"], 14)  # one missing value ignored
        self.assertEqual(row["daily_exceedances"], 2)
        self.assertEqual(row["longest_exceedance_run_days"], 1)
        self.assertTrue(pd.isna(row["monthly_exceedances"]))
        self.assertTrue(pd.isna(row["monthly_compliance_pct"]))
        ph = self.report.exceedances.query("parameter == 'ph'")
        self.assertEqual(sorted(ph["limit_type"]), ["daily_max", "daily_min"])
        low = ph.query("limit_type == 'daily_min'").iloc[0]
        self.assertEqual(low["period"], "2025-01-03")
        self.assertAlmostEqual(low["exceedance"], 0.5, places=10)

    def test_exceedance_table_contents(self):
        table = self.report.exceedances
        self.assertEqual(len(table), 4 + 1 + 2)
        self.assertTrue((table["exceedance"] > 0).all())
        tds_days = table.query("parameter == 'tds' and limit_type == 'daily_max'")
        self.assertEqual(
            list(tds_days["period"]),
            ["2025-01-03", "2025-01-04", "2025-01-05", "2025-01-07"],
        )

    def test_multiple_samples_per_day_are_averaged(self):
        data = pd.DataFrame(
            {
                "date": ["2025-03-01 08:00", "2025-03-01 16:00", "2025-03-02 08:00"],
                "tds": [150.0, 260.0, 100.0],
            }
        )
        report = check_compliance(data, {"tds": ParameterLimit(daily_max=200.0)})
        self.assertEqual(report.summary.loc[0, "days_monitored"], 2)
        self.assertEqual(report.summary.loc[0, "daily_exceedances"], 1)
        self.assertAlmostEqual(report.exceedances.loc[0, "value"], 205.0, places=10)

    def test_fully_compliant_series(self):
        report = check_compliance(
            make_data(), {"tds": ParameterLimit(daily_max=1000.0, monthly_avg=1000.0)}
        )
        self.assertEqual(len(report.exceedances), 0)
        row = report.summary.iloc[0]
        self.assertEqual(row["daily_compliance_pct"], 100.0)
        self.assertEqual(row["longest_exceedance_run_days"], 0)
        self.assertTrue(pd.isna(row["longest_run_start"]))

    def test_input_errors(self):
        data = make_data()
        with self.assertRaisesRegex(ValueError, "date column"):
            check_compliance(data, LIMITS, date_column="day")
        with self.assertRaisesRegex(ValueError, "cod"):
            check_compliance(data, {"cod": ParameterLimit(daily_max=1.0)})
        with self.assertRaises(ValueError):
            check_compliance(data, {})
        bad_dates = data.copy()
        bad_dates["date"] = "not a date"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pandas date-format inference notice
            with self.assertRaises(ValueError):
                check_compliance(bad_dates, LIMITS)
        text = data.copy()
        text["tds"] = "high"
        with self.assertRaises(ValueError):
            check_compliance(text, LIMITS)


class TestLimits(unittest.TestCase):
    def test_load_limits_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "limits.json"
            path.write_text(
                json.dumps(
                    {
                        "description": "test",
                        "parameters": {
                            "tds": {"daily_max": 200, "monthly_avg": 160},
                            "ph": {"daily_min": 6, "daily_max": 9},
                        },
                    }
                ),
                encoding="utf-8",
            )
            limits = load_limits(path)
            self.assertEqual(limits, LIMITS)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_limits(path)

    def test_shipped_example_limits_parse(self):
        example = (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "example_permit_limits_illustrative.json"
        )
        limits = load_limits(example)
        self.assertIn("tds_mg_l", limits)

    def test_parse_limits_rejects_bad_documents(self):
        for raw in (
            [],
            {},
            {"parameters": {}},
            {"parameters": {"tds": 5}},
            {"parameters": {"tds": {}}},
            {"parameters": {"tds": {"weekly_max": 5}}},
            {"parameters": {"tds": {"daily_max": "high"}}},
            {"parameters": {"tds": {"daily_max": True}}},
            {"parameters": {"ph": {"daily_min": 9, "daily_max": 6}}},
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_limits(raw)


if __name__ == "__main__":
    unittest.main()
