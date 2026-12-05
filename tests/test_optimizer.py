"""Tests for roopt.optimizer."""

import unittest

import numpy as np

from roopt.optimizer import optimize_setpoint, physics_evaluator, surrogate_evaluator
from roopt.simulator import ROInputs, simulate
from roopt.surrogate import train_surrogate
from test_surrogate import make_training_data

BASE = ROInputs(feed_flow_m3_h=11.0, feed_tds_mg_l=5000.0, pressure_bar=18.0)
SEARCH = {
    "pressure_bounds": (10.0, 22.0),
    "flow_bounds": (8.0, 16.0),
    "max_permeate_tds_mg_l": 150.0,
    "min_recovery": 0.60,
    "min_permeate_flow_m3_h": 6.0,
}


class TestPhysicsOptimisation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = staticmethod(physics_evaluator(BASE))
        cls.result = optimize_setpoint(
            cls.evaluator, baseline=(18.0, 11.0), maxiter=60, popsize=15, **SEARCH
        )

    def test_optimum_is_feasible_and_within_bounds(self):
        opt = self.result.optimum
        self.assertTrue(self.result.success)
        self.assertTrue(opt.feasible)
        self.assertLessEqual(opt.permeate_tds_mg_l, 150.0 * (1 + 1e-6))
        self.assertGreaterEqual(opt.recovery, 0.60 - 1e-6)
        self.assertGreaterEqual(opt.permeate_flow_m3_h, 6.0 * (1 - 1e-6))
        self.assertTrue(10.0 <= opt.pressure_bar <= 22.0)
        self.assertTrue(8.0 <= opt.feed_flow_m3_h <= 16.0)

    def test_reported_optimum_matches_simulator(self):
        opt = self.result.optimum
        check = simulate(
            ROInputs(opt.feed_flow_m3_h, 5000.0, opt.pressure_bar)
        )
        self.assertAlmostEqual(opt.sec_kwh_m3, check.sec_kwh_m3, places=10)
        self.assertAlmostEqual(opt.permeate_tds_mg_l, check.permeate_tds_mg_l, places=8)
        self.assertAlmostEqual(opt.recovery, check.recovery, places=10)

    def test_saving_against_feasible_baseline(self):
        res = self.result
        self.assertTrue(res.baseline.feasible)
        self.assertGreater(res.sec_saving_kwh_m3, 0.0)
        self.assertAlmostEqual(
            res.sec_saving_kwh_m3,
            res.baseline.sec_kwh_m3 - res.optimum.sec_kwh_m3,
            places=12,
        )
        self.assertAlmostEqual(
            res.sec_saving_percent,
            100.0 * res.sec_saving_kwh_m3 / res.baseline.sec_kwh_m3,
            places=10,
        )

    def test_optimum_not_worse_than_feasible_grid_points(self):
        best_grid = np.inf
        for pressure in np.linspace(10.0, 22.0, 25):
            for flow in np.linspace(8.0, 16.0, 25):
                cp, recovery, sec = self.evaluator(float(pressure), float(flow))
                if cp <= 150.0 and recovery >= 0.60 and recovery * flow >= 6.0:
                    best_grid = min(best_grid, sec)
        self.assertTrue(np.isfinite(best_grid))
        self.assertLessEqual(self.result.optimum.sec_kwh_m3, best_grid + 1e-6)

    def test_no_baseline_gives_no_saving(self):
        res = optimize_setpoint(self.evaluator, maxiter=20, popsize=8, **SEARCH)
        self.assertIsNone(res.baseline)
        self.assertIsNone(res.sec_saving_kwh_m3)
        self.assertIsNone(res.sec_saving_percent)

    def test_infeasible_problem_is_reported(self):
        res = optimize_setpoint(
            self.evaluator,
            pressure_bounds=(10.0, 22.0),
            flow_bounds=(8.0, 16.0),
            max_permeate_tds_mg_l=1.0,
            min_recovery=0.60,
            maxiter=20,
            popsize=8,
        )
        self.assertFalse(res.success)
        self.assertFalse(res.optimum.feasible)
        self.assertIn("NOT feasible", res.message)

    def test_infeasible_baseline_is_flagged(self):
        res = optimize_setpoint(
            self.evaluator, baseline=(10.0, 16.0), maxiter=20, popsize=8, **SEARCH
        )
        self.assertFalse(res.baseline.feasible)
        self.assertIn("baseline", res.message)

    def test_invalid_arguments(self):
        kwargs = dict(SEARCH)
        for change in (
            {"pressure_bounds": (22.0, 10.0)},
            {"flow_bounds": (0.0, 5.0)},
            {"max_permeate_tds_mg_l": 0.0},
            {"min_recovery": 1.0},
            {"min_permeate_flow_m3_h": -1.0},
            {"pressure_bounds": (0.1, 22.0)},  # below the simulator's valid range
            {"baseline": (-1.0, 10.0)},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    optimize_setpoint(
                        self.evaluator, maxiter=5, popsize=5, **{**kwargs, **change}
                    )


class TestSurrogateOptimisation(unittest.TestCase):
    def test_surrogate_backend(self):
        model = train_surrogate(make_training_data(), n_estimators=80, cv_folds=3)
        evaluator = surrogate_evaluator(model, 5000.0, 25.0)
        res = optimize_setpoint(
            evaluator,
            pressure_bounds=(10.0, 22.0),
            flow_bounds=(8.0, 16.0),
            max_permeate_tds_mg_l=160.0,
            min_recovery=0.55,
            baseline=(20.0, 11.0),
            refine=False,
            maxiter=25,
            popsize=10,
        )
        self.assertTrue(res.success)
        cp, recovery, sec = evaluator(
            res.optimum.pressure_bar, res.optimum.feed_flow_m3_h
        )
        self.assertLessEqual(cp, 160.0 * (1 + 1e-6))
        self.assertGreaterEqual(recovery, 0.55 - 1e-6)
        self.assertAlmostEqual(sec, res.optimum.sec_kwh_m3, places=12)
        self.assertLessEqual(res.optimum.sec_kwh_m3, res.baseline.sec_kwh_m3)


if __name__ == "__main__":
    unittest.main()
