"""Tests for roopt.simulator."""

import math
import unittest
from dataclasses import replace

import pandas as pd

from roopt.simulator import (
    ROInputs,
    osmotic_pressure_bar,
    simulate,
    simulate_table,
    temperature_correction_factor,
)

BASE = ROInputs(feed_flow_m3_h=10.0, feed_tds_mg_l=5000.0, pressure_bar=15.0)

CASES = [
    BASE,
    replace(BASE, temperature_c=12.0),
    replace(BASE, temperature_c=38.0, pressure_bar=22.0),
    replace(BASE, feed_tds_mg_l=500.0, pressure_bar=6.0),
    replace(BASE, feed_tds_mg_l=20000.0, pressure_bar=30.0),
    replace(BASE, feed_flow_m3_h=3.0, pressure_bar=25.0),
    replace(BASE, bulk_average="arithmetic"),
    replace(BASE, correct_b_for_temperature=False, temperature_c=30.0),
    replace(BASE, b_lmh=0.0),
    replace(BASE, pressure_bar=1.0, pressure_drop_bar=0.2),
]


class TestHelpers(unittest.TestCase):
    def test_osmotic_pressure_value(self):
        # 2 * (5844.3 mg/L / 58443 mg/mol) * 0.0831446 * 298.15 K = 4.958 bar
        self.assertAlmostEqual(osmotic_pressure_bar(5844.3, 25.0), 4.95791, places=4)
        self.assertEqual(osmotic_pressure_bar(0.0, 25.0), 0.0)

    def test_osmotic_pressure_rejects_negative(self):
        with self.assertRaises(ValueError):
            osmotic_pressure_bar(-1.0, 25.0)

    def test_temperature_correction_factor(self):
        self.assertAlmostEqual(temperature_correction_factor(25.0), 1.0, places=12)
        self.assertAlmostEqual(
            temperature_correction_factor(35.0),
            math.exp(2640.0 * (1 / 298.15 - 1 / 308.15)),
            places=12,
        )
        self.assertAlmostEqual(
            temperature_correction_factor(15.0),
            math.exp(3020.0 * (1 / 298.15 - 1 / 288.15)),
            places=12,
        )
        self.assertLess(temperature_correction_factor(15.0), 1.0)
        with self.assertRaises(ValueError):
            temperature_correction_factor(80.0)


class TestSimulate(unittest.TestCase):
    def test_mass_is_conserved(self):
        for inp in CASES:
            with self.subTest(inp=inp):
                r = simulate(inp)
                self.assertAlmostEqual(
                    r.permeate_flow_m3_h + r.brine_flow_m3_h,
                    inp.feed_flow_m3_h,
                    delta=1e-9 * inp.feed_flow_m3_h,
                )
                salt_in = inp.feed_flow_m3_h * inp.feed_tds_mg_l
                salt_out = (
                    r.permeate_flow_m3_h * r.permeate_tds_mg_l
                    + r.brine_flow_m3_h * r.brine_tds_mg_l
                )
                self.assertAlmostEqual(salt_out, salt_in, delta=1e-9 * salt_in)

    def test_solution_satisfies_model_equations(self):
        for inp in CASES:
            with self.subTest(inp=inp):
                r = simulate(inp)
                tcf = temperature_correction_factor(inp.temperature_c)
                a_t = inp.a_lmh_bar * tcf
                b_t = inp.b_lmh * (tcf if inp.correct_b_for_temperature else 1.0)
                dpi = osmotic_pressure_bar(
                    r.membrane_wall_tds_mg_l, inp.temperature_c
                ) - osmotic_pressure_bar(r.permeate_tds_mg_l, inp.temperature_c)
                # water flux: Jw = A (dP - dPi)
                self.assertAlmostEqual(
                    r.water_flux_lmh,
                    a_t * (inp.transmembrane_pressure_bar - dpi),
                    delta=1e-6,
                )
                # salt flux: Jw Cp = B (Cm - Cp)
                self.assertAlmostEqual(
                    r.water_flux_lmh * r.permeate_tds_mg_l,
                    b_t * (r.membrane_wall_tds_mg_l - r.permeate_tds_mg_l),
                    delta=1e-5,
                )
                # film model: Cm - Cp = (Cavg - Cp) exp(Jw / k)
                self.assertAlmostEqual(
                    r.membrane_wall_tds_mg_l - r.permeate_tds_mg_l,
                    (r.bulk_average_tds_mg_l - r.permeate_tds_mg_l)
                    * math.exp(r.water_flux_lmh / inp.mass_transfer_lmh),
                    delta=1e-6,
                )
                # permeate flow from flux and area
                self.assertAlmostEqual(
                    r.permeate_flow_m3_h,
                    r.water_flux_lmh * inp.membrane_area_m2 / 1000.0,
                    places=12,
                )

    def test_bulk_average_definitions(self):
        log_mean = simulate(BASE)
        expected = (log_mean.brine_tds_mg_l - BASE.feed_tds_mg_l) / math.log(
            log_mean.brine_tds_mg_l / BASE.feed_tds_mg_l
        )
        self.assertAlmostEqual(log_mean.bulk_average_tds_mg_l, expected, places=6)
        arithmetic = simulate(replace(BASE, bulk_average="arithmetic"))
        self.assertAlmostEqual(
            arithmetic.bulk_average_tds_mg_l,
            0.5 * (BASE.feed_tds_mg_l + arithmetic.brine_tds_mg_l),
            places=6,
        )

    def test_outputs_are_physical(self):
        for inp in CASES:
            with self.subTest(inp=inp):
                r = simulate(inp)
                self.assertGreater(r.recovery, 0.0)
                self.assertLess(r.recovery, 1.0)
                self.assertGreaterEqual(r.permeate_tds_mg_l, 0.0)
                self.assertLess(r.permeate_tds_mg_l, inp.feed_tds_mg_l)
                self.assertGreater(r.brine_tds_mg_l, inp.feed_tds_mg_l)
                self.assertGreaterEqual(r.polarisation_factor, 1.0)
                self.assertGreater(r.sec_kwh_m3, 0.0)
                self.assertAlmostEqual(
                    r.salt_rejection,
                    1.0 - r.permeate_tds_mg_l / inp.feed_tds_mg_l,
                    places=12,
                )

    def test_zero_salt_permeability_gives_complete_rejection(self):
        r = simulate(replace(BASE, b_lmh=0.0))
        self.assertAlmostEqual(r.permeate_tds_mg_l, 0.0, places=8)
        self.assertAlmostEqual(r.salt_rejection, 1.0, places=10)

    def test_higher_pressure_gives_more_permeate_and_better_quality(self):
        low = simulate(replace(BASE, pressure_bar=12.0))
        high = simulate(replace(BASE, pressure_bar=18.0))
        self.assertGreater(high.permeate_flow_m3_h, low.permeate_flow_m3_h)
        self.assertLess(high.permeate_tds_mg_l, low.permeate_tds_mg_l)

    def test_warmer_feed_gives_more_permeate(self):
        cold = simulate(replace(BASE, temperature_c=15.0))
        warm = simulate(replace(BASE, temperature_c=35.0))
        self.assertGreater(warm.permeate_flow_m3_h, cold.permeate_flow_m3_h)

    def test_specific_energy_definition(self):
        r = simulate(BASE)
        expected = (
            BASE.pressure_bar * BASE.feed_flow_m3_h / 36.0
        ) / (BASE.pump_efficiency * r.permeate_flow_m3_h)
        self.assertAlmostEqual(r.sec_kwh_m3, expected, places=12)
        self.assertEqual(r.erd_recovered_power_kw, 0.0)

    def test_energy_recovery_reduces_sec(self):
        without = simulate(BASE)
        with_erd = simulate(replace(BASE, erd_efficiency=0.9))
        self.assertLess(with_erd.sec_kwh_m3, without.sec_kwh_m3)
        self.assertAlmostEqual(
            with_erd.permeate_flow_m3_h, without.permeate_flow_m3_h, places=12
        )
        expected_erd = 0.9 * (15.0 - 0.5) * with_erd.brine_flow_m3_h / 36.0
        self.assertAlmostEqual(with_erd.erd_recovered_power_kw, expected_erd, places=12)

    def test_invalid_inputs_raise(self):
        bad = [
            {"feed_flow_m3_h": 0.0},
            {"feed_tds_mg_l": -5.0},
            {"pressure_bar": 0.0},
            {"temperature_c": 60.0},
            {"membrane_area_m2": -1.0},
            {"a_lmh_bar": 0.0},
            {"b_lmh": -0.1},
            {"mass_transfer_lmh": 0.0},
            {"pump_efficiency": 1.5},
            {"pump_efficiency": 0.0},
            {"erd_efficiency": -0.1},
            {"pressure_drop_bar": 20.0},
            {"permeate_pressure_bar": 15.0},
            {"bulk_average": "geometric"},
            {"feed_tds_mg_l": float("nan")},
            {"pressure_bar": "high"},
        ]
        for change in bad:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    simulate(replace(BASE, **change))


class TestSimulateTable(unittest.TestCase):
    def test_table_matches_single_runs(self):
        points = pd.DataFrame(
            {
                "tag": ["a", "b"],
                "feed_flow_m3_h": [10.0, 12.0],
                "feed_tds_mg_l": [5000.0, 3000.0],
                "pressure_bar": [15.0, 12.0],
            }
        )
        table = simulate_table(points, temperature_c=20.0)
        self.assertEqual(len(table), 2)
        self.assertEqual(list(table["tag"]), ["a", "b"])
        single = simulate(ROInputs(12.0, 3000.0, 12.0, temperature_c=20.0))
        self.assertAlmostEqual(table.loc[1, "recovery"], single.recovery, places=12)

    def test_missing_column_and_bad_row(self):
        with self.assertRaises(ValueError):
            simulate_table(pd.DataFrame({"feed_flow_m3_h": [10.0]}))
        with self.assertRaises(ValueError):
            simulate_table(pd.DataFrame({"feed_flow_m3_h": []}))
        bad = pd.DataFrame(
            {
                "feed_flow_m3_h": [10.0],
                "feed_tds_mg_l": [-1.0],
                "pressure_bar": [15.0],
            }
        )
        with self.assertRaisesRegex(ValueError, "row 1"):
            simulate_table(bad)


if __name__ == "__main__":
    unittest.main()
