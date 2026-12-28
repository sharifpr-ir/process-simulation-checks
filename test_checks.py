"""Reference values marked (*) are from CoolProp 7 (reference equations of state)."""
import csv
import math
import unittest

import numpy as np

import checks as c
import pr


class Test(unittest.TestCase):
    def near(self, value, expected, percent):
        self.assertLess(abs(value / expected - 1) * 100, percent)

    def test_peng_robinson_against_reference_equations(self):
        self.near(pr.vapour_pressure("propane", 298.15) / 1e5, 9.5207, 0.1)  # (*)
        rho = 100e5 * 0.0160425 / (pr.R * 298.15 * pr.gas("methane", 298.15, 100e5)[0])
        self.near(rho, 75.992, 3)  # (*)
        T2, w = c.compressor(298.15, 10e5, 30e5, 0.75, True)
        self.near(w / 16.0425, 253.18, 1)  # (*) kJ/kg
        self.assertAlmostEqual(T2 - 273.15, 134.05, delta=1)  # (*)

    def test_flash_balance_and_equal_fugacity(self):
        v, x, y = c.flash_pr([0.5, 0.5], 95.0, 101325)
        self.assertAlmostEqual(v * y[0] + (1 - v) * x[0], 0.5, 10)
        names = ("benzene", "toluene")
        fl = np.log(x) + pr.ln_phi(names, x, 368.15, 101325, "liquid")
        fv = np.log(y) + pr.ln_phi(names, y, 368.15, 101325, "vapour")
        np.testing.assert_allclose(fl, fv, atol=1e-9)

    def test_flash_refuses_one_phase(self):
        with self.assertRaises(ValueError):
            c.flash_raoult([0.5, 0.5], 80.0, 101325)

    def test_departure_functions_agree_with_numerical_derivative(self):
        # d(G departure / RT)/dP = (Z - 1)/P and G = H - T S
        T, P, d = 298.15, 30e5, 1e3
        def g(P):
            _, h, s = pr.gas("methane", T, P)
            return (h - T * s) / (pr.R * T)
        # the entropy departure here is relative to an ideal gas at the same P
        slope = (g(P + d) - g(P - d)) / (2 * d)
        self.assertAlmostEqual(slope * P, pr.gas("methane", T, P)[0] - 1, 6)

    def test_column_limits(self):
        many = c.mccabe_thiele(2.5, 0.95, 0.05, 0.5, 1e6)
        # the last step is counted linearly here, on a log scale in the Fenske equation
        self.assertAlmostEqual(many, 2 * math.log(19) / math.log(2.5), delta=0.15)
        self.assertGreater(c.mccabe_thiele(2.5, 0.95, 0.05, 0.5, 1.1001), 25)

    def test_ammonia_loop_atoms(self):
        r = {row[2]: row[4] for row in c.checks() if row[0] == 9}
        self.assertAlmostEqual(100, r["purge"] + 2 * r["ammonia made"], 9)

    def test_csv_is_current(self):
        with open("checks.csv", encoding="utf-8") as f:
            stored = [row[4] for row in csv.reader(f)][1:]
        self.assertEqual(stored, [f"{r[4]:.4g}" for r in c.checks()])


if __name__ == "__main__":
    unittest.main()
