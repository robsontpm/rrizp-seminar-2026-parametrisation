# -*- coding: utf-8 -*-
import unittest
import subprocess
import os

class TestParametrisation(unittest.TestCase):
    def run_solver(self, in_file):
        with open(in_file, 'r') as f:
            in_data = f.read()

        process = subprocess.Popen(['python', 'solve.py'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = process.communicate(input=in_data)
        self.assertEqual(process.returncode, 0, "Process failed with error: " + err)
        return out

    def read_expected(self, out_file):
        with open(out_file, 'r') as f:
            return f.read()

    def compare_outputs(self, out_actual, out_expected):
        actual_lines = [l.strip() for l in out_actual.split('\n') if l.strip()]
        expected_lines = [l.strip() for l in out_expected.split('\n') if l.strip()]

        self.assertEqual(len(actual_lines), len(expected_lines), "Number of output lines differ")

        for i in range(len(actual_lines)):
            actual_vals = [float(x) for x in actual_lines[i].split()]
            expected_vals = [float(x) for x in expected_lines[i].split()]

            self.assertEqual(len(actual_vals), len(expected_vals), "Number of values in line differ")

            for j in range(len(actual_vals)):
                err = abs(actual_vals[j] - expected_vals[j])
                rel = err / (abs(expected_vals[j]) + 1e-15)

                # Tolerances from instructions
                self.assertTrue(err < 1e-12 or rel < 1e-10,
                    "Mismatch at line %d, col %d: actual %e, expected %e, err %e, rel %e" %
                    (i, j, actual_vals[j], expected_vals[j], err, rel))

    def test_henon(self):
        actual = self.run_solver('sample-tests/henon.in')
        expected = self.read_expected('sample-tests/henon.out')
        self.compare_outputs(actual, expected)

    def test_wymierna(self):
        actual = self.run_solver('sample-tests/wymierna.in')
        expected = self.read_expected('sample-tests/wymierna.out')
        self.compare_outputs(actual, expected)

    def test_wymierna3d(self):
        actual = self.run_solver('sample-tests/wymierna3d.in')
        expected = self.read_expected('sample-tests/wymierna3d.out')
        self.compare_outputs(actual, expected)

    def test_custom_linear_1d(self):
        # Even though n>=2 is assumed, the algorithm as written can handle simple n=2 linear decoupling
        # Let f(x, y) = (0.5 * x, 2.0 * y)
        # Fixed point p = (0, 0)
        # N = 3
        # lambda = 0.5 (smallest absolute eigenvalue, since evals are 0.5 and 2.0)
        # u = (1, 0)
        # J(t) = (t, 0)
        with open('jules-tests/custom1.in', 'w') as f:
            f.write("3\n")
            f.write("0.0 0.0\n")
            # f1 = 0 + 0.5x + 0y -> coeffs for (0,0), (1,0), (0,1): 0.0, 0.5, 0.0
            f.write("0.0 0.5 0.0\n")
            f.write("1.0\n") # M1 = 1
            # f2 = 0 + 0x + 2.0y -> 0.0, 0.0, 2.0
            f.write("0.0 0.0 2.0\n")
            f.write("1.0\n") # M2 = 1

        with open('jules-tests/custom1.out', 'w') as f:
            f.write("0.0 1.0 0.0 0.0\n")
            f.write("0.0 0.0 0.0 0.0\n")

        actual = self.run_solver('jules-tests/custom1.in')
        expected = self.read_expected('jules-tests/custom1.out')
        self.compare_outputs(actual, expected)

if __name__ == '__main__':
    unittest.main()
