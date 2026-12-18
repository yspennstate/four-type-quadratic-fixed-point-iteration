"""Independent exact checks for the four-type fixed-point calculation.

Run from this directory with python test_solver.py. Only the standard library
is needed. The finite contraction check is separate from the convergence
proof and makes no calls to the solver.
"""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from pathlib import Path
import unittest

import qso_exact_solver as qso


TYPES = range(4)
PAIRS = tuple(combinations_with_replacement(TYPES, 2))
OPTIONS = tuple(tuple(r for r in TYPES if r not in ij) for ij in PAIRS)
VERTICES = tuple(sorted(set(permutations((2, 2, 1, 0)))))
COLUMNS = tuple(combinations(TYPES, 2))


def maximum_cut(rule, weights):
    """Return 25 times the norm on sum-zero vectors for the given rule.

    The tuple weights is 5 times a vertex. Each column is stored as a row
    here. A positive-part sum maximizes over all subsets of the outputs.
    """
    columns = [[15 * (r == j) for r in TYPES] for j in TYPES]
    for (i, j), r in zip(PAIRS, rule):
        columns[i][r] += 4 * weights[j]
        if i != j:
            columns[j][r] += 4 * weights[i]
    if any(sum(column) != 35 for column in columns):
        raise ArithmeticError('Bad column sum')
    return max(sum(a - b for a, b in zip(columns[i], columns[j]) if a > b)
               for i, j in COLUMNS)


def evaluate_independently(P, x):
    """Ordered products, independent of the solver's integer quadratic form."""
    return [sum(F(P[i][j][r]) * x[i] * x[j] for i in TYPES for j in TYPES)
            for r in TYPES]


def norm_difference(x, y):
    return sum(abs(a - b) for a, b in zip(x, y))


class FixedPointTests(unittest.TestCase):
    def check_certificate(self, P, epsilon, result):
        n, N = result['counts'], result['denominator']
        self.assertEqual(len(n), 4)
        self.assertEqual(sum(n), N)
        self.assertGreaterEqual(min(n), 0)
        self.assertLessEqual(5 * max(n), 2 * N)
        x = [F(v, N) for v in n]
        self.assertEqual(x, list(map(F, result['point'])))
        residual = norm_difference(x, evaluate_independently(P, x))
        self.assertEqual(residual, F(result['residual']))
        self.assertEqual(4 * residual, F(result['error_bound_l1']))
        self.assertLessEqual(4 * residual, F(epsilon))
        checked = qso.certify(P, result['point'])
        for key in ('residual', 'error_bound_l1'):
            self.assertEqual(checked[key], result[key])
        self.assertLessEqual(result['steps'], result['proved_horizon'])
        return x

    def test_all_extreme_rules_and_capped_vertices(self):
        self.assertEqual(len(VERTICES), 12)
        count = largest = 0
        for rule in product(*OPTIONS):
            for weights in VERTICES:
                bound = maximum_cut(rule, weights)
                if bound > 23:
                    self.fail((rule, weights, bound))
                largest = max(largest, bound)
                count += 1
        self.assertEqual((count, largest), (5184 * 12, 23))

    def test_saved_examples(self):
        examples = json.loads(Path(__file__).with_name('example_results.json')
                              .read_text(encoding='utf-8'))
        for key in ('sharp_cap', 'boundary', 'asymmetric'):
            P = examples[key]['coefficients']
            expected = examples[key]['result'].copy()
            expected.pop('independent_fraction_residual_verified')
            error = expected.pop('known_fixed_point_error_l1', None)
            eps = expected['tolerance']
            result = qso.solve(P, eps)
            self.assertEqual(expected, result)
            x = self.check_certificate(P, eps, result)
            if key == 'boundary':
                actual = norm_difference(x, [F(1, 3)] * 3 + [F(0)])
                self.assertEqual(actual, F(error))
                self.assertLessEqual(actual, F(result['error_bound_l1']))

    def test_two_cycle_and_averaging(self):
        def rule(i, j):
            if i == j:
                return {i ^ 1: 1}
            return {r: F(1, 2) for r in TYPES if r not in (i, j)}
        P = qso.tensor(rule)
        e, f = [1, 0, 0, 0], [0, 1, 0, 0]
        self.assertEqual(evaluate_independently(P, e), f)
        self.assertEqual(evaluate_independently(P, f), e)
        x = [F(1, 4)] * 4
        self.assertEqual(evaluate_independently(P, x), x)
        y = e
        for t in range(1, 7):
            z = evaluate_independently(P, y)
            y = [(3*a + 2*b)/5 for a, b in zip(y, z)]
            expected = (F(1, 4) + F(3, 7)*F(3, 5)**t -
                        F(5, 28)*F(1, 25)**t + F(1, 2)*F(1, 5)**t)
            self.assertEqual(y[0], expected)
            if t >= 3:
                self.assertLessEqual(max(y), F(2, 5))
                self.assertLessEqual(norm_difference(y, x), 2*F(23, 25)**(t-3))

    def test_tolerances_and_perturbed_rules(self):
        A, B = (qso.tensor(rule) for rule in (qso.cap_rule, qso.asymmetric_rule))
        for eps in (F(120), F(60), F(1), F(1, 3), F(17, 10**8), F(1, 10**38)):
            self.check_certificate(A, eps, qso.solve(A, eps))
        for a in (F(1, 17), F(37, 101), F(4999, 5000)):
            def rule(i, j):
                return {r: a*A[i][j][r] + (1-a)*B[i][j][r] for r in TYPES}
            P = qso.tensor(rule)
            eps = F(1, 10**14)
            result = qso.solve(P, eps)
            x = self.check_certificate(P, eps, result)
            y = self.check_certificate(A, eps, qso.solve(A, eps))
            eta = max(norm_difference(P[i][j], A[i][j]) for i, j in PAIRS)
            # Check the new coefficient bound without rounding sqrt(5).
            value = 48*eta + 2*eps - norm_difference(x, y)
            self.assertGreaterEqual(value, 0)
            self.assertGreaterEqual(value**2, 2000*eta**2)

    def test_global_bound_at_and_beyond_the_cap(self):
        P = qso.tensor(qso.boundary_rule)
        p = [F(1, 3)]*3 + [F(0)]
        for a in range(13):
            for b in range(13-a):
                for c in range(13-a-b):
                    x = [F(v, 12) for v in (a, b, c, 12-a-b-c)]
                    result = qso.certify(P, x)
                    residual = norm_difference(x, evaluate_independently(P, x))
                    self.assertEqual(F(result['error_bound_l1']), 4*residual)
                    self.assertLessEqual(norm_difference(x, p), 4*residual)

    def test_rational_margins_in_proofs(self):
        upper_c = F(382, 1000)
        self.assertLess(upper_c**2 - 3*upper_c + 1, 0)
        self.assertEqual(F(2, 5) + F(53, 125)*(2*F(53, 125)-1)/5,
                         F(30243, 78125))
        self.assertLessEqual(2*23**9, 25**9)
        u = F(9, 8) - 2*upper_c
        self.assertEqual(upper_c + u + 2*upper_c*u, F(1018804, 10**6))
        self.assertGreater(upper_c + u + 2*upper_c*u, 1+F(1, 80)+F(1, 200))
        self.assertLess(F(39, 100)*upper_c + F(61, 100)*F(3695, 10000),
                        F(3, 8))
        self.assertLess(F(19, 27)*upper_c + F(8, 27)*F(5, 14), F(3, 8))

    def test_sharp_rule_near_cap(self):
        outputs = dict(zip(PAIRS, [2, 3, 1, 2, 3, 3, 0, 0, 0, 0]))
        P = qso.tensor(lambda i, j: {outputs[i, j]: 1})
        for k in range(2, 9):
            delta = F(1, 10**k)
            u = F(2, 5) - delta
            v = (1-u)/3
            x = [u+delta, v-delta, v, v]
            y = [u-delta, v+delta, v, v]

            def step(point):
                image = evaluate_independently(P, point)
                return [(3*a+2*b)/5 for a, b in zip(point, image)]
            ratio = norm_difference(step(x), step(y))/norm_difference(x, y)
            self.assertGreaterEqual(ratio, F(3, 5)+F(4, 5)*u)
            self.assertLessEqual(ratio, F(23, 25))

    def test_invalid_inputs(self):
        P = qso.tensor(qso.cap_rule)
        for x in ([1, 0, 0], [0, 0, 0, 0], [-1, 1, 1, 0]):
            with self.assertRaises(ValueError):
                qso.certify(P, x)
        with self.assertRaises(TypeError):
            qso.certify(P, [0.25]*4)
        with self.assertRaises(ValueError):
            qso.tensor(lambda i, j: {-1: 1})
        for eps in ('0', '-1/7'):
            with self.assertRaises(ValueError):
                qso.solve(P, eps)
        with self.assertRaises(TypeError):
            qso.solve(P, 0.01)
        for bad in ([1, 0, 0, 0], [0, 0, -1, 2], [0, 0, 0, 0], [0, 0, 1, 0]):
            P = qso.tensor(qso.cap_rule)
            if P[0][1] == bad:
                bad = [0, 0, 0, 1]
            P[0][1] = bad
            with self.assertRaises(ValueError):
                qso.solve(P, '1/100')
        with self.assertRaises(ValueError):
            qso.solve(P[:3], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
