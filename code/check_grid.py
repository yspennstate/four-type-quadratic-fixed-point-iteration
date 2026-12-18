"""Check a global residual inequality on the full grid of denominator 12.

For each of the 5,184 deterministic four-type rules, compute a nearby point
in the 2/5 cap. Re-certify that point using only the older, local bound 5.
Verify the global factor 4 on all 455 grid points by integer inequalities.
No global residual estimate is used to justify the reference enclosures.
"""
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json

from qso_exact_solver import solve


TYPES = range(4)
PAIRS = tuple(combinations_with_replacement(TYPES, 2))
OUTPUTS = tuple(tuple(i for i in TYPES if i not in pair) for pair in PAIRS)
M = 12


def products(point):
    return tuple(point[i]*point[j]*(1 if i == j else 2) for i, j in PAIRS)


def grid():
    for a in range(M+1):
        for b in range(M-a+1):
            for c in range(M-a-b+1):
                point = a, b, c, M-a-b-c
                yield point, products(point)


def residual_numerator(rule, point, denominator, terms):
    image = [0]*4
    for i, v in zip(rule, terms):
        image[i] += v
    return sum(abs(image[i] - denominator*point[i]) for i in TYPES)


def reference(rule):
    P = [[[0]*4 for j in TYPES] for i in TYPES]
    for (i, j), k in zip(PAIRS, rule):
        P[i][j][k] = P[j][i][k] = 1
    result = solve(P, Fraction(1, 10**8))
    n, N = result['counts'], result['denominator']
    if N <= 0 or len(n) != 4 or min(n) < 0 or sum(n) != N or 5*max(n) > 2*N:
        raise ArithmeticError('Reference point outside the cap')
    error_num = 5*residual_numerator(rule, n, N, products(n))
    return n, N, error_num


def main():
    count = checks = fixed = 0
    samples = tuple(grid())
    for rule in product(*OUTPUTS):
        n, N, error_num = reference(rule)
        count += 1
        for point, terms in samples:
            checks += 1
            residual = residual_numerator(rule, point, M, terms)
            if residual == 0:
                # Direct fixed point, hence p by uniqueness.
                fixed += 1
                continue
            cross = sum(abs(point[i]*N - n[i]*M) for i in TYPES)
            # ||x-y|| + 5||V(y)-y|| <= 4||V(x)-x||, times M^2 N^2.
            if cross*M*N + error_num*M*M > 4*residual*N*N:
                raise ArithmeticError((rule, point, n, N))
    if (count, len(samples), checks) != (5184, 455, 2358720):
        raise ArithmeticError('Incomplete grid')
    print(json.dumps(dict(rules=count, points_per_rule=len(samples),
                          comparisons=checks, exact_fixed_points=fixed,
                          failures=0), indent=2))


if __name__ == '__main__':
    main()
