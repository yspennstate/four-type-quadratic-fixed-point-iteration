# Averaging and error bounds for four-type strictly non-Volterra quadratic stochastic operators

Zenodo: [doi:10.5281/zenodo.25627154](https://doi.org/10.5281/zenodo.25627154) (all versions).

**Yitzchak Shmalo** · 18 December 2026 · Research preprint

[Read the paper](Averaging.pdf) · [LaTeX source](Averaging.tex) · [Exact solver](code/qso_exact_solver.py) · [Example output](code/example_results.json)

Each pair of parents produces a type different from either parent. The map on four type frequencies has a unique fixed point, yet a direct update can cycle between two vertices. The [earlier paper, Section 6](https://doi.org/10.5281/zenodo.23329731), proves uniqueness and the inequality for mass transfers between pairs of types. This follow-up uses that inequality to give a convergent iteration and an error certificate.

## Main estimates

- Keep three fifths of the current distribution and update the other two fifths. After at most three steps, every coordinate is at most two fifths. On this region the sharp uniform one-step contraction factor in the sum of absolute differences is **23/25**.
- For every probability vector `x`, the distance to the fixed point in that norm is at most **four times** the distance between `x` and `V(x)`. The certificate is valid across the whole simplex.
- Theorem 2.4 proves convergence for any positive update fraction below approximately 0.53934. Sections 5 and 6 treat changes in the probabilities and the differential equation. The last page links the notation to its definitions.

## Compute a certified approximation

Use Python 3.9 or later with its standard library. From the `code` directory run

```sh
python qso_exact_solver.py
python test_solver.py
python check_grid.py
```

The first command reproduces `example_results.json`. The second runs the unit tests and the finite check of the contraction constant. The last command checks the global error bound on a grid using the older local estimate to enclose each reference point independently.

To supply your own rule, use indices 0 through 3. A rule takes two parent indices in increasing order, allowing equality, and returns a dictionary of output probabilities. Use integers, fractions or rational strings. The solver rejects floating-point input.

```python
from fractions import Fraction
from qso_exact_solver import certify, solve, tensor

def rule(i, j):
    allowed = [r for r in range(3) if r not in (i, j)]
    return {r: Fraction(1, len(allowed)) for r in allowed}

P = tensor(rule)
result = solve(P, "7/1000000")
print(result["point"], result["steps"])
print(certify(P, result["point"]))
```

Here the fixed point is exactly `(1/3, 1/3, 1/3, 0)`. After 25 updates the solver returns a certificate of `122/21428575`, below the requested tolerance. A full array `P[i][j][r]` can also be passed directly to either function. Each row is nonnegative, sums to one, is symmetric in the parents and gives zero probability to both parental types.

## What the checks cover

| Calculation | Coverage | Result |
|---|---|---|
| Column variation | 5,184 deterministic rules at 12 vertices | Maximum 23/25 |
| Residual comparison | 5,184 rules at 455 grid points | 2,358,720 pairs, 264 exact fixed points, zero failures |
| Rational approximation | Cap, boundary and unequal-weight rules | 9, 25 and 24 updates respectively |

All example certificates are recomputed with ordered parent products. The paper supplies the proofs for arbitrary admissible real coefficients. The earlier Lean verification concerns the uniqueness result.

## Source and disclosures

Compile `Averaging.tex` twice with a current LaTeX distribution, or use Tectonic. The figures and tables are typeset directly from the formulas. The paper includes funding, competing interests, references and a statement of AI contributions. The results are presented for mathematical review.
