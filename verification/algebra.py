"""Exact offline checks of algebra used by GPEC, without invoking Julia.

The fixtures use Gaussian rationals and valid pivot permutations. The symbolic
Riccati checks require x > 0, nonzero coefficient denominators and a nonzero
endpoint derivative. These checks do not bound floating-point error or prove
ODE convergence, root existence, or numerical pseudoinverse rank selection.
"""
import unittest

import sympy as sp

I = sp.I
R = sp.Rational


def dense_reduction(order, factors, zeroed):
    """Compose dense right multipliers in pivot order, then project columns."""
    size = len(order)
    reduction = sp.eye(size)
    for position, pivot in enumerate(order):
        update = sp.zeros(size)
        for target in order[position + 1:]:
            update[pivot, target] = factors[pivot, target]
        reduction = (reduction * (sp.eye(size) + update)).applyfunc(sp.expand)
    retained = [1] * size
    for position in zeroed:
        retained[order[position]] = 0
    return reduction * sp.diag(*retained)


def split_reduction(order, factors, zeroed, *, mask_pivots=True):
    """Model the Julia split real/imaginary update with exact scalar arithmetic."""
    size = len(order)
    reduction = sp.eye(size)
    active = [True] * size
    for pivot in order:
        active[pivot] = False
        for target in range(size):
            factor = factors[pivot, target]
            if (mask_pivots and not active[target]) or factor == 0:
                continue
            x, y = factor.as_real_imag()
            for row in range(size):
                a, b = reduction[row, target].as_real_imag()
                c, d = reduction[row, pivot].as_real_imag()
                reduction[row, target] = (a + c * x - d * y) + I * (b + d * x + c * y)
    for position in zeroed:
        reduction[:, order[position]] = sp.zeros(size, 1)
    return reduction


class AlgebraTest(unittest.TestCase):
    def test_transform_regions(self):
        order1, order2 = (2, 0, 1), (1, 2, 0)
        factors1 = sp.Matrix([[2 * I, R(1, 2) + I, 3],
                              [-I, 0, 1], [R(2, 3) - I, 0, -1]])
        factors2 = sp.Matrix([[0, 1, I], [0, 1, 1 + I],
                              [R(-1, 3) + 2 * I, -2, 0]])
        stored = sp.Matrix([[1 + 2 * I, R(1, 3), -I], [2, I, 1 - I]])
        zeroed = (2,)
        first = dense_reduction(order1, factors1, zeroed)
        last = dense_reduction(order2, factors2, ())
        expected = (stored * first * last).applyfunc(sp.expand)
        self.assertEqual(first[:, order1[2]], sp.zeros(3, 1))

        suffix = sp.eye(3)
        for order, factors, dropped, reference in (
            (order2, factors2, (), stored * last),
            (order1, factors1, zeroed, expected),
        ):
            suffix = (split_reduction(order, factors, dropped) * suffix).applyfunc(sp.expand)
            self.assertEqual((stored * suffix).applyfunc(sp.expand), reference.applyfunc(sp.expand))

        conjugated = split_reduction(order1, factors1.conjugate(), zeroed)
        unmasked = split_reduction(order1, factors1, zeroed, mask_pivots=False)
        undropped = split_reduction(order1, factors1, ())
        for mutant in (conjugated * last, unmasked * last, undropped * last, last * first):
            self.assertNotEqual((stored * mutant).applyfunc(sp.expand), expected)

    def test_transform_empty_and_single_pivot(self):
        self.assertEqual(split_reduction((), sp.zeros(0), ()), sp.eye(0))
        self.assertEqual(dense_reduction((), sp.zeros(0), ()), sp.eye(0))
        self.assertEqual(split_reduction((0,), sp.Matrix([[3 * I]]), ()), sp.eye(1))
        self.assertEqual(split_reduction((0,), sp.Matrix([[3 * I]]), (0,)), sp.zeros(1))

    def test_cancelling_offset_rank(self):
        a, b, c, d, u, v = sp.symbols("a b c d u v", real=True)
        sx, sy = a + I * b, c + I * d
        sensitivity = sp.Matrix([[a, c], [b, d]])
        self.assertEqual(sensitivity.det(), sp.expand(sp.im(sp.conjugate(sx) * sy)))
        axis = sensitivity.subs({c: b, d: -a})
        self.assertEqual(axis.det(), -a**2 - b**2)
        # a² + b² > 0 for this axisymmetric inverse.
        x, y = (-sp.conjugate((u + I * v) / sx)).as_real_imag()
        target = sp.Matrix([-u, -v])
        self.assertEqual((axis * sp.Matrix([x, y]) - target).applyfunc(sp.cancel), sp.zeros(2, 1))
        self.assertNotEqual((axis * sp.Matrix([x, -y]) - target).applyfunc(sp.cancel), sp.zeros(2, 1))

        rank_one = sp.Matrix([[1, 2], [0, 0]])
        target = sp.Matrix([-3, 2])
        offset = rank_one.pinv() * target
        self.assertEqual(rank_one.T * (rank_one * offset - target), sp.zeros(2, 1))
        self.assertEqual((offset.T * sp.Matrix([-2, 1]))[0], 0)
        self.assertEqual(sp.zeros(2).pinv() * target, sp.zeros(2, 1))

    def test_riccati_coefficients_and_jacobian(self):
        x = sp.symbols("x", positive=True)
        W, h, A, B, C, E, G = sp.symbols("W h A B C E G")
        den = h + x**2
        f_a = x**2 / den
        f_ap = (den - 2 * x**2) / den
        f_b = A + B * x**2 + C * x**4
        f_c = h + E * x**2 + G * x**4
        rhs = -f_ap * W / x - W**2 / x + (f_b / (f_a * f_c)) * x**3
        # den and f_c must be nonzero for the original coefficient divisions.
        common_den = x * den * f_c
        numerator = -((h - x**2) * W + den * W**2) * f_c + x**2 * den**2 * f_b
        self.assertEqual(sp.cancel(common_den * rhs - numerator), 0)
        self.assertEqual(sp.cancel(f_ap + 2 * f_a - 1), 0)
        # Endpoint evaluation in the validated solution variable V=(W+1)/x.
        v = sp.Symbol("v")
        vp = 2 * (x * v - 1) / den - v**2 + f_b * den / f_c
        self.assertEqual(sp.cancel(rhs.subs(W, x*v-1) - v - x*vp), 0)
        self.assertNotEqual(sp.cancel(rhs.subs(W, x*v-1) - v + x*vp), 0)
        jac = -f_ap / x - 2 * W / x
        self.assertEqual(sp.cancel(sp.diff(rhs, W) - jac), 0)
        self.assertNotEqual(sp.cancel(sp.diff(rhs, W) - (-f_ap / x + 2 * W / x)), 0)

    def test_endpoint_and_surface_coupling(self):
        dp, dc, scale = sp.symbols("dp dc scale")
        # Evaluate N/D at positive pmin, with nonzero D = W'(pmin).
        D = sp.Symbol("D", nonzero=True)
        N = (dp - dc) * D - scale * sp.pi
        delta = sp.pi / D
        residual = dp - scale * delta - dc
        self.assertEqual(sp.expand(D * residual - N), 0)
        self.assertNotEqual(sp.cancel(delta - D / sp.pi), 0)
        self.assertNotEqual(sp.expand(D * (dp + scale * delta - dc) - N), 0)

        real, imag, shift = sp.symbols("real imag shift", real=True)
        scanned = real + I * imag
        self.assertEqual((scanned + shift).as_real_imag(), (real + shift, imag))
        self.assertEqual((scanned + I * shift).as_real_imag(), (real, imag + shift))

    def test_response_solve_orientation_and_adjoint(self):
        L = sp.Matrix([[2, 1 + I], [1 - I, 3]])
        A = sp.Matrix([[R(1, 2) + I, 2 - I], [R(2, 3), -I]])
        permeability = L.T.LUsolve(A.T).T.applyfunc(sp.expand)
        adjoint_difference = A.H - L
        right_solved = L.T.LUsolve(adjoint_difference.T).T.applyfunc(sp.expand)
        reluctance = L.LUsolve(right_solved).applyfunc(sp.expand)
        self.assertEqual((permeability * L).applyfunc(sp.expand), A)
        self.assertEqual((L * reluctance * L).applyfunc(sp.expand), adjoint_difference)
        self.assertNotEqual((L * permeability).applyfunc(sp.expand), A)
        self.assertNotEqual((L * reluctance * L).applyfunc(sp.expand), A.T - L)


if __name__ == "__main__":
    unittest.main()
