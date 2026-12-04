"""
fast_bessel_products.py
=======================

Tables of spherical-Bessel product integrals,

    I[i, j, l]  =  ∫  S(x) x^u  j_l(k_i x)  j_{l+N}(q_j x)  dx ,      l = 0 ... lmax,

for arrays k, q, an integer power u, an integer order shift N and a weight
S(x) that is a piecewise polynomial (bessel_product_kernels.PiecewisePolynomial,
e.g. cubic on many sub-intervals) or simply 1 on [a, b].
Output shape (Nk, Nq, lmax + 1); entries with l + N < 0 are NaN.

Two steps
---------
    solver = BesselProductSolver(k, q, lmax, edges=edges, max_shift=6)   # 1. grid: reusable

    tables = solver.compute_tables(weights, [("b", 2, 0), ("f", 2, 2), ("f", 2, -2)])
    tables[("f", 2, 2)]              # 2. one array per request (weights may change between calls)

    # plain monomial weight x^n on [a, b]
    solver = BesselProductSolver(k, q, lmax, a, b, max_shift=2)
    I = solver(2)                    # n = 2, N = 0
    I0, I2 = solver([0, 2], N=[0, 2])

With cosmo_model, pass `solver.tables_function` as `tables_function=`.
All requests of one call share the sines, cosines and Legendre polynomials,
so one call with many requests is much cheaper than many calls.
`max_shift` is the largest |N| that will be requested.

Three methods
-------------
Every (k, q) pair is sent to one of three methods, chosen from the pair alone
(`solver.method[i, j]`: 0 = gl, 1 = chebyshev, 2 = endpoint; `solver.describe()`):

    (a) "gl"        both k, q <= k_gl
        Gauss-Legendre in x on the sub-intervals of the weight. The tables
        j_l(k x_m), j_l(q x_m) are built once (Miller's algorithm); every
        request is one matrix product per l. Exact in the evanescent region.

    (b) "chebyshev" everything else
        Product formula + Chebyshev-Legendre transform:
            j_l(kx) j_l(qx) = 1/2 ∫_{-1}^{1} j_0(κx) P_l(μ) dμ,   κ² = k² + q² - 2kqμ,
            I_l = 1/2 ∫ F(κ(μ)) P_l(μ) dμ,   F(κ) = ∫ S(x) x^u j_0(κx) dx.
        Needs about 1.25 b min(k, q) Chebyshev points.

    (c) "endpoint"  both k, q >= k_endpoint  (and the two windows fit)
        The same Legendre integral written in κ ∈ [|k-q|, k+q]. For
        min(k, q)·a >> lmax only the two ends of that interval contribute; the
        middle is removed with a smooth erfc window and each end is integrated
        with a fixed number of Gauss-Legendre nodes, independent of k.

The kernel F(κ) is a function of one variable. It is tabulated once per call
on a fine uniform κ grid (closed form: a sum over the edges of the weight) and
(b), (c) read it by interpolation, so their cost does not depend on the number
of sub-intervals.

Order shift N ≠ 0
-----------------
(a) handles any N directly. In (b) and (c) the product formula gives

    j_l(kx) j_{l+N}(qx) = 1/2 ∫ j_Q(κx)/κ^Q  Σ_j C(Q,j) q^{Q-j} (-k)^j P_{l+j}(μ) dμ,   Q = |N|,

an alternating sum that loses about (2k/|k-q|)^Q in accuracy. So:

    * well-separated pairs, |k - q| >= 0.3 max(k, q): the binomial sum as it stands;
    * close pairs: only N = 0 and N = 1 come from the product formula, and
      larger shifts follow from the Bessel recurrence applied under the
      integral (Bloomfield, Face & Moss 2017, arXiv:1703.06428, Eq. 61):

          A_N^u = (2(l+N) - 1)/q · A_{N-1}^{u-1}  -  A_{N-2}^u ,
          A_N^u[l] = ∫ S x^u j_l(kx) j_{l+N}(qx) dx ;

      negative N is the same with k and q exchanged.

Accuracy
--------
Relative to the size of the pair, ∫ |S| x^u |j_0(kx) j_0(qx)| dx: about 1e-11
or better, and about 1e-10 for odd N at k ≈ q. Two caveats for (b) and (c):
    * entries far below the size of the pair carry that absolute error, not a
      relative one; entries that are negligible because a Bessel function is
      deep in its evanescent region (order >> argument) are set to exactly 0;
    * for close pairs the recurrence multiplies that absolute error by about
      (2l / (q a))^{|N|-1} in rows with l > q a / 2 (measured: still below
      1e-10 for k b >= 15, lmax = 200, |N| <= 6). Set k_gl by hand to send
      small wavenumbers through (a) if that matters.

Speed
-----
With numba installed the hot parts are compiled, each parallel over its
outermost loop (one thread per (k, q) pair, per row of a Bessel table or per
κ of the kernel table). Without numba the same results come from NumPy code,
more slowly. The first call compiles (a few seconds, cached on disk).

Re-used PolyBessel modules
--------------------------
    bessel_product_kernels   PiecewisePolynomial, Bessel coefficients, recommended_n_points
    cheb_leg_transform       DenseChebyshevLegendreTransform (FFT version for large grids)
    gauss_legendre_tables    panel edges and node counts
"""

import math
from functools import lru_cache
from math import comb

import numpy as np
from scipy.special import erfc, spherical_jn

import bessel_product_kernels as bpk
import gauss_legendre_tables as glt
from cheb_leg_transform import ChebyshevLegendreTransform, DenseChebyshevLegendreTransform

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:                      # NumPy fallbacks are used instead
    HAVE_NUMBA = False

    def njit(*args, **kwargs):           # so the decorated definitions below still import
        return lambda function: function
    prange = range

GL, CHEBYSHEV, ENDPOINT = 0, 1, 2
METHOD_NAMES = {GL: "gl", CHEBYSHEV: "chebyshev", ENDPOINT: "endpoint"}

# Pairs with |k - q| >= SEPARATION * max(k, q) use the plain binomial sum for N ≠ 0.
SEPARATION = 0.3

# Kernel table: κ step = KERNEL_PHASE_STEP / b, read with INTERPOLATION_POINTS-point Lagrange.
KERNEL_PHASE_STEP = 0.25
INTERPOLATION_POINTS = 14

UNIT_WEIGHT = "1"                        # name of the weight S = 1 used by the monomial interface


# ===========================================================================
# 1. Spherical Bessel functions by recurrence (Miller's algorithm)
# ===========================================================================

def miller_start_order(lmax):
    """Order at which the downward recurrence starts (Numerical-Recipes rule for double precision)."""
    return lmax + 12 + int(np.sqrt(160.0 * (lmax + 1)))


def spherical_jn_miller(lmax, z):
    """
    j_0(z) ... j_lmax(z) for an array z > 0. Returns shape (lmax + 1,) + z.shape.

    The recurrence j_{l-1} + j_{l+1} = (2l + 1)/z · j_l is stable upwards while
    l < z and downwards while l > z, so:

      z >= lmax + 1 : upward recurrence from j_0, j_1 (all orders are below z).
      z <  lmax + 1 : Miller's algorithm. Start far above lmax with arbitrary
                      values (0, 1), recur downwards, and fix the overall scale
                      with the known j_0 or j_1 (whichever is larger, so a zero
                      of sin z does no harm). Intermediate values are rescaled
                      to avoid overflow; orders that underflow come out as 0.
    """
    z = np.asarray(z, dtype=float)
    if HAVE_NUMBA:
        rows = np.ascontiguousarray(z.reshape(z.shape[0], -1) if z.ndim > 1 else z.reshape(1, -1))
        table = _spherical_jn_numba(lmax, rows, miller_start_order(lmax))
        return table.reshape((lmax + 1,) + z.shape)
    return _spherical_jn_numpy(lmax, z)


def _spherical_jn_numpy(lmax, z):
    """NumPy version of spherical_jn_miller: one array operation per order."""
    flat = z.ravel()
    out = np.empty((lmax + 1, flat.size))

    j0 = np.sin(flat) / flat
    j1 = (j0 - np.cos(flat)) / flat
    if lmax == 0:
        return j0.reshape((1,) + z.shape)

    # -- upward ---------------------------------------------------------------
    up = flat >= lmax + 1
    zu = flat[up]
    out[0, up], out[1, up] = j0[up], j1[up]
    for l in range(1, lmax):
        out[l + 1, up] = (2 * l + 1) / zu * out[l, up] - out[l - 1, up]

    # -- downward (Miller) ----------------------------------------------------
    down = ~up
    if down.any():
        zd = flat[down]
        big = 1e150
        work = np.zeros((lmax + 1, zd.size))
        above, here = np.zeros(zd.size), np.ones(zd.size)          # f_{l+1}, f_l
        for l in range(miller_start_order(lmax), 0, -1):
            below = (2 * l + 1) / zd * here - above                # f_{l-1}
            overflow = np.abs(below) > big
            if overflow.any():                                     # rescale this column everywhere
                below[overflow] /= big
                here[overflow] /= big
                work[l:, overflow] /= big
            if l - 1 <= lmax:
                work[l - 1] = below
            above, here = here, below
        use_j0 = np.abs(j0[down]) >= np.abs(j1[down])
        with np.errstate(divide="ignore", invalid="ignore"):       # the unused branch may divide by 0
            scale = np.where(use_j0, j0[down] / work[0], j1[down] / work[1])
        out[:, down] = work * scale

    return out.reshape((lmax + 1,) + z.shape)


@njit(parallel=True, cache=True)
def _spherical_jn_numba(lmax, z, l_start):
    """Compiled spherical_jn_miller for a 2D array z; threads share out the rows of z. Returns [order, row, column]."""
    big = 1e150
    n_rows, n_cols = z.shape
    out = np.empty((lmax + 1, n_rows, n_cols))
    for row in prange(n_rows):
        values = np.empty(lmax + 1)
        for col in range(n_cols):
            zi = z[row, col]
            j0 = math.sin(zi) / zi
            j1 = (j0 - math.cos(zi)) / zi
            values[0] = j0
            if lmax >= 1 and zi >= lmax + 1:                     # upward
                values[1] = j1
                for l in range(1, lmax):
                    values[l + 1] = (2 * l + 1) / zi * values[l] - values[l - 1]
            elif lmax >= 1:                                      # downward (Miller)
                above, here = 0.0, 1.0
                for l in range(l_start, 0, -1):
                    below = (2 * l + 1) / zi * here - above
                    if abs(below) > big:
                        below /= big
                        here /= big
                        for stored in range(l, lmax + 1):
                            values[stored] /= big
                    if l - 1 <= lmax:
                        values[l - 1] = below
                    above, here = here, below
                scale = j0 / values[0] if abs(j0) >= abs(j1) else j1 / values[1]
                for l in range(lmax + 1):
                    values[l] *= scale
            for l in range(lmax + 1):
                out[l, row, col] = values[l]
    return out


def negligible_bessel(order, z, exponent=44.0):
    """
    True where j_order(z) is negligible: order + 1/2 > z and the Debye
    exponent ν (α - tanh α), cosh α = ν / z, exceeds `exponent`
    (|j| < e^{-44} ≈ 1e-19). Arrays broadcast.
    """
    nu = np.asarray(order, dtype=float) + 0.5
    ratio = np.maximum(nu / np.asarray(z, dtype=float), 1.0)
    alpha = np.arccosh(ratio)
    return nu * (alpha - np.tanh(alpha)) > exponent


# ===========================================================================
# 2. The kernels F(κ) = ∫ S(x) x^p j_Q(κx) / κ^Q dx, tabulated in κ
# ===========================================================================
#
# A "kernel" is a triple (weight name, Q, p). With S = Σ_d c[piece, d] x^d on each
# piece and  j_Q(t) = Re[ e^{it} Σ_m i^{m-Q-1} β_{Q,m} t^{-(m+1)} ]  (β: bpk.beta_coefficient),
#
#   F(κ) = Σ_edges Σ_d  w[edge, d] · κ^{-(Q+P+1)} · G_{Q,P}(κ e_edge),      P = p + d,
#   G_{Q,P}(t) = ∫ t^P j_Q(t) dt = Re Σ_m i^{m-Q-1} β_{Q,m} A_{P-m-1}(t),   A_e(t) = ∫ t^e e^{it} dt,
#
# where w[edge] = (coefficients left of the edge) - (coefficients right of it)
# (PiecewisePolynomial.edge_weights) and
#
#   e >= 0 : A_e = -i t^e e^{it} + i e A_{e-1},  A_0 = -i e^{it}       (polynomial × e^{it})
#   e <  0 : A_e = -W_ν,  W_ν(t) = ∫_t^∞ s^{-ν} e^{is} ds,  ν = -e      (tail integral)
#
# The tail form keeps negative powers accurate at large κ (a form with Si and
# Ci subtracts O(1) numbers to get a tiny result). W_ν comes from its
# asymptotic series and a stable downward recurrence for t >= 50 and from a
# continued fraction below. Below κ = CLOSED_FORM_FROM / e_first, where the
# closed form would cancel, the few grid points are done by direct
# Gauss-Legendre quadrature in x (nothing oscillates there).

_ASYMPTOTIC_FROM = 50.0
CLOSED_FORM_FROM = 8.0                   # smallest κ·e_first for which the closed form is used


def _tail_integrals_numpy(t, nu_max):
    """W_ν(t) = ∫_t^∞ s^{-ν} e^{is} ds for ν = 1 ... nu_max; complex array [ν - 1, point]."""
    W = np.zeros((nu_max, t.size), dtype=complex)
    phase = np.exp(1j * t)

    far = t >= _ASYMPTOTIC_FROM                # series at nu_max, then W_ν = i t^{-ν} e^{it} - i ν W_{ν+1}
    if far.any():
        tf = t[far]
        term = np.ones(tf.size, dtype=complex)
        total = term.copy()
        for i in range(1, 61):
            term = term * (nu_max + i - 1) * (-1j / tf)
            total += term
            if np.abs(term).max() < 1e-18:
                break
        W[nu_max - 1, far] = 1j * phase[far] * tf**(-nu_max) * total
        for nu in range(nu_max - 1, 0, -1):
            W[nu - 1, far] = 1j * phase[far] * tf**(-nu) - 1j * nu * W[nu, far]

    near = ~far                                # continued fraction (modified Lentz), z = -it
    if near.any():
        tn = t[near]
        for nu in range(1, nu_max + 1):
            bb = nu - 1j * tn
            c = np.full(tn.size, 1e300, dtype=complex)
            d = 1.0 / bb
            h = d.copy()
            for i in range(1, 2000):
                an = -i * (nu - 1 + i)
                bb = bb + 2.0
                d = 1.0 / (an * d + bb)
                c = bb + an / c
                delta = c * d
                h = h * delta
                if np.abs(delta - 1.0).max() < 1e-16:
                    break
            W[nu - 1, near] = tn**(1.0 - nu) * phase[near] * h
    return W


def _oscillatory_antiderivatives_numpy(t, e_min, e_max):
    """A_e(t) = ∫ t^e e^{it} dt for e = e_min ... e_max; complex array [e - e_min, point]."""
    A = np.zeros((e_max - e_min + 1, t.size), dtype=complex)
    phase = np.exp(1j * t)
    if e_max >= 0:
        A[-e_min] = -1j * phase
        for e in range(1, e_max + 1):
            A[e - e_min] = -1j * t**e * phase + 1j * e * A[e - 1 - e_min]
    if e_min < 0:
        last = min(-1, e_max)                                    # exponents e_min ... last are negative
        W = _tail_integrals_numpy(t, -e_min)
        for e in range(e_min, last + 1):
            A[e - e_min] = -W[-e - 1]
    return A


@njit(cache=True)
def _oscillatory_antiderivatives(t, e_min, e_max, A):
    """A[e - e_min] = ∫ t^e e^{it} dt for e = e_min ... e_max (complex work array A), at one t."""
    sin_t, cos_t = math.sin(t), math.cos(t)
    phase = complex(cos_t, sin_t)
    if e_max >= 0:
        A[-e_min] = complex(sin_t, -cos_t)
        power = 1.0
        for e in range(1, e_max + 1):
            power *= t
            A[e - e_min] = power * complex(sin_t, -cos_t) + 1j * e * A[e - 1 - e_min]
    if e_min >= 0:
        return
    nu_max = -e_min
    last = min(-1, e_max)
    if t >= _ASYMPTOTIC_FROM:                    # series at nu_max, then stable downward recurrence
        step = complex(0.0, -1.0 / t)
        term = complex(1.0, 0.0)
        total = term
        for i in range(1, 61):
            term = term * (nu_max + i - 1) * step
            total += term
            if abs(term.real) + abs(term.imag) < 1e-18:
                break
        W = 1j * phase * t**(-nu_max) * total
        if e_min <= last:
            A[0] = -W
        for nu in range(nu_max - 1, 0, -1):
            W = 1j * phase * t**(-nu) - 1j * nu * W
            if -nu <= last:
                A[-nu - e_min] = -W
    else:                                        # continued fraction for each ν (modified Lentz)
        for e in range(e_min, last + 1):
            nu = -e
            bb = complex(nu, -t)
            c = complex(1e300, 0.0)
            d = 1.0 / bb
            h = d
            for i in range(1, 2000):
                an = -float(i * (nu - 1 + i))
                bb += 2.0
                d = 1.0 / (an * d + bb)
                c = bb + an / c
                delta = c * d
                h *= delta
                if abs(delta.real - 1.0) + abs(delta.imag) < 1e-16:
                    break
            A[e - e_min] = -(t**(1.0 - nu)) * phase * h


@njit(parallel=True, cache=True)
def _closed_form_kernels_numba(kappa, edges, edge_weights, kernel_weight, kernel_Q, kernel_p,
                               used, re, im, e_min, e_max, P_min):
    """Closed-form kernels at κ[g] (all κ·e >= CLOSED_FORM_FROM); threads share out κ. Returns [kernel, g]."""
    n_kernels, n_degree = kernel_Q.size, edge_weights.shape[2]
    n_Q, n_P = used.shape
    out = np.zeros((n_kernels, kappa.size))
    for g in prange(kappa.size):
        kap = kappa[g]
        A = np.zeros(e_max - e_min + 1, dtype=np.complex128)
        G = np.zeros((n_Q, n_P))
        total = np.zeros(n_kernels)
        for edge in range(edges.size):
            _oscillatory_antiderivatives(kap * edges[edge], e_min, e_max, A)
            for Q in range(n_Q):                               # κ^{-(Q+P+1)} G_{Q,P}(κ e)
                for iP in range(n_P):
                    if used[Q, iP]:
                        P = P_min + iP
                        value = 0.0
                        for m in range(Q + 1):
                            a = A[P - m - 1 - e_min]
                            value += re[Q, m] * a.real - im[Q, m] * a.imag
                        G[Q, iP] = value / kap**(Q + P + 1)
            for j in range(n_kernels):
                first = kernel_p[j] - P_min
                for d in range(n_degree):
                    total[j] += edge_weights[kernel_weight[j], edge, d] * G[kernel_Q[j], first + d]
        for j in range(n_kernels):
            out[j, g] = total[j]
    return out


def _closed_form_kernels_numpy(kappa, edges, edge_weights, kernel_weight, kernel_Q, kernel_p,
                               used, re, im, e_min, e_max, P_min):
    """NumPy version of _closed_form_kernels_numba: one pass over κ per edge."""
    n_kernels, n_degree = kernel_Q.size, edge_weights.shape[2]
    n_Q, n_P = used.shape
    out = np.zeros((n_kernels, kappa.size))
    for edge in range(edges.size):
        A = _oscillatory_antiderivatives_numpy(kappa * edges[edge], e_min, e_max)
        G = np.zeros((n_Q, n_P, kappa.size))
        for Q, iP in zip(*np.nonzero(used)):
            P = P_min + iP
            rows = P - np.arange(Q + 1) - 1 - e_min
            G[Q, iP] = (re[Q, :Q + 1] @ A[rows].real - im[Q, :Q + 1] @ A[rows].imag) / kappa**(Q + P + 1)
        for j in range(n_kernels):
            first = kernel_p[j] - P_min
            out[j] += edge_weights[kernel_weight[j], edge] @ G[kernel_Q[j], first:first + n_degree]
    return out


class KernelTable:
    """
    F_j(κ) for kernels j = (weight name, Q, p) on the uniform grid κ = (g - pad)·step.
    F is even in κ, so the `pad` points at negative κ are mirror images.
    """

    def __init__(self, weights, kernels, kappa_max, phase_step=KERNEL_PHASE_STEP):
        self.kernels = tuple(kernels)
        self.index = {kernel: j for j, kernel in enumerate(self.kernels)}
        names = sorted({name for name, Q, p in self.kernels})
        edges = bpk._check_shared_edges({name: weights[name] for name in names})
        self.step = phase_step / edges[-1]
        self.pad = INTERPOLATION_POINTS // 2 + 1
        n_grid = int(np.ceil(kappa_max / self.step)) + 1 + self.pad
        kappa = self.step * np.arange(n_grid)

        # layout shared by all kernels
        degree = max(weights[name].degree for name in names)
        edge_weights = np.zeros((len(names), edges.size, degree + 1))
        for i, name in enumerate(names):
            edge_weights[i, :, :weights[name].degree + 1] = weights[name].edge_weights()
        kernel_weight = np.array([names.index(name) for name, Q, p in self.kernels])
        kernel_Q = np.array([Q for name, Q, p in self.kernels])
        kernel_p = np.array([p for name, Q, p in self.kernels])
        Q_max, P_min, P_max = kernel_Q.max(), kernel_p.min(), kernel_p.max() + degree
        e_min, e_max = int(P_min - Q_max - 1), int(P_max - 1)
        used = np.zeros((Q_max + 1, P_max - P_min + 1), dtype=np.bool_)
        for Q, p in zip(kernel_Q, kernel_p):
            used[Q, p - P_min:p - P_min + degree + 1] = True
        re, im = np.zeros((Q_max + 1, Q_max + 1)), np.zeros((Q_max + 1, Q_max + 1))
        for Q in range(Q_max + 1):
            for m in range(Q + 1):
                coefficient = 1j**(m - Q - 1) * bpk.beta_coefficient(Q, m)
                re[Q, m], im[Q, m] = coefficient.real, coefficient.imag

        values = np.empty((len(self.kernels), n_grid))
        closed = kappa * edges[0] >= CLOSED_FORM_FROM
        evaluate = _closed_form_kernels_numba if HAVE_NUMBA else _closed_form_kernels_numpy
        values[:, closed] = evaluate(np.ascontiguousarray(kappa[closed]), edges, edge_weights, kernel_weight,
                                     kernel_Q, kernel_p, used, re, im, e_min, e_max, int(P_min))
        values[:, ~closed] = self._by_quadrature(kappa[~closed], weights, edges)

        self.values = np.ascontiguousarray(np.concatenate([values[:, self.pad:0:-1], values], axis=1))
        j = np.arange(INTERPOLATION_POINTS)
        self.barycentric = np.array([(-1.0)**i * comb(INTERPOLATION_POINTS - 1, i) for i in j])

    def _by_quadrature(self, kappa, weights, edges):
        """F at the few smallest κ: Gauss-Legendre on every sub-interval of the weight."""
        counts = [glt.nodes_for_phase(kappa.max() * (hi - lo), minimum=6, margin=6)
                  for lo, hi in zip(edges[:-1], edges[1:])]
        x, w = glt.gauss_legendre_panels(edges, counts)
        sampled = {name: w * weights[name](x) for name in {name for name, Q, p in self.kernels}}
        out = np.empty((len(self.kernels), kappa.size))
        bessel = {}
        for j, (name, Q, p) in enumerate(self.kernels):
            if Q not in bessel:                                  # j_Q(κx) / κ^Q, with its κ -> 0 limit
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = spherical_jn(Q, np.outer(kappa, x)) / kappa[:, None]**Q
                limit = x**Q / np.prod(np.arange(1.0, 2 * Q + 2, 2.0))
                bessel[Q] = np.where(kappa[:, None] > 0, ratio, limit)
            out[j] = bessel[Q] @ (sampled[name] * x**float(p))
        return out

    def select(self, kernels):
        """Row numbers of `kernels` in the table."""
        return np.array([self.index[kernel] for kernel in kernels], dtype=np.int64)

    def __call__(self, kappa, rows):
        """F for the table rows `rows` at an array κ >= 0 (NumPy interpolation). Shape (len(rows),) + κ.shape."""
        kappa = np.asarray(kappa, dtype=float)
        position = kappa.ravel() / self.step + self.pad
        first = np.floor(position).astype(np.int64) - (INTERPOLATION_POINTS // 2 - 1)
        offset = position - first
        nodes = np.arange(INTERPOLATION_POINTS)
        difference = offset[:, None] - nodes
        exact = difference == 0.0
        with np.errstate(divide="ignore"):
            basis = self.barycentric / np.where(exact, 1.0, difference)
        basis = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), basis)
        basis /= basis.sum(axis=1, keepdims=True)
        stencil = self.values[np.asarray(rows)][:, first[:, None] + nodes]          # [kernel, point, node]
        return np.einsum("jpn,pn->jp", stencil, basis).reshape((len(rows),) + kappa.shape)


@njit(cache=True)
def _interpolate_at(kappa, values, rows, inverse_step, pad, barycentric, out):
    """out[j] = F_{rows[j]}(κ) by barycentric Lagrange interpolation on the uniform κ grid."""
    n = barycentric.size
    position = kappa * inverse_step + pad
    first = int(math.floor(position)) - (n // 2 - 1)
    offset = position - first
    for i in range(n):
        if offset == i:                                          # exactly on a grid point
            for j in range(rows.size):
                out[j] = values[rows[j], first + i]
            return
    denominator = 0.0
    for j in range(rows.size):
        out[j] = 0.0
    for i in range(n):
        factor = barycentric[i] / (offset - i)
        denominator += factor
        for j in range(rows.size):
            out[j] += factor * values[rows[j], first + i]
    for j in range(rows.size):
        out[j] /= denominator


@njit(parallel=True, cache=True)
def _chebyshev_kernels_numba(k, q, one_minus_mu, values, rows, inverse_step, pad, barycentric):
    """Kernels on the Chebyshev mesh of each pair; threads share out the pairs. Returns [kernel, pair, point]."""
    n_pairs, n_points, n_kernels = k.size, one_minus_mu.size, rows.size
    out = np.empty((n_kernels, n_pairs, n_points))
    for pair in prange(n_pairs):
        at_node = np.empty(n_kernels)
        difference2, twice_product = (k[pair] - q[pair])**2, 2.0 * k[pair] * q[pair]
        for m in range(n_points):
            kappa = math.sqrt(difference2 + twice_product * one_minus_mu[m])
            _interpolate_at(kappa, values, rows, inverse_step, pad, barycentric, at_node)
            for j in range(n_kernels):
                out[j, pair, m] = at_node[j]
    return out


# ===========================================================================
# 3. Endpoint method: half the Legendre integrals of every kernel, for each pair
# ===========================================================================
#
#   H[j, pair, l] = 1/2 ∫ F_j(κ(μ)) P_l(μ) dμ  ≈  1/(2kq) Σ_m w_m W(κ_m) κ_m F_j(κ_m) P_l(μ_m)

@njit(parallel=True, cache=True)
def _endpoint_sums_numba(k, q, near_lo, near_hi, near_center, far_lo, far_hi, far_center, sigma,
                         t_near, w_near, t_far, w_far, n_orders,
                         values, rows, inverse_step, pad, barycentric):
    """Threads share out the pairs; one thread does nodes, kernels and the Legendre recurrence of a pair."""
    n_pairs, n_kernels = k.size, rows.size
    n_near, n_far = t_near.size, t_far.size
    n_nodes = n_near + n_far
    root2_sigma = math.sqrt(2.0) * sigma
    out = np.empty((n_kernels, n_pairs, n_orders))

    for pair in prange(n_pairs):
        kq = k[pair] * q[pair]
        difference2, total2 = (k[pair] - q[pair])**2, (k[pair] + q[pair])**2
        mu = np.empty(n_nodes)
        g = np.empty((n_kernels, n_nodes))
        at_node = np.empty(n_kernels)

        for m in range(n_nodes):
            if m < n_near:                                      # near window: 1 at κ = |k - q|, erfc roll-off
                half = 0.5 * (near_hi[pair] - near_lo[pair])
                kappa = 0.5 * (near_hi[pair] + near_lo[pair]) + half * t_near[m]
                window = 0.5 * math.erfc((kappa - near_center[pair]) / root2_sigma)
                weight = half * w_near[m]
                mu[m] = 1.0 - (kappa * kappa - difference2) / (2.0 * kq)
            else:                                               # far window: 1 at κ = k + q
                half = 0.5 * (far_hi[pair] - far_lo[pair])
                kappa = 0.5 * (far_hi[pair] + far_lo[pair]) + half * t_far[m - n_near]
                window = 0.5 * math.erfc(-(kappa - far_center[pair]) / root2_sigma)
                weight = half * w_far[m - n_near]
                mu[m] = -1.0 + (total2 - kappa * kappa) / (2.0 * kq)
            _interpolate_at(kappa, values, rows, inverse_step, pad, barycentric, at_node)
            common = weight * window * kappa / (2.0 * kq)
            for j in range(n_kernels):
                g[j, m] = common * at_node[j]

        # Legendre recurrence at all nodes, one dot product per kernel and order
        previous = np.ones(n_nodes)
        here = mu.copy()
        for j in range(n_kernels):
            total0, total1 = 0.0, 0.0
            for m in range(n_nodes):
                total0 += g[j, m]
                total1 += g[j, m] * here[m]
            out[j, pair, 0] = total0
            if n_orders > 1:
                out[j, pair, 1] = total1
        for l in range(1, n_orders - 1):
            c1, c2 = (2 * l + 1) / (l + 1), l / (l + 1)
            for m in range(n_nodes):
                following = c1 * mu[m] * here[m] - c2 * previous[m]
                previous[m] = here[m]
                here[m] = following
            for j in range(n_kernels):
                total = 0.0
                for m in range(n_nodes):
                    total += g[j, m] * here[m]
                out[j, pair, l + 1] = total
    return out


def _endpoint_sums_numpy(k, q, near_lo, near_hi, near_center, far_lo, far_hi, far_center, sigma,
                         t_near, w_near, t_far, w_far, n_orders, table, rows):
    """NumPy version of _endpoint_sums_numba: arrays [pair, node], one array operation per order."""
    def piece(lo, hi, center, t, w, sign):
        half, mid = 0.5 * (hi - lo)[:, None], 0.5 * (hi + lo)[:, None]
        kappa = mid + half * t
        return kappa, half * w * 0.5 * erfc(sign * (kappa - center[:, None]) / (np.sqrt(2.0) * sigma))

    kq = (k * q)[:, None]
    kap_n, w_n = piece(near_lo, near_hi, near_center, t_near, w_near, +1.0)
    kap_f, w_f = piece(far_lo, far_hi, far_center, t_far, w_far, -1.0)
    mu = np.concatenate([1.0 - (kap_n**2 - ((k - q)**2)[:, None]) / (2.0 * kq),
                         -1.0 + (((k + q)**2)[:, None] - kap_f**2) / (2.0 * kq)], axis=1)
    kappa = np.concatenate([kap_n, kap_f], axis=1)
    weights = np.concatenate([w_n, w_f], axis=1)
    g = weights * kappa / (2.0 * kq) * table(kappa, rows)                          # [kernel, pair, node]

    out = np.empty((len(rows), k.size, n_orders))
    previous, here = np.ones_like(mu), mu
    out[:, :, 0] = g.sum(axis=2)
    if n_orders > 1:
        out[:, :, 1] = np.einsum("jpm,pm->jp", g, here)
    for l in range(1, n_orders - 1):
        previous, here = here, ((2 * l + 1) * mu * here - l * previous) / (l + 1)
        out[:, :, l + 1] = np.einsum("jpm,pm->jp", g, here)
    return out


@lru_cache(maxsize=None)
def _gauss_legendre(n):
    return np.polynomial.legendre.leggauss(n)


# ===========================================================================
# 4. From Legendre integrals to the tables: which kernels, and how to combine
# ===========================================================================

class _Plan:
    """
    What a list of requests [(weight, u, N), ...] needs from the product formula.

    separated = True  : binomial sum, kernel (weight, |N|, u) for each request.
    separated = False : kernels (weight, 0, p) and (weight, 1, p) only, then the order recurrence.
    """

    def __init__(self, requests, separated, lmax):
        self.requests, self.separated, self.lmax = list(requests), separated, lmax
        needed = set()
        for name, u, N in self.requests:
            if separated:
                needed.add((name, abs(N), u))
            else:
                self._base_kernels(name, abs(N), u, needed)
        self.kernels = tuple(sorted(needed))
        self.index = {kernel: j for j, kernel in enumerate(self.kernels)}
        highest_shift = max(Q for name, Q, p in self.kernels)
        self.n_orders = lmax + 1 + highest_shift           # Legendre orders 0 ... lmax + highest shift

    def _base_kernels(self, name, shift, power, needed):
        if shift <= 1:
            needed.add((name, shift, power))
        else:
            self._base_kernels(name, shift - 1, power - 1, needed)
            self._base_kernels(name, shift - 2, power, needed)

    def tables(self, H, k, q):
        """
        H[j, pair, l] = 1/2 ∫ F_j P_l dμ for the kernels of this plan; k, q per pair.
        Returns one array [pair, l], l = 0 ... lmax, per request.
        """
        lmax = self.lmax
        l = np.arange(lmax + 1)
        results = []
        cache = {}

        def shifted(name, shift, power, high, low, swapped):
            """A[pair, l] = ∫ S x^power j_l(low x) j_{l+shift}(high x) dx, shift >= 0."""
            key = (name, shift, power, swapped)
            if key not in cache:
                if shift == 0:
                    cache[key] = H[self.index[(name, 0, power)]][:, :lmax + 1]
                elif shift == 1:
                    h = H[self.index[(name, 1, power)]]
                    cache[key] = high[:, None] * h[:, :lmax + 1] - low[:, None] * h[:, 1:lmax + 2]
                else:                                     # Bessel recurrence on the higher-order factor
                    cache[key] = ((2 * (l + shift) - 1) / high[:, None]
                                  * shifted(name, shift - 1, power - 1, high, low, swapped)
                                  - shifted(name, shift - 2, power, high, low, swapped))
            return cache[key]

        for name, u, N in self.requests:
            Q = abs(N)
            high, low = (q, k) if N >= 0 else (k, q)       # the factor with the higher order
            if self.separated:
                h = H[self.index[(name, Q, u)]]
                table = np.zeros((k.size, lmax + 1))
                for j in range(Q + 1):
                    table += comb(Q, j) * (high**(Q - j) * (-low)**j)[:, None] * h[:, j:j + lmax + 1]
            else:
                table = shifted(name, Q, u, high, low, N < 0)
            if N < 0:                                      # table is indexed by the lower order l + N
                moved = np.full_like(table, np.nan)
                moved[:, Q:] = table[:, :lmax + 1 - Q]
                table = moved
            results.append(table)
        return results


# ===========================================================================
# 5. The solver
# ===========================================================================

class BesselProductSolver:
    """
    Precomputes everything that depends only on the grid (k, q, lmax and the
    integration range); the tables for given weights and requests follow from
    `compute_tables`, or from calling the object for a monomial weight.

    Parameters
    ----------
    k, q        : 1D arrays of positive wavenumbers.
    lmax        : largest order l; orders 0 ... lmax are returned.
    a, b        : integration limits, 0 < a < b   (or give `edges`).
    edges       : edges of the sub-intervals of the piecewise-polynomial weights
                  (a = edges[0], b = edges[-1]). Needed for weights with more
                  than one sub-interval: the Gauss-Legendre nodes follow them.
    max_shift   : largest |N| that will be requested (default 0).
    k_gl        : pairs with max(k, q) <= k_gl use Gauss-Legendre in x.
                  Default: the largest value up to k_endpoint for which this is
                  estimated cheaper than the transform and the Bessel tables
                  fit in `gl_memory` bytes (0 = no Gauss-Legendre block).
    k_endpoint  : pairs with min(k, q) >= k_endpoint use the endpoint method.
                  Default: max(6 (lmax + max_shift + 1/2), 300) / a.
    gl_memory   : memory allowed for the Gauss-Legendre Bessel tables (default 1 GB).
    endpoint_margin : extra Gauss-Legendre nodes per window on top of the
                  phase-based count (accuracy knob of the endpoint method).
    dense_max_points : largest Chebyshev grid for which the dense transform is
                  used; larger grids use the FFT-based transform.
    """

    # Endpoint-window constants (see _endpoint_geometry).
    HEIGHT_FACTOR = 4.0        # window starts where the triangle height reaches 4 L / a
    SIGMA_TIMES_A = 11.5       # erfc width σ = 11.5 / a      -> leakage ~ exp(-(0.75 a σ)² / 2) ~ 1e-16
    HALF_WIDTH = 8.5           # window cut at ± 8.5 σ        -> remaining jump ~ 1e-17

    def __init__(self, k, q, lmax, a=None, b=None, edges=None, max_shift=0, k_gl=None, k_endpoint=None,
                 gl_memory=1e9, endpoint_margin=40, dense_max_points=4097):
        self.k = np.atleast_1d(np.asarray(k, dtype=float))
        self.q = np.atleast_1d(np.asarray(q, dtype=float))
        self.lmax, self.max_shift = int(lmax), int(max_shift)
        if edges is None:
            if a is None or b is None:
                raise ValueError("give either a and b, or edges")
            edges = [a, b]
        self.edges = np.asarray(edges, dtype=float)
        self.a, self.b = float(self.edges[0]), float(self.edges[-1])
        if not 0 < self.a < self.b or np.any(np.diff(self.edges) <= 0):
            raise ValueError("need 0 < a < b and increasing edges")
        if np.any(self.k <= 0) or np.any(self.q <= 0):
            raise ValueError("k and q must be positive")
        self.endpoint_margin = endpoint_margin
        self.dense_max_points = dense_max_points

        self.top_order = self.lmax + self.max_shift            # highest Bessel / Legendre order ever needed
        L = self.top_order + 0.5
        self.k_endpoint = max(6.0 * L, 300.0) / self.a if k_endpoint is None else float(k_endpoint)
        self.k_gl = self._largest_gl_threshold(gl_memory) if k_gl is None else float(k_gl)

        self._classify()
        self._setup_gl()
        self._setup_chebyshev()
        self._setup_endpoint()

    # -----------------------------------------------------------------------
    # Step 1a: which method for which pair
    # -----------------------------------------------------------------------

    def _gl_rule(self, max_frequency):
        """Gauss-Legendre nodes and weights on the sub-intervals, resolving `max_frequency`."""
        panels = glt.default_panel_edges(self.a, self.b, max_frequency, breakpoints=self.edges)
        counts = [glt.nodes_for_phase(max_frequency * (hi - lo), minimum=6, margin=6)
                  for lo, hi in zip(panels[:-1], panels[1:])]
        return panels, counts

    def _largest_gl_threshold(self, gl_memory):
        """
        The largest k_gl <= k_endpoint for which the Gauss-Legendre block
        (a) fits its Bessel tables in gl_memory bytes and (b) is estimated to
        cost less than the Chebyshev transform on the same pairs:

            Gauss-Legendre  ~ pairs · n_x · (lmax + 1)      (one matrix product per l)
            Chebyshev       ~ Σ_pairs M² / 2                (dense transform, M points)

        With many sub-intervals n_x is large even at small k, and (b) hands
        those pairs to the transform; with one interval it keeps them here.
        """
        values = np.unique(np.concatenate([self.k, self.q]))
        values = values[values <= self.k_endpoint]
        if values.size == 0:
            return 0.0
        candidates = np.unique(values[np.linspace(0, values.size - 1, min(values.size, 40)).astype(int)])
        points = {m: bpk.recommended_n_points(m, m, self.b, self.top_order) for m in values}
        best = 0.0
        for threshold in candidates:
            ks, qs = self.k[self.k <= threshold], self.q[self.q <= threshold]
            if len(ks) == 0 or len(qs) == 0:
                continue
            n_nodes = sum(self._gl_rule(ks.max() + qs.max())[1])
            if 8.0 * (self.top_order + 1) * (len(ks) + len(qs)) * n_nodes > gl_memory:
                break                                            # memory only grows with the threshold
            M = np.array([points[m] for m in np.minimum.outer(ks, qs).ravel()], dtype=float)
            if 2.0 * len(ks) * len(qs) * n_nodes * (self.lmax + 1.0) <= 0.5 * np.sum(M**2):   # 2: measured cost ratio
                best = float(threshold)
        return self.k_endpoint if best == candidates[-1] else best

    def _classify(self):
        K, Q = np.meshgrid(self.k, self.q, indexing="ij")
        smaller, larger = np.minimum(K, Q), np.maximum(K, Q)

        self.method = np.full(K.shape, CHEBYSHEV)
        self.method[larger <= self.k_gl] = GL
        endpoint = (smaller >= self.k_endpoint) & self._endpoint_geometry(K, Q)["fits"]
        self.method[endpoint & (self.method != GL)] = ENDPOINT
        # N ≠ 0 in the product-formula methods: binomial sum if True, order recurrence if False
        self.separated = np.abs(K - Q) >= SEPARATION * larger

    # -----------------------------------------------------------------------
    # Step 1b: (a) Gauss-Legendre in x
    # -----------------------------------------------------------------------

    def _setup_gl(self):
        """Nodes, weights and the tables j_l(k x_m), j_l(q x_m) for the low block."""
        self.gl_rows = np.flatnonzero(self.k <= self.k_gl)
        self.gl_cols = np.flatnonzero(self.q <= self.k_gl)
        self.gl_active = len(self.gl_rows) > 0 and len(self.gl_cols) > 0
        if not self.gl_active:
            return
        ks, qs = self.k[self.gl_rows], self.q[self.gl_cols]
        self.gl_nodes, self.gl_weights = glt.gauss_legendre_panels(*self._gl_rule(ks.max() + qs.max()))

        # table[l, i, m] = j_l(k_i x_m), orders up to lmax + max_shift on both sides
        self.gl_k_table = spherical_jn_miller(self.top_order, np.outer(ks, self.gl_nodes))
        self.gl_q_table = spherical_jn_miller(self.top_order, np.outer(qs, self.gl_nodes))

    def _compute_gl(self, weights, requests, outputs):
        if not self.gl_active:
            return
        block = np.ix_(self.gl_rows, self.gl_cols)
        sampled = {name: self.gl_weights * weights[name](self.gl_nodes) for name in {r[0] for r in requests}}
        for (name, u, N), out in zip(requests, outputs):
            first = max(0, -N)                                   # lowest l with l + N >= 0
            weighted = self.gl_k_table[first:self.lmax + 1] * (sampled[name] * self.gl_nodes**float(u))  # (l, k, x)
            other = self.gl_q_table[first + N:self.lmax + 1 + N].transpose(0, 2, 1)                      # (l, x, q)
            table = np.full((len(self.gl_rows), len(self.gl_cols), self.lmax + 1), np.nan)
            table[:, :, first:] = np.matmul(weighted, other).transpose(1, 2, 0)
            out[block] = table

    # -----------------------------------------------------------------------
    # Step 1c: (b) product formula + Chebyshev-Legendre transform
    # -----------------------------------------------------------------------

    def _setup_chebyshev(self):
        """Group the pairs by Chebyshev grid size (and by close / separated); one transform per size."""
        rows, cols = np.nonzero(self.method == CHEBYSHEV)
        smaller = np.minimum(self.k[rows], self.q[cols])
        separated = self.separated[rows, cols]

        # recommended_n_points depends on the pair only through min(k, q)
        points_for = {m: bpk.recommended_n_points(m, m, self.b, self.top_order) for m in np.unique(smaller)}
        n_points = np.array([points_for[m] for m in smaller], dtype=int)

        self.cheb_groups = []
        for M in np.unique(n_points):
            make = DenseChebyshevLegendreTransform if M <= self.dense_max_points else ChebyshevLegendreTransform
            transform = make(int(M), kind=2)
            theta = np.pi * np.arange(M) / (M - 1)                       # μ = cos θ, from +1 to -1
            for flag in (False, True):
                members = (n_points == M) & (separated == flag)
                if members.any():
                    self.cheb_groups.append({
                        "rows": rows[members], "cols": cols[members], "separated": flag,
                        "transform": transform,
                        "one_minus_mu": 2.0 * np.sin(0.5 * theta)**2,    # 1 - μ without cancellation
                    })

    def _compute_chebyshev(self, table, requests, outputs, max_values=2_000_000):
        for group in self.cheb_groups:
            plan = _Plan(requests, group["separated"], self.lmax)
            kernel_rows = table.select(plan.kernels)
            M = group["transform"].n_points
            chunk = max(1, max_values // (M * len(plan.kernels)))
            for start in range(0, len(group["rows"]), chunk):
                rows = group["rows"][start:start + chunk]
                cols = group["cols"][start:start + chunk]
                k, q = self.k[rows], self.q[cols]
                # F_j on the Chebyshev mesh of each pair; κ² = (k - q)² + 2kq(1 - μ)
                if HAVE_NUMBA:
                    values = _chebyshev_kernels_numba(k, q, group["one_minus_mu"], table.values, kernel_rows,
                                                      1.0 / table.step, table.pad, table.barycentric)
                else:
                    values = table(np.sqrt(((k - q)**2)[:, None] + 2.0 * (k * q)[:, None] * group["one_minus_mu"]),
                                   kernel_rows)
                H = np.stack([0.5 * group["transform"](v)[:, :plan.n_orders] for v in values])
                self._store(plan, H, k, q, rows, cols, outputs)

    # -----------------------------------------------------------------------
    # Step 1d: (c) endpoint method
    # -----------------------------------------------------------------------

    def _endpoint_geometry(self, k, q):
        """
        Where the two windows sit for each pair (arrays broadcast over k, q).

        Write D = |k - q|, Σ = k + q; the Legendre integral runs over κ ∈ [D, Σ].
        h(κ) = sqrt((κ² - D²)(Σ² - κ²)) / (2κ) is the height of the (k, q, κ)
        triangle above the side κ. F(κ) oscillates at rates x ∈ [a, b] and
        P_l(μ(κ)) at rate (l + 1/2) / h, so where h >= 4 L / a (L = highest
        order + 1/2) the two cannot resonate and a smooth window removes the
        region. h = target has two roots κ1 < κ3 (a quadratic in κ²):

            near window: 1 on [D, κ1],  erfc roll-off over the next 17 σ
            far  window: 1 on [κ3, Σ],  erfc roll-on  over the previous 17 σ
        """
        D, S = np.abs(k - q), k + q
        target = self.HEIGHT_FACTOR * (self.top_order + 0.5) / self.a
        sigma = self.SIGMA_TIMES_A / self.a
        ramp = 2 * self.HALF_WIDTH * sigma

        B = D**2 + S**2 - 4 * target**2
        disc = B**2 - 4 * D**2 * S**2
        ok = (B > 0) & (disc > 0)
        root = np.sqrt(np.where(ok, disc, 0.0))
        u_large = 0.5 * (B + root)
        with np.errstate(divide="ignore", invalid="ignore"):
            u_small = np.where(ok, D**2 * S**2 / u_large, 0.0)                 # stable small root
        kappa1, kappa3 = np.sqrt(u_small), np.sqrt(np.where(ok, u_large, 0.0))

        near_hi, far_lo = kappa1 + ramp, kappa3 - ramp
        return {"D": D, "S": S, "sigma": sigma, "kappa1": kappa1, "kappa3": kappa3,
                "near_hi": near_hi, "far_lo": far_lo, "fits": ok & (near_hi < far_lo)}

    def _setup_endpoint(self):
        """
        Geometry of every endpoint pair, in two lists (close / separated), each
        sorted so that pairs needing a similar number of nodes are processed together.
        """
        self.endpoint_groups = []
        L = self.top_order + 0.5

        def angle(one_minus_cos):                                   # θ from 1 - cos θ
            return 2.0 * np.arcsin(np.sqrt(np.clip(0.5 * one_minus_cos, 0.0, 1.0)))

        for flag in (False, True):
            rows, cols = np.nonzero((self.method == ENDPOINT) & (self.separated == flag))
            if len(rows) == 0:
                continue
            k, q = self.k[rows], self.q[cols]
            geo = self._endpoint_geometry(k, q)
            # Phase to resolve on each piece: F (rate <= b) plus P_l (phase L θ).
            theta_near = angle((geo["near_hi"]**2 - geo["D"]**2) / (2 * k * q))
            theta_far = angle((geo["S"]**2 - geo["far_lo"]**2) / (2 * k * q))
            phase_near = self.b * (geo["near_hi"] - geo["D"]) + L * theta_near
            phase_far = self.b * (geo["S"] - geo["far_lo"]) + L * theta_far
            order = np.argsort(phase_far, kind="stable")
            self.endpoint_groups.append({"rows": rows[order], "cols": cols[order], "separated": flag,
                                         "phase_near": phase_near[order], "phase_far": phase_far[order]})

    def _compute_endpoint(self, table, requests, outputs, chunk=512):
        for group in self.endpoint_groups:
            plan = _Plan(requests, group["separated"], self.lmax)
            kernel_rows = table.select(plan.kernels)
            for start in range(0, len(group["rows"]), chunk):
                stop = start + chunk
                rows, cols = group["rows"][start:stop], group["cols"][start:stop]
                k, q = self.k[rows], self.q[cols]
                # node counts from the largest phase in the chunk (pairs are sorted by phase)
                t_near, w_near = _gauss_legendre(glt.nodes_for_phase(group["phase_near"][start:stop].max(),
                                                                      margin=self.endpoint_margin))
                t_far, w_far = _gauss_legendre(glt.nodes_for_phase(group["phase_far"][start:stop].max(),
                                                                    margin=self.endpoint_margin))
                geo = self._endpoint_geometry(k, q)
                reach = self.HALF_WIDTH * geo["sigma"]
                arguments = (k, q, geo["D"], geo["near_hi"], geo["kappa1"] + reach,
                             geo["far_lo"], geo["S"], geo["kappa3"] - reach, geo["sigma"],
                             t_near, w_near, t_far, w_far, plan.n_orders)
                if HAVE_NUMBA:
                    H = _endpoint_sums_numba(*arguments, table.values, kernel_rows,
                                             1.0 / table.step, table.pad, table.barycentric)
                else:
                    H = _endpoint_sums_numpy(*arguments, table, kernel_rows)
                self._store(plan, H, k, q, rows, cols, outputs)

    def _store(self, plan, H, k, q, rows, cols, outputs):
        """Combine the Legendre integrals into the requested tables and zero the negligible entries."""
        l = np.arange(self.lmax + 1)
        for (name, u, N), out, table in zip(plan.requests, outputs, plan.tables(H, k, q)):
            with np.errstate(invalid="ignore"):
                negligible = (negligible_bessel(l, (k * self.b)[:, None])
                              | negligible_bessel(np.maximum(l + N, 0), (q * self.b)[:, None]))
            table[negligible & ~np.isnan(table)] = 0.0
            out[rows, cols] = table

    # -----------------------------------------------------------------------
    # Step 2: the tables
    # -----------------------------------------------------------------------

    def compute_tables(self, weights, requests):
        """
        tables[(name, u, N)][i, j, l] = ∫ S_name(x) x^u j_l(k_i x) j_{l+N}(q_j x) dx.

        weights  : {name: bpk.PiecewisePolynomial}, all on the edges the solver was built with.
        requests : iterable of (name, u, N); N may be negative.
        Returns {(name, u, N): array (Nk, Nq, lmax + 1)}, NaN where l + N < 0.
        """
        requests = list(dict.fromkeys((name, int(u), int(N)) for name, u, N in requests))
        unknown = {name for name, u, N in requests} - set(weights)
        if unknown:
            raise KeyError(f"no weight function named {sorted(unknown)}")
        largest = max(abs(N) for name, u, N in requests)
        if largest > self.max_shift:
            raise ValueError(f"|N| up to {largest} requested, but the solver was built with max_shift={self.max_shift}")
        for name in {name for name, u, N in requests}:
            if not np.array_equal(weights[name].edges, self.edges):
                raise ValueError(f"weight '{name}' is not on the edges this solver was built with")

        outputs = [np.empty((len(self.k), len(self.q), self.lmax + 1)) for _ in requests]
        self._compute_gl(weights, requests, outputs)

        groups = self.cheb_groups + self.endpoint_groups
        if groups:                                                  # one kernel table for both methods
            kernels = sorted({kernel for flag in {group["separated"] for group in groups}
                              for kernel in _Plan(requests, flag, self.lmax).kernels})
            table = KernelTable(weights, kernels, self.k.max() + self.q.max())
            self._compute_chebyshev(table, requests, outputs)
            self._compute_endpoint(table, requests, outputs)
        return dict(zip(requests, outputs))

    def tables_function(self, ks, qs, weights, requests):
        """The same as compute_tables with the signature cosmo_model expects (`tables_function=`)."""
        if not (np.array_equal(np.asarray(ks, dtype=float), self.k)
                and np.array_equal(np.asarray(qs, dtype=float), self.q)):
            raise ValueError("ks / qs differ from the grid this solver was built for")
        return self.compute_tables(weights, requests)

    def __call__(self, n, N=0):
        """
        Monomial weight: I[i, j, l] = ∫_a^b x^n j_l(k_i x) j_{l+N}(q_j x) dx, shape (Nk, Nq, lmax + 1).

        n and N are integers, or sequences: solver([0, 2], N=[0, 2]) returns the
        list [table(n=0, N=0), table(n=2, N=2)]; a scalar is paired with every
        entry of the other, e.g. solver([0, 1, 2]) or solver(2, N=[-2, 0, 2]).
        """
        if len(self.edges) != 2:
            raise ValueError("the monomial interface needs a solver built with a, b (no inner edges)")
        scalar = np.ndim(n) == 0 and np.ndim(N) == 0
        powers, shifts = np.broadcast_arrays(np.atleast_1d(n), np.atleast_1d(N))
        requests = [(UNIT_WEIGHT, int(p), int(s)) for p, s in zip(powers, shifts)]
        unit = bpk.PiecewisePolynomial(self.edges, np.ones((1, 1)))
        tables = self.compute_tables({UNIT_WEIGHT: unit}, requests)
        results = [tables[request] for request in requests]
        return results[0] if scalar else results

    def describe(self):
        """Print how the grid was split."""
        total = self.method.size
        print(f"grid {len(self.k)} x {len(self.q)}, lmax = {self.lmax}, max_shift = {self.max_shift}, "
              f"[a, b] = [{self.a:g}, {self.b:g}], {len(self.edges) - 1} sub-interval(s)")
        print(f"  k_gl = {self.k_gl:.4g}, k_endpoint = {self.k_endpoint:.4g}, "
              f"numba: {'yes' if HAVE_NUMBA else 'no (NumPy fallbacks)'}")
        for code, name in METHOD_NAMES.items():
            selected = self.method == code
            count = int(selected.sum())
            extra = ""
            if code == GL and self.gl_active:
                extra = f"  ({len(self.gl_nodes)} x-nodes)"
            if code == CHEBYSHEV and self.cheb_groups:
                sizes = [g["transform"].n_points for g in self.cheb_groups]
                extra = f"  (Chebyshev points: {min(sizes)} ... {max(sizes)})"
            if code == ENDPOINT and count:
                extra = (f"  (phase per window up to {max(g['phase_near'].max() for g in self.endpoint_groups):.0f} / "
                         f"{max(g['phase_far'].max() for g in self.endpoint_groups):.0f} rad)")
            if code != GL and count:
                extra += f"; for N ≠ 0: {int((selected & ~self.separated).sum())} close pairs by recurrence"
            print(f"  {name:10s}: {count:8d} pairs ({100 * count / total:5.1f} %){extra}")


def bessel_product_integrals(n, k, q, lmax, a, b, N=0, **options):
    """
    One-shot monomial version: I[i, j, l] = ∫_a^b x^n j_l(k_i x) j_{l+N}(q_j x) dx,
    shape (Nk, Nq, lmax + 1) (a list of such arrays if n or N is a sequence).
    """
    options.setdefault("max_shift", int(np.max(np.abs(N))))
    return BesselProductSolver(k, q, lmax, a, b, **options)(n, N)


# ===========================================================================
# Self-test:  python fast_bessel_products.py
# ===========================================================================

def _reference(weight, u, N, l, k, q):
    """
    Slow check: composite Gauss-Legendre on every sub-interval, resolving every
    oscillation. Returns the integral and the size of the pair,
    ∫ |S| x^u |j_0(kx) j_0(qx)| dx, relative to which errors are quoted.
    """
    panels = glt.default_panel_edges(weight.edges[0], weight.edges[-1], k + q, phase_per_panel=30.0,
                                     breakpoints=weight.edges)
    x, w = glt.gauss_legendre_panels(panels, 40)
    w = w * weight(x) * x**float(u)
    value = np.sum(w * spherical_jn(l, k * x) * spherical_jn(l + N, q * x))
    size = np.sum(np.abs(w * spherical_jn(0, k * x) * spherical_jn(0, q * x)))
    return value, size


if __name__ == "__main__":
    import time

    lmax = 100
    edges = np.linspace(1000.0, 2000.0, 41)                       # 40 cubic sub-intervals
    weights = {"bump": bpk.PiecewisePolynomial.fit(lambda x: np.exp(-0.5 * ((x - 1450.0) / 220.0)**2), edges, 3),
               "tilt": bpk.PiecewisePolynomial.fit(lambda x: 1.0 + 0.3 * np.sin(x / 150.0), edges, 3)}
    k = np.geomspace(0.005, 20.0, 30)
    q = np.geomspace(0.005, 20.0, 31)
    requests = [("bump", 2, 0), ("tilt", 2, 0), ("bump", 2, 1), ("tilt", 2, 2), ("bump", 1, -2),
                ("tilt", 2, 4), ("bump", 2, -5), ("tilt", 2, 6)]

    t0 = time.perf_counter()
    solver = BesselProductSolver(k, q, lmax, edges=edges, max_shift=6)
    t1 = time.perf_counter()
    solver.describe()
    print(f"precomputation: {t1 - t0:.2f} s")

    t0 = time.perf_counter()
    tables = solver.compute_tables(weights, requests)
    print(f"{len(requests)} tables in one call: {time.perf_counter() - t0:.2f} s")

    rng = np.random.default_rng(0)
    print("worst |error| / size of the pair on 60 random entries (half of them with k ≈ q):")
    for name, u, N in requests:
        worst = dict.fromkeys(METHOD_NAMES.values(), 0.0)
        for trial in range(60):
            i = rng.integers(len(k))
            j = int(np.clip(i + rng.integers(-1, 2), 0, len(q) - 1)) if trial % 2 else rng.integers(len(q))
            l = rng.integers(max(0, -N), lmax + 1)
            exact, size = _reference(weights[name], u, N, l, k[i], q[j])
            method = METHOD_NAMES[solver.method[i, j]]
            worst[method] = max(worst[method], abs(tables[(name, u, N)][i, j, l] - exact) / size)
        print(f"  {name}, u = {u}, N = {N:2d}:  " + ",  ".join(f"{m} {err:.1e}" for m, err in worst.items()))
