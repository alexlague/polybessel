"""
gaussian_power_kernels.py
=========================

Closed forms for the inner function of the product-formula path
(bessel_product_kernels, Step 2) when the weight is a power law times a Gaussian,

    S(x) = A x^p exp(-(x - x0)² / (2σ²)),        α = 1/(2σ²),

    F(κ) = κ^{-Q} ∫ S(x) x^u j_Q(κx) dx = A κ^{-Q} ∫ x^P e^{-α(x-x0)²} j_Q(κx) dx,   P = p + u.

The integral is taken over the whole real line. That equals the integral over
[a, b] up to ~exp(-α d²), d = min(x0 - a, b - x0) (`truncation_error`), so the
Gaussian must sit well inside [a, b] (d ≳ 8.5σ for 1e-16). The integrand
x^P j_Q(κx) is regular at x = 0 for P >= -Q, so nothing special happens there.

Everything is computed in units of x0 (y = x/x0, t = κ x0, ã = α x0²), which
removes all overflow; the result is rescaled by x0^{P+Q+1} at the end.

Three forms, all built from the Gaussian-Fourier moments
------------------------------------------------------------------
    B_p(ω) = ∫ x^p e^{-α(x-x0)²} e^{iωx} dx = √(π/α) e^{iωx0 - ω²/4α} m_p(c),
    c = x0 + iω/(2α),   m_p(c) = E[(c + Z)^p],  Z ~ N(0, 1/(2α)),
    m_{p+1} = c m_p + p/(2α) m_{p-1},  m_0 = 1, m_1 = c.

1. Rayleigh form (P >= Q + 1, t above the switch point). With the exact finite
   expansion j_Q(z) = Σ_{m=0}^{Q} β_{Q,m} z^{-(m+1)} Im[e^{i(z - (Q-m)π/2)}],
   β_{Q,m} = (Q+m)! / (2^m m! (Q-m)!),

       F = Σ_m β_{Q,m} κ^{-(Q+m+1)} Im[ (-i)^{Q-m} B_{P-m-1}(κ) ].

   Elementary (exp, sin, cos and a short recurrence). It needs P - m - 1 >= 0
   for every m <= Q, hence P >= Q + 1. The terms grow like κ^{-(2Q+1)} and cancel
   at small κ, so:

2. Small-κ series (P >= Q + 1, t below the switch point),

       F = Σ_k (-1)^k κ^{2k} / (2^k k! (2Q+2k+1)!!) · M_{P+Q+2k},   M_p = B_p(0).

3. Uniform form (any P >= -Q, any κ; used for P <= Q), from Poisson's integral
   j_Q(z)/z^Q = 1/(2^{Q+1} Q!) ∫_{-1}^{1} (1-s²)^Q e^{izs} ds:

       F = 1/(2^{Q+1} Q!) ∫_{-1}^{1} (1-s²)^Q Re B_{P+Q}(κs) ds,

   by Gauss-Legendre in s. The factor e^{-κ²s²/4α} confines the integrand to
   |s| <= s_max = min(1, √(160α)/κ) (beyond it the integrand is < e^{-40}), so
   the number of nodes stays bounded (~x0/σ) for every κ. Its accuracy is
   absolute, relative to F(0), which matches what the Legendre transform keeps.

Reuse across many weights: F(κ) = A x0^{P+Q+1} F̃(κ x0; P, Q, x0/σ), and F̃ is
small (it oscillates like e^{it} and dies beyond t ≈ 12.6 √ã), so it can be
tabulated once per (P, Q, x0/σ) and interpolated (`KernelTables`). Every
Gaussian with the same shape shares the table, whatever its centre or amplitude.

Why not Faddeeva for P <= Q: the Rayleigh form then needs B_p for negative p.
B_{-1} is a Faddeeva function (F_{0,0} below), but the recurrence
B_{-r} = 2α/(r-1) · [c B_{1-r} - B_{2-r}] subtracts two nearly equal terms and
loses about (x0/σ)² per step, i.e. ~1e12 by Q - P ~ 8 for x0/σ = 6. The
uniform form avoids that. F_{0,0} is kept as an independent check.
"""

from functools import lru_cache
from math import factorial, pi, prod, sqrt

import numpy as np
from scipy.special import wofz


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def double_factorial_odd(n):
    """n!! for odd n >= -1 (as a float)."""
    return float(prod(range(n, 0, -2))) if n > 0 else 1.0


def beta_coefficient(Q, m):
    """β_{Q,m} = (Q+m)! / (2^m m! (Q-m)!), coefficients of the finite expansion of j_Q."""
    return factorial(Q + m) / (2**m * factorial(m) * factorial(Q - m))


def default_switch_point(Q):
    """Same rule as bessel_product_kernels: t_s = clip(Q + 1, 1.5, 8), with t = κ x0."""
    return float(np.clip(Q + 1, 1.5, 8.0))


def gaussian_moments(c, p_max, variance):
    """
    [m_0(c), ..., m_{p_max}(c)] with m_p(c) = E[(c + Z)^p], Z ~ N(0, variance),
    by the recurrence m_{p+1} = c m_p + p · variance · m_{p-1}. c may be an array.
    """
    c = np.asarray(c)
    moments = [np.ones_like(c), c]
    for p in range(1, p_max):
        moments.append(c * moments[p] + p * variance * moments[p - 1])
    return moments[:p_max + 1]


@lru_cache(maxsize=None)
def _legendre_rule(n):
    return np.polynomial.legendre.leggauss(n)


# ---------------------------------------------------------------------------
# The three forms, in units of x0 (t = κ x0, ã = α x0²)
# ---------------------------------------------------------------------------

def _fourier_moment_envelope(t, a_scaled):
    """√(π/ã) e^{it - t²/4ã}: the factor in front of m_p(c) in B_p."""
    return sqrt(pi / a_scaled) * np.exp(1j * t - t**2 / (4 * a_scaled))


def rayleigh_form(t, P, Q, a_scaled):
    """Form 1 (needs P >= Q + 1). t > 0, array."""
    variance = 1 / (2 * a_scaled)
    c = 1 + 1j * t * variance
    m = gaussian_moments(c, P - 1, variance)
    envelope = _fourier_moment_envelope(t, a_scaled)
    phase = [1, -1j, -1, 1j]                         # (-i)^n for n mod 4
    total = np.zeros_like(t, dtype=float)
    for k in range(Q + 1):
        B = envelope * m[P - k - 1]
        total += beta_coefficient(Q, k) * t**(-(Q + k + 1)) * np.imag(phase[(Q - k) % 4] * B)
    return total


@lru_cache(maxsize=None)
def series_coefficients(P, Q, a_scaled, t_max, tol=1e-18):
    """
    Coefficients of form 2 in powers of t²:
    (-1)^k √(π/ã) m_{P+Q+2k}(1) / (2^k k! (2Q+2k+1)!!), truncated where the
    term at t = t_max drops below tol times the first one.
    """
    variance = 1 / (2 * a_scaled)
    # m_p(1) for p = P+Q, P+Q+2, ...: advance m_{p+1} = m_p + p · variance · m_{p-1}
    # two steps per term, only as far as the series is used.
    p = P + Q
    m = gaussian_moments(1.0, p, variance)
    m_prev, m_cur = (float(m[-2]) if p >= 1 else 0.0), float(m[-1])
    coeffs = []
    for k in range(400):
        c_k = (-1)**k * sqrt(pi / a_scaled) * m_cur \
              / (2**k * factorial(k) * double_factorial_odd(2 * Q + 2 * k + 1))
        coeffs.append(c_k)
        if k > 2 and abs(c_k) * t_max**(2 * k) < tol * abs(coeffs[0]):
            break
        for _ in range(2):
            m_prev, m_cur = m_cur, m_cur + p * variance * m_prev
            p += 1
    return tuple(coeffs)


def series_form(t, P, Q, a_scaled, t_max):
    """Form 2, by Horner in t²."""
    t2 = np.asarray(t, dtype=float)**2
    total = np.zeros_like(t2)
    for c_k in reversed(series_coefficients(P, Q, a_scaled, float(t_max))):
        total = total * t2 + c_k
    return total


def uniform_form(t, P, Q, a_scaled, chunk=2048):
    """Form 3 (any P >= -Q, any t >= 0), Gauss-Legendre in s on |s| <= s_max(t)."""
    t = np.asarray(t, dtype=float)
    variance = 1 / (2 * a_scaled)
    s_max = np.minimum(1.0, np.sqrt(160 * a_scaled) / np.maximum(t, 1e-300))
    # nodes: the phase t s spans 2 t s_max <= 2√(160 ã) radians; the polynomial
    # part (1-s²)^Q m_{P+Q}(c(s)) has degree 3Q + P. The margin of 20 was set by
    # the self-test at x0/σ = 6, κσ = 8.5 (10 fewer nodes gave 1e-10).
    phase = float(np.max(2 * t * s_max, initial=0.0))
    n = int(np.ceil(phase / 4 + 4.2 * np.cbrt(phase))) + 20 + (3 * Q + P) // 2
    u, w = _legendre_rule(max(n, 16))
    prefactor = 1 / (2**(Q + 1) * factorial(Q))

    out = np.empty_like(t)
    for start in range(0, t.size, chunk):
        tt = t.ravel()[start:start + chunk, None]
        sm = s_max.ravel()[start:start + chunk, None]
        s, ws = sm * u, sm * w
        omega = tt * s                                   # κ s in units of 1/x0
        c = 1 + 1j * omega * variance
        B = _fourier_moment_envelope(omega, a_scaled) * gaussian_moments(c, P + Q, variance)[-1]
        out.ravel()[start:start + chunk] = prefactor * np.sum(ws * (1 - s**2)**Q * B.real, axis=1)
    return out


# ---------------------------------------------------------------------------
# F̃(t; P, Q, ã): exact, and tabulated for reuse
# ---------------------------------------------------------------------------
#
# In units of x0, F(κ) = A x0^{P+Q+1} F̃(κ x0; P, Q, ã) with ã = α x0² = x0²/(2σ²).
# F̃ depends only on (P, Q, x0/σ): every Gaussian with the same shape shares it,
# whatever its centre or amplitude. It oscillates like e^{it} under the envelope
# e^{-t²/4ã}, so beyond t_max = √(160 ã) (envelope e^{-40}) it is set to 0. What
# that drops for P <= Q is the term π e^{-ã}/t, the value of the Gaussian at
# x = 0, which is already below truncation_error(a, b) for any a >= 0.

def scaled_kernel(t, P, Q, a_scaled, switch_point=None):
    """F̃(t; P, Q, ã), exact: series/Rayleigh for P >= Q + 1, uniform form otherwise."""
    t = np.asarray(t, dtype=float)
    if P >= Q + 1:
        t_s = default_switch_point(Q) if switch_point is None else switch_point
        low = t < t_s
        F = np.empty_like(t)
        F[low] = series_form(t[low], P, Q, a_scaled, t_s)
        F[~low] = rayleigh_form(t[~low], P, Q, a_scaled)
        return F
    return uniform_form(t, P, Q, a_scaled)


class ScaledKernelTable:
    """
    F̃(t; P, Q, ã) on [0, t_max] as piecewise Chebyshev interpolants: panels of
    width `panel_width` in t, `degree` + 1 Chebyshev points each, values from
    scaled_kernel. Evaluation is a Clenshaw sum, about `degree` multiply-adds per point.
    """

    def __init__(self, P, Q, a_scaled, panel_width=2.0, degree=16):
        self.P, self.Q, self.a_scaled = P, Q, a_scaled
        self.t_max = sqrt(160 * a_scaled)
        self.panel_width, self.degree = panel_width, degree
        n_panels = int(np.ceil(self.t_max / panel_width))

        j = np.arange(degree + 1)
        x = np.cos(pi * (j + 0.5) / (degree + 1))                    # Chebyshev points (1st kind)
        lo = panel_width * np.arange(n_panels)[:, None]
        values = scaled_kernel((lo + 0.5 * panel_width * (x + 1)).ravel(), P, Q, a_scaled)
        values = values.reshape(n_panels, degree + 1)
        # Chebyshev coefficients by the discrete cosine sum (c_0 halved)
        basis = np.cos(pi * np.outer(j, j + 0.5) / (degree + 1))      # [k, j]
        self.coeffs = 2 / (degree + 1) * values @ basis.T
        self.coeffs[:, 0] /= 2

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t)
        inside = t < self.t_max
        ti = t[inside]
        panel = np.minimum((ti / self.panel_width).astype(int), len(self.coeffs) - 1)
        x = 2 * (ti - panel * self.panel_width) / self.panel_width - 1
        c = self.coeffs
        b1 = np.zeros_like(x)
        b2 = np.zeros_like(x)
        for k in range(self.degree, 0, -1):
            b1, b2 = 2 * x * b1 - b2 + c[panel, k], b1
        out[inside] = x * b1 - b2 + c[panel, 0]
        return out


class KernelTables:
    """
    Cache of ScaledKernelTable objects keyed by (P, Q, ã), built on first use.
    Pass one instance to GaussianPower.kernel(..., tables=...) for all weights on
    a grid: weights with the same x0/σ then share their tables.
    ã is matched to 14 significant digits, so ratios that agree up to rounding share.
    """

    def __init__(self, panel_width=2.0, degree=16):
        self.panel_width, self.degree = panel_width, degree
        self._tables = {}

    def get(self, P, Q, a_scaled):
        key = (P, Q, float(f"{a_scaled:.14g}"))
        if key not in self._tables:
            self._tables[key] = ScaledKernelTable(P, Q, a_scaled, self.panel_width, self.degree)
        return self._tables[key]

    def __len__(self):
        return len(self._tables)


# ---------------------------------------------------------------------------
# The weight
# ---------------------------------------------------------------------------

class GaussianPower:
    """
    S(x) = amplitude · x^power · exp(-(x - mean)² / (2 sigma²)).

    Callable (so it also works as a Gauss-Legendre weight); `kernel` gives the
    product-formula inner function F(κ) for x^u j_Q, i.e. what
    bessel_product_kernels.piecewise_kernels returns for a piecewise polynomial.
    """

    def __init__(self, mean, sigma, power=0, amplitude=1.0):
        if mean <= 0 or sigma <= 0:
            raise ValueError("need mean > 0 and sigma > 0")
        self.mean, self.sigma = float(mean), float(sigma)
        self.power, self.amplitude = int(power), float(amplitude)
        self.alpha = 1 / (2 * self.sigma**2)

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        return self.amplitude * x**self.power * np.exp(-self.alpha * (x - self.mean)**2)

    def truncation_error(self, a, b):
        """Size of the Gaussian tail outside [a, b] relative to its peak: exp(-α d²)."""
        d = min(self.mean - a, b - self.mean)
        return float(np.exp(-self.alpha * d**2)) if d > 0 else 1.0

    def kernel(self, kappa, u, Q, switch_point=None, tables=None):
        """
        F(κ) = κ^{-Q} ∫ S(x) x^u j_Q(κx) dx over the real line, for κ >= 0 (array).
        tables : a KernelTables cache; if given, F is interpolated from the shared
                 table of F̃(t; P, Q, ã) (built on first use) instead of computed exactly.
        """
        kappa = np.asarray(kappa, dtype=float)
        P = self.power + u
        if P < -Q:
            raise ValueError("need power + u >= -Q (the integrand is singular at x = 0 otherwise)")
        x0 = self.mean
        t = kappa * x0
        a_scaled = self.alpha * x0**2
        if tables is None:
            F = scaled_kernel(t, P, Q, a_scaled, switch_point)
        else:
            F = tables.get(P, Q, a_scaled)(t)
        return self.amplitude * x0**(P + Q + 1) * F


def faddeeva_F00(kappa, mean, sigma):
    """
    Independent closed form for P = Q = 0 (amplitude 1):
    F_{0,0} = (π/κ) [e^{-αx0²} - Re(e^{iκx0 - κ²/4α} w(√α c))],  c = x0 + iκ/(2α).
    """
    kappa = np.asarray(kappa, dtype=float)
    alpha = 1 / (2 * sigma**2)
    c = mean + 1j * kappa / (2 * alpha)
    inner = np.exp(1j * kappa * mean - kappa**2 / (4 * alpha)) * wofz(np.sqrt(alpha) * c)
    return (pi / kappa) * (np.exp(-alpha * mean**2) - inner.real)


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def reference_kernel(kappa, P, Q, mean, sigma, nodes_per_sigma=60):
    """Brute-force check: Gauss-Legendre in x over mean ± 14σ (the whole real line in practice)."""
    from scipy.special import spherical_jn
    alpha = 1 / (2 * sigma**2)
    lo, hi = mean - 14 * sigma, mean + 14 * sigma
    phase = kappa * (hi - lo)
    n_panels = int(np.ceil(max(phase / 40, 28 * nodes_per_sigma / 60)))
    edges = np.linspace(lo, hi, n_panels + 1)
    t, w = _legendre_rule(48)
    x = (0.5 * (edges[1:] - edges[:-1])[:, None] * t + 0.5 * (edges[1:] + edges[:-1])[:, None]).ravel()
    wx = (0.5 * (edges[1:] - edges[:-1])[:, None] * w).ravel()
    integrand = x**P * np.exp(-alpha * (x - mean)**2) * spherical_jn(Q, kappa * x)
    return kappa**(-Q) * np.sum(wx * integrand)


def _test_against_quadrature(mean, sigma, kappas):
    worst = 0.0
    for Q in range(0, 7):
        for P in range(0, 11):
            S = GaussianPower(mean, sigma, power=P)
            F = S.kernel(kappas, 0, Q)
            ref = np.array([reference_kernel(k, P, Q, mean, sigma) for k in kappas])
            scale = abs(S.kernel(np.array([0.0]), 0, Q)[0]) if P < Q + 1 else np.max(np.abs(ref))
            worst = max(worst, np.max(np.abs(F - ref)) / scale)
    return worst


def _test_faddeeva(mean, sigma, kappas):
    S = GaussianPower(mean, sigma)
    F = S.kernel(kappas, 0, 0)
    ref = faddeeva_F00(kappas, mean, sigma)
    return np.max(np.abs(F - ref)) / abs(S.kernel(np.array([0.0]), 0, 0)[0])


def _test_tables(mean, sigma, n_points=20000):
    """Interpolated vs exact F̃ for t < t_max (beyond it the table returns 0 by design)."""
    rng = np.random.default_rng(0)
    tables = KernelTables()
    a_scaled = mean**2 / (2 * sigma**2)
    kappa = rng.uniform(0, sqrt(160 * a_scaled) / mean, n_points)
    worst = 0.0
    for Q in range(0, 7):
        for P in range(0, 9):
            S = GaussianPower(mean, sigma, power=P)
            exact = S.kernel(kappa, 0, Q)
            worst = max(worst, np.max(np.abs(S.kernel(kappa, 0, Q, tables=tables) - exact)) / np.max(np.abs(exact)))
    return worst


def _test_branch_continuity(mean, sigma):
    """Series and Rayleigh forms agree across the switch point."""
    worst = 0.0
    for Q in range(0, 7):
        for P in range(Q + 1, Q + 6):
            S = GaussianPower(mean, sigma, power=P)
            t_s = default_switch_point(Q)
            k = np.array([t_s / mean])
            a_scaled = S.alpha * mean**2
            ser = series_form(k * mean, P, Q, a_scaled, t_s)
            ray = rayleigh_form(k * mean, P, Q, a_scaled)
            uni = uniform_form(k * mean, P, Q, a_scaled)
            worst = max(worst, abs(ser[0] - ray[0]) / abs(uni[0]), abs(ser[0] - uni[0]) / abs(uni[0]))
    return worst


if __name__ == "__main__":
    import time
    for mean, sigma in [(1500.0, 250.0), (2000.0, 100.0)]:
        kappas = np.concatenate([[1e-5, 1e-4, 1e-3], np.linspace(0.002, 8.5 / sigma, 25)])
        print(f"x0 = {mean}, σ = {sigma}:")
        print(f"  all forms vs brute-force quadrature (P = 0..10, Q = 0..6), worst |ΔF| / scale: "
              f"{_test_against_quadrature(mean, sigma, kappas):.1e}")
        print(f"  uniform form vs Faddeeva F_00: {_test_faddeeva(mean, sigma, kappas):.1e}")
        print(f"  series vs Rayleigh vs uniform at the switch point: {_test_branch_continuity(mean, sigma):.1e}")
        print(f"  tabulated vs exact F (t < t_max): {_test_tables(mean, sigma):.1e}")

    S = GaussianPower(1500.0, 250.0, power=2)
    kap = np.random.default_rng(1).uniform(0, 0.03, 1_000_000)
    S.kernel(kap[:1000], 2, 0)                        # warm-up (caches, first numpy calls)
    for u, Q in [(2, 0), (2, 2), (2, 6)]:
        start = time.perf_counter()
        S.kernel(kap, u, Q)
        form = "series/Rayleigh" if S.power + u >= Q + 1 else "uniform"
        exact_time = time.perf_counter() - start
        tables = KernelTables()
        start = time.perf_counter()
        S.kernel(kap, u, Q, tables=tables)
        print(f"timing, 1e6 κ values, P = {S.power + u}, Q = {Q} ({form}): exact {exact_time:.2f} s, "
              f"tabulated {time.perf_counter() - start:.2f} s (including the table build)")
