"""
mesh_interpolation.py
=====================

Interpolate a tabulated inner function F(κ) onto the product-formula mesh

    κ(k_i, q_j, μ_m) = sqrt(k_i² + q_j² - 2 k_i q_j μ_m),      shape (n_k, n_q, M),

which is what the Legendre transform takes (μ_m: the transform's Chebyshev
points, ordered +1 ... -1, e.g. bessel_product_kernels.chebyshev_points).

κ is formed as κ² = (k - q)² + 2kq (1 - μ), with 1 - μ = 2 sin²(θ/2) from the
Chebyshev angles (`chebyshev_one_minus_mu`). The usual k² + q² - 2kqμ cancels
when k ≈ q and μ ≈ 1; since F varies on scales ~1/b, that alone cost ~1e-11 in F.

The table may be uniform in κ (e.g. F from Gauss-Legendre in x) or uniform in
log κ (e.g. F from FFTLog). Several functions on the same nodes (several
weights or (u, Q) pairs) are interpolated together: the weights of each mesh
point are computed once and applied to every column.

Method
------
Local Lagrange interpolation of order p (default 10) on the uniform grid in
s = κ or s = ln κ, using the p + 1 nodes around s (shifted inwards at the
ends of the table). With τ = (s - s_0)/h - i0 the weights are

    L_j(τ) = γ_j Π_{i<j} (τ - i) Π_{i>j} (τ - i),    γ_j = (-1)^{p-j} / (j! (p-j)!),

built from prefix and suffix products: about 3(p + 1) multiplications, no
division, exact on the nodes. The cell is found arithmetically (no search), so
the cost does not depend on the table size. The error is ~ (ω h)^{p+1}, ω the
oscillation rate of F in s. Measured on the mesh (relative to max |F|):

    nodes per period of F    10      15      20      25
    p = 10                   1e-9    1e-11   6e-13   5e-14
    p = 12                   5e-11   3e-13   8e-15   6e-16

`error_estimate` checks a table; it was conservative by up to ~10x in the tests.

If numba is installed, the mesh is generated on the fly inside a parallel
compiled loop (no κ array is stored; ~16 ns per point on 2 cores, scaling with
the core count); otherwise a chunked NumPy version is used (~150 ns per point).

Outside the table
-----------------
below / above : "raise" (default), "zero", "constant" (the end value), or a
                callable f(kappa) -> array (n_points,) or (n_points, n_columns).
A log table cannot reach κ = 0 (which the mesh contains when k = q), so a
log table needs `below`: e.g. "constant" when the first node is far below
every scale of F (F(κ) = F(0) + O(κ²)), or a small-κ series as a callable.
zero_beyond   : κ above which F is set to 0 without interpolating
                (see `tail_cut`); points there are never looked up.
"""

from math import factorial

import numpy as np

try:
    import numba
except ImportError:            # the NumPy path is used instead
    numba = None


# ---------------------------------------------------------------------------
# μ grid
# ---------------------------------------------------------------------------

def chebyshev_one_minus_mu(n_points, kind=2):
    """
    1 - μ_j = 2 sin²(θ_j/2) for the Chebyshev points μ_j = cos θ_j ordered +1 ... -1
    (the convention of bessel_product_kernels.chebyshev_points), accurate near μ = 1.
    """
    j = np.arange(n_points)
    if kind == 2:
        theta = np.pi * j / (n_points - 1)
    elif kind == 1:
        theta = np.pi * (j + 0.5) / n_points
    else:
        raise ValueError("kind must be 1 or 2")
    return 2 * np.sin(theta / 2)**2


def mesh_kappa(k, q, one_minus_mu):
    """κ = sqrt((k - q)² + 2 k q (1 - μ)) (broadcasting): no cancellation for k ≈ q, μ ≈ 1."""
    return np.sqrt((k - q)**2 + 2 * k * q * one_minus_mu)


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

class TabulatedKernel:
    """
    F tabulated on nodes uniform in κ (spacing="linear") or in ln κ (spacing="log").

    nodes  : 1D increasing array, uniformly spaced in κ or in ln κ.
    values : (n_nodes,) or (n_nodes, n_columns); one column per function.
    order  : Lagrange order p (p + 1 nodes per point), 6 ... 12 is sensible.
    even   : for a linear table starting at κ = 0, mirror it to negative κ using
             F(-κ) = F(κ). This holds for the product-formula kernel
             F = κ^{-Q} ∫ S x^u j_Q(κx) dx, because j_Q(z)/z^Q is even. Without it the
             windows near κ = 0 are one-sided, and the error there was ~70x larger
             in the tests.

    Let the table extend at least p/2 nodes beyond the largest κ needed
    (k_max + q_max): one-sided windows at the top end lose accuracy the same way.
    """

    def __init__(self, nodes, values, spacing="linear", order=10, even=True):
        if spacing not in ("linear", "log"):
            raise ValueError('spacing must be "linear" or "log"')
        nodes = np.asarray(nodes, dtype=float)
        values = np.asarray(values, dtype=float)
        self.single_column = values.ndim == 1
        values = values[:, None] if self.single_column else values
        if values.shape[0] != nodes.size:
            raise ValueError("values must have one row per node")
        if not np.all(np.isfinite(values)):
            raise ValueError("values must be finite")
        if nodes.size < order + 1:
            raise ValueError("need at least order + 1 nodes")
        if spacing == "log" and nodes[0] <= 0:
            raise ValueError("log spacing needs positive nodes")

        s = np.log(nodes) if spacing == "log" else nodes
        h = (s[-1] - s[0]) / (s.size - 1)
        if not np.allclose(np.diff(s), h, rtol=1e-8, atol=0):
            raise ValueError(f"nodes are not uniformly spaced in {'ln κ' if spacing == 'log' else 'κ'}")

        self.nodes, self.spacing, self.order = nodes, spacing, int(order)
        self.log_spacing = spacing == "log"
        self.kappa_min, self.kappa_max = float(nodes[0]), float(nodes[-1])
        self.s0, self.h = float(s[0]), float(h)
        if even and spacing == "linear" and nodes[0] == 0.0:
            # prepend F(-κ_p), ..., F(-κ_1) = F(κ_p), ..., F(κ_1)
            values = np.concatenate([values[self.order:0:-1], values])
            self.s0 -= self.order * self.h
        self.values = np.ascontiguousarray(values)
        p = self.order
        self.gamma = np.array([(-1)**(p - j) / (factorial(j) * factorial(p - j)) for j in range(p + 1)])

    @property
    def n_columns(self):
        return self.values.shape[1]

    # -- evaluation at arbitrary κ (inside the table) -------------------------

    def _interpolate_s(self, s, values=None, h=None):
        """Local Lagrange at s (inside the table). Returns (len(s), n_columns)."""
        values = self.values if values is None else values
        h = self.h if h is None else h
        p, n = self.order, values.shape[0]
        u = (s - self.s0) / h
        start = np.clip(np.floor(u).astype(np.int64) - (p - 1) // 2, 0, n - p - 1)
        tau = u - start
        # prefix[j] = Π_{i<j} (τ - i), suffix[j] = Π_{i>j} (τ - i)
        prefix = [np.ones_like(tau)]
        for j in range(p):
            prefix.append(prefix[-1] * (tau - j))
        suffix = np.ones_like(tau)
        single = values.shape[1] == 1
        column = values[:, 0] if single else values
        total = np.zeros(tau.shape if single else (tau.size, values.shape[1]))
        for j in range(p, -1, -1):
            weight = self.gamma[j] * prefix[j] * suffix
            total += weight * column[start + j] if single else weight[:, None] * column[start + j]
            suffix = suffix * (tau - j)
        return total[:, None] if single else total

    def __call__(self, kappa):
        """F at κ (any shape, inside [kappa_min, kappa_max]); shape kappa.shape (+ (n_columns,))."""
        kappa = np.asarray(kappa, dtype=float)
        if kappa.size and (kappa.min() < self.kappa_min or kappa.max() > self.kappa_max):
            raise ValueError("κ outside the table; use interpolate_on_mesh for out-of-range policies")
        s = np.log(kappa.ravel()) if self.log_spacing else kappa.ravel()
        out = self._interpolate_s(s)
        out = out.reshape(kappa.shape + (self.n_columns,))
        return out[..., 0] if self.single_column else out

    # -- diagnostics ------------------------------------------------------------

    def error_estimate(self):
        """
        Rough interpolation error, relative to max |F|: interpolate the odd nodes
        from the even ones (spacing 2h) and scale by 2^{-(p+1)}.
        """
        even = self.values[::2]
        if even.shape[0] < self.order + 1:
            raise ValueError("table too short for the estimate")
        s_odd = self.s0 + self.h * np.arange(1, self.values.shape[0], 2)
        s_odd = s_odd[s_odd <= self.s0 + 2 * self.h * (even.shape[0] - 1)]
        coarse = self._interpolate_s(s_odd, values=even, h=2 * self.h)
        error_2h = np.max(np.abs(coarse - self.values[1::2][:s_odd.size]))
        return error_2h / 2**(self.order + 1) / np.max(np.abs(self.values))

    def tail_cut(self, tolerance=1e-16):
        """
        The κ beyond which every |F| on the table stays below tolerance · max |F|
        (pass it as zero_beyond); kappa_max if F never gets that small.
        Only meaningful if F really keeps decaying beyond the table.
        """
        big = np.max(np.abs(self.values), axis=1) >= tolerance * np.max(np.abs(self.values))
        last = np.flatnonzero(big)
        return self.kappa_max if last.size == 0 or last[-1] == self.nodes.size - 1 else float(self.nodes[last[-1] + 1])


# ---------------------------------------------------------------------------
# Mesh interpolation, NumPy version (chunks of k rows)
# ---------------------------------------------------------------------------

def _mesh_numpy(table, ks, qs, w, zero_beyond, out, points_per_chunk=2_000_000):
    n_q, n_mu = qs.size, w.size
    rows = max(1, points_per_chunk // (n_q * n_mu))
    s_lo = np.log(table.kappa_min) if table.log_spacing else table.kappa_min
    s_hi = np.log(table.kappa_max) if table.log_spacing else table.kappa_max
    for i0 in range(0, ks.size, rows):
        kap = mesh_kappa(ks[i0:i0 + rows, None, None], qs[None, :, None], w)
        flat = kap.ravel()
        values = np.zeros((flat.size, table.n_columns))
        live = flat <= zero_beyond
        with np.errstate(divide="ignore"):
            s = np.log(flat[live]) if table.log_spacing else flat[live]
        inside = (s >= s_lo) & (s <= s_hi)
        block = np.full((s.size, table.n_columns), np.nan)
        block[inside] = table._interpolate_s(s[inside])
        values[live] = block
        out[:, i0:i0 + rows] = np.moveaxis(values.reshape(kap.shape + (table.n_columns,)), -1, 0)


# ---------------------------------------------------------------------------
# Mesh interpolation, numba version (mesh generated on the fly, parallel over k)
# ---------------------------------------------------------------------------

if numba is not None:
    @numba.njit(parallel=True, fastmath=True, cache=True)
    def _mesh_numba(ks, qs, w, s0, h, s_lo, s_hi, log_spacing, gamma, values, zero_beyond, symmetric, out):
        n_k, n_q, n_mu = ks.size, qs.size, w.size
        n_nodes, n_columns = values.shape
        p = gamma.size - 1
        for i in numba.prange(n_k):
            prefix = np.empty(p + 1)
            for j in range(i if symmetric else 0, n_q):
                d2, kq2 = (ks[i] - qs[j])**2, 2.0 * ks[i] * qs[j]
                for m in range(n_mu):
                    kap = np.sqrt(d2 + kq2 * w[m])
                    if kap > zero_beyond:
                        for col in range(n_columns):
                            out[col, i, j, m] = 0.0
                            if symmetric:
                                out[col, j, i, m] = 0.0
                        continue
                    if log_spacing:
                        s = np.log(kap) if kap > 0.0 else -np.inf
                    else:
                        s = kap
                    if not (s >= s_lo and s <= s_hi):
                        for col in range(n_columns):
                            out[col, i, j, m] = np.nan
                            if symmetric:
                                out[col, j, i, m] = np.nan
                        continue
                    u = (s - s0) / h
                    start = min(max(int(u) - (p - 1) // 2, 0), n_nodes - p - 1)     # u >= 0 here
                    tau = u - start
                    prefix[0] = 1.0
                    for jj in range(p):
                        prefix[jj + 1] = prefix[jj] * (tau - jj)
                    for col in range(n_columns):
                        total, suffix = 0.0, 1.0
                        for jj in range(p, -1, -1):
                            total += gamma[jj] * prefix[jj] * suffix * values[start + jj, col]
                            suffix *= tau - jj
                        out[col, i, j, m] = total
                        if symmetric:
                            out[col, j, i, m] = total


# ---------------------------------------------------------------------------
# The helper
# ---------------------------------------------------------------------------

def _apply_policy(policy, kappa, table, side):
    """Values (n_points, n_columns) for out-of-range κ under one policy."""
    if policy == "raise":
        raise ValueError(f"{kappa.size} mesh points have κ {side} the table "
                         f"[{table.kappa_min:.3e}, {table.kappa_max:.3e}] "
                         f"(range {kappa.min():.3e} ... {kappa.max():.3e}); set below/above")
    if policy == "zero":
        return np.zeros((kappa.size, table.n_columns))
    if policy == "constant":
        end = table.values[0] if side == "below" else table.values[-1]
        return np.broadcast_to(end, (kappa.size, table.n_columns))
    if callable(policy):
        result = np.asarray(policy(kappa), dtype=float)
        return result.reshape(kappa.size, -1) * np.ones((1, table.n_columns))
    raise ValueError(f"unknown policy {policy!r}")


def interpolate_on_mesh(table, ks, qs, one_minus_mu, below="raise", above="raise", zero_beyond=None,
                        use_numba=None):
    """
    F(κ(k_i, q_j, μ_m)) for every column of `table`.

    table       : TabulatedKernel.
    ks, qs      : 1D arrays (pass a slice of ks to process the grid in blocks).
    one_minus_mu: 1 - μ at the transform's points, from chebyshev_one_minus_mu(M, kind)
                  (the ordering of bpk.chebyshev_points: μ from +1 to -1).
    below/above : policy outside the table (see the module docstring).
    zero_beyond : κ above which F = 0 (e.g. table.tail_cut()); None for no cut.
    use_numba   : None = use numba if installed.

    Returns (n_columns, len(ks), len(qs), M), or (len(ks), len(qs), M)
    for a single-column table: ready for the Legendre transform (μ on the last axis).
    If ks and qs are the same grid, the numba path computes j >= i and mirrors.
    """
    ks = np.ascontiguousarray(ks, dtype=float)
    qs = np.ascontiguousarray(qs, dtype=float)
    w = np.ascontiguousarray(one_minus_mu, dtype=float)
    cut = np.inf if zero_beyond is None else float(zero_beyond)
    out = np.empty((table.n_columns, ks.size, qs.size, w.size))

    if use_numba is None:
        use_numba = numba is not None
    if use_numba:
        if numba is None:
            raise ImportError("numba is not installed")
        symmetric = ks.size == qs.size and np.array_equal(ks, qs)
        s_lo = np.log(table.kappa_min) if table.log_spacing else table.kappa_min
        s_hi = np.log(table.kappa_max) if table.log_spacing else table.kappa_max
        _mesh_numba(ks, qs, w, table.s0, table.h, s_lo, s_hi, table.log_spacing, table.gamma,
                    table.values, cut, symmetric, out)
    else:
        _mesh_numpy(table, ks, qs, w, cut, out)

    # Points outside the table were left as NaN: apply the policies.
    missing = np.isnan(out[0])
    if missing.any():
        i, j, m = np.nonzero(missing)
        kap = mesh_kappa(ks[i], qs[j], w[m])
        low = kap < table.kappa_min
        for side, policy, sel in (("below", below, low), ("above", above, ~low)):
            if sel.any():
                out[:, i[sel], j[sel], m[sel]] = _apply_policy(policy, kap[sel], table, side).T
    return out[0] if table.single_column else out


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time
    import bessel_product_kernels as bpk

    rng = np.random.default_rng(0)
    M = 513
    w = chebyshev_one_minus_mu(M, kind=2)

    # 1. Linear table: F of a sharp-edged weight (S = 1 on [a, b], so F oscillates
    #    with period ~2π/b and decays only as a power of κ); exact values from bpk.
    a, b, u, Q = 500.0, 3000.0, 2, 2
    ks = np.sort(rng.uniform(0.001, 0.2, 48)); qs = np.sort(rng.uniform(0.001, 0.25, 40))
    kappa_max = ks.max() + qs.max()
    exact_F = lambda kap: bpk.radial_kernel(kap, u, Q, a, b)
    mesh = mesh_kappa(ks[:, None, None], qs[None, :, None], w)
    reference = exact_F(mesh)
    for order in (8, 10, 12):
        row = []
        for per_period in (10, 15, 20, 25, 30):
            h = 2 * np.pi / b / per_period
            nodes = np.arange(0.0, kappa_max + 12 * h, h)
            table = TabulatedKernel(nodes, exact_F(nodes), "linear", order=order)
            result = interpolate_on_mesh(table, ks, qs, w)
            error = np.max(np.abs(result - reference)) / np.max(np.abs(reference))
            row.append(f"{per_period}/period: {error:.0e} (est. {table.error_estimate():.0e})")
        print(f"linear table, order {order:2d}: " + ", ".join(row))

    # 1b. An analytic, noise-free, even function: oscillation at rate b and power-law decay,
    #     like a product-formula F (j_1(z)/z is even).
    from scipy.special import spherical_jn
    def analytic(k):
        z = np.maximum(np.abs(k) * b, 1e-8)
        return spherical_jn(1, z) / z / (1 + (k * 300)**2) + np.cos(k * a) * np.exp(-(k * 50)**2)
    reference = analytic(mesh)
    row = []
    for per_period in (15, 20, 25, 30):
        h = 2 * np.pi / b / per_period
        nodes = np.arange(0.0, kappa_max + 12 * h, h)
        table = TabulatedKernel(nodes, analytic(nodes))
        error = np.max(np.abs(interpolate_on_mesh(table, ks, qs, w) - reference)) / np.max(np.abs(reference))
        row.append(f"{per_period}/period: {error:.0e} (est. {table.error_estimate():.0e})")
    print("analytic even test function, order 10: " + ", ".join(row))

    # 2. Log table with two columns, smooth in ln κ (ξ-like with a feature), below = "constant".
    def smooth(kap):
        R = np.asarray(kap, dtype=float)
        return np.stack([1 / (1 + (R / 0.01)**2)**0.75 + 0.05 * np.exp(-((np.log(R + 1e-300) + 3) / 0.15)**2),
                         np.exp(-R**2 / 0.02) * np.cos(R / 0.004)], axis=-1)
    nodes = np.logspace(-9, 0, 4000)
    table = TabulatedKernel(nodes, smooth(nodes), "log")
    ks = np.linspace(0.001, 0.3, 64)
    result = interpolate_on_mesh(table, ks, ks, w, below="constant")
    reference = np.moveaxis(smooth(mesh_kappa(ks[:, None, None], ks[None, :, None], w)), -1, 0)
    print(f"log table, 2 columns, k = q (symmetric path), κ -> 0 by 'constant': "
          f"mesh error {np.max(np.abs(result - reference)) / np.max(np.abs(reference)):.1e}, "
          f"error_estimate {table.error_estimate():.1e}")
    if numba is not None:
        numpy_result = interpolate_on_mesh(table, ks, ks, w, below="constant", use_numba=False)
        print(f"numba vs NumPy path: max difference {np.max(np.abs(result - numpy_result)):.1e}")

    # 3. Policies.
    try:
        interpolate_on_mesh(table, ks, ks, w)
    except ValueError as err:
        print("below='raise' on a log table:", str(err).split(";")[0])

    # 4. Timing on the 512 x 512 x 513 mesh, one column.
    ks = np.linspace(0.001, 0.3, 512)
    table = TabulatedKernel(np.linspace(0, 0.61, 40000), exact_F(np.linspace(0, 0.61, 40000)), "linear")
    paths = [("numba", True), ("NumPy", False)] if numba is not None else [("NumPy", False)]
    for label, flag in paths:
        interpolate_on_mesh(table, ks[:2], ks[:3], w, use_numba=flag)          # compile / warm up
        start = time.perf_counter()
        F = interpolate_on_mesh(table, ks, ks, w, use_numba=flag)
        elapsed = time.perf_counter() - start
        print(f"{label}: 512 x 512 x 513 mesh in {elapsed:.2f} s ({elapsed / F.size * 1e9:.1f} ns/point)")
        del F
    sys.exit(0)
