"""
mesh_interpolation_fast.py
==========================

Faster alternative to mesh_interpolation.py for a function F that depends on
the product-formula mesh only through

    κ(k_i, q_j, μ_m) = sqrt((k_i - q_j)² + 2 k_i q_j (1 - μ_m)),

as every inner function of the product formula does (F(κ) = κ^{-Q} ∫ S x^u j_Q(κx) dx,
or 2π² ξ_Q(κ)/κ^Q when the roles of x and k are swapped).

Two operations
--------------
interpolate_on_mesh(table, ks, qs, one_minus_mu)
    F on the full (k, q, μ) mesh, shape (len(ks), len(qs), M): same output as
    mesh_interpolation.interpolate_on_mesh. Use it when every (k, q) pair is
    needed (spherical-Bessel tables, gSFB kernels).

fold(table, x, A, B, one_minus_mu)
    G[c, m] = Σ_{i,j} A[c, i] B[c, j] F(κ(x_i, x_j, μ_m)), without storing the
    mesh. Use it when the result is a linear sum of the table over the mesh
    variables with fixed weights (e.g. window-integrated C_ℓ: the Legendre
    transform of G gives the C_ℓ for every ℓ at once).

What is different from mesh_interpolation.py
---------------------------------------------
Same local Lagrange formula, but:

1. The table is uniform in κ (never in ln κ) and starts at κ = 0. F is even
   in κ (j_Q(z)/z^Q is even), so the table is mirrored to κ < 0 and the
   stencils near κ = 0 are centred. No log per point and no out-of-range
   policy at small κ: the mesh never leaves [0, k_max + q_max].
2. Low order on a dense table (default p = 4). The interpolation error is
   ~ C_p (ω h)^{p+1}, ω the oscillation rate of F in κ (at most b for a
   radial range [a, b], or k_max for a correlation function). The table is
   built once; the mesh is evaluated n_k n_q M times, at a cost ∝ p + 1.
   `suggest_spacing` turns (ω, p, tol) into a spacing from that bound;
   `error_estimate` checks a built table.
3. fold() accumulates G directly (no n_k n_q M array, no contraction pass),
   uses the i <-> j symmetry when both sides share the nodes (the weight
   becomes A_i B_j + A_j B_i), and skips pairs with negligible weight.
4. `angular_split` gives the μ nodes where every pair has κ >= R, so that
   a coarser x-quadrature can be used there (see fold's docstring).

numba is used if installed (parallel over the first index); otherwise a
chunked NumPy version gives the same results more slowly.
"""

from math import factorial

import numpy as np

try:
    import numba
except ImportError:            # the NumPy path is used instead
    numba = None


# ---------------------------------------------------------------------------
# μ grid (same conventions as mesh_interpolation / bessel_product_kernels)
# ---------------------------------------------------------------------------

def chebyshev_one_minus_mu(n_points, kind=2):
    """1 - μ_j = 2 sin²(θ_j/2) for Chebyshev points μ_j = cos θ_j ordered +1 ... -1."""
    j = np.arange(n_points)
    if kind == 2:
        theta = np.pi * j / (n_points - 1)
    elif kind == 1:
        theta = np.pi * (j + 0.5) / n_points
    else:
        raise ValueError("kind must be 1 or 2")
    return 2 * np.sin(theta / 2)**2


def mesh_kappa(k, q, one_minus_mu):
    """κ = sqrt((k - q)² + 2 k q (1 - μ)) (broadcasting)."""
    return np.sqrt((k - q)**2 + 2 * k * q * one_minus_mu)


def angular_split(one_minus_mu, R, x_min):
    """
    Boolean mask of the μ nodes that can reach κ < R for radii >= x_min,
    i.e. θ < θ_c = 2 arcsin(R / (2 x_min)). On the other nodes every pair has
    κ >= 2 x_min sin(θ/2) >= R, so if F is smooth beyond R a coarser
    x-quadrature suffices there.
    """
    theta = 2 * np.arcsin(np.sqrt(np.asarray(one_minus_mu, dtype=float) / 2))
    theta_c = 2 * np.arcsin(min(1.0, R / (2 * x_min)))
    return theta < theta_c


# ---------------------------------------------------------------------------
# Lagrange weights and spacing
# ---------------------------------------------------------------------------

def lagrange_gamma(order):
    """γ_j = (-1)^{p-j} / (j! (p-j)!), so that L_j(τ) = γ_j Π_{i≠j} (τ - i)."""
    p = int(order)
    return np.array([(-1)**(p - j) / (factorial(j) * factorial(p - j)) for j in range(p + 1)])


def _node_polynomial_max(order):
    """max |Π_{i=0}^{p} (τ - i)| over the central cell used by the stencil."""
    p = int(order)
    lo = (p - 1) // 2
    tau = np.linspace(lo, lo + 1, 2001)
    return np.max(np.abs(np.prod(tau[:, None] - np.arange(p + 1)[None, :], axis=1)))


def suggest_spacing(rate, order=4, tol=1e-12):
    """
    Table spacing h such that the interpolation bound
        (rate h)^{p+1} max|Π (τ - i)| / (p+1)!
    is below tol (relative to the amplitude of F). rate is the largest
    oscillation rate of F in κ (b for a radial range [a, b]; ~k_max for a
    correlation function). The bound was conservative by ~10-100x in the tests
    (the self-test reaches ~1e-14 for tol = 1e-12); check a built table with
    error_estimate(), which tracked the true error to within a factor of ~2.
    """
    p = int(order)
    c = _node_polynomial_max(p) / factorial(p + 1)
    return (tol / c)**(1.0 / (p + 1)) / rate


def _lagrange_numpy(kappa, s0, h, values, gamma):
    """Local Lagrange interpolation at kappa (1D, inside the table). Returns (len(kappa), n_columns)."""
    p, n = gamma.size - 1, values.shape[0]
    u = (np.asarray(kappa, dtype=float) - s0) / h
    start = np.clip(np.floor(u).astype(np.int64) - (p - 1) // 2, 0, n - p - 1)
    tau = u - start
    prefix = [np.ones_like(tau)]
    for j in range(p):
        prefix.append(prefix[-1] * (tau - j))
    suffix = np.ones_like(tau)
    total = np.zeros((tau.size, values.shape[1]))
    for j in range(p, -1, -1):
        total += (gamma[j] * prefix[j] * suffix)[:, None] * values[start + j]
        suffix = suffix * (tau - j)
    return total


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

class FastTabulatedKernel:
    """
    F tabulated on κ = 0, h, 2h, ..., (n-1) h, for local Lagrange interpolation of order p.

    h      : spacing in κ.
    values : (n,) or (n, n_columns), F at those nodes (one column per function).
    order  : Lagrange order p (p + 1 nodes per evaluation); 3 ... 6 is sensible.
    even   : F(-κ) = F(κ) (true for every product-formula kernel): the table
             is mirrored to κ < 0 so that the stencils near 0 are centred.

    Build it with `from_function` or `from_samples` rather than directly.
    """

    def __init__(self, h, values, order=4, even=True):
        values = np.asarray(values, dtype=float)
        self.single_column = values.ndim == 1
        values = values[:, None] if self.single_column else values
        p = int(order)
        if values.shape[0] < p + 2:
            raise ValueError("need at least order + 2 nodes")
        if not np.all(np.isfinite(values)):
            raise ValueError("values must be finite")
        self.h, self.order, self.even = float(h), p, bool(even)
        self.kappa_max = self.h * (values.shape[0] - 1)
        if self.even:
            values = np.concatenate([values[p:0:-1], values])
            self.s0 = -p * self.h
        else:
            self.s0 = 0.0
        self.values = np.ascontiguousarray(values)
        self.gamma = lagrange_gamma(p)

    @property
    def n_columns(self):
        return self.values.shape[1]

    @property
    def n_nodes(self):
        return self.values.shape[0]

    # -- constructors -----------------------------------------------------------

    @classmethod
    def from_function(cls, F, kappa_max, h=None, order=4, rate=None, tol=1e-12, even=True):
        """
        Tabulate a vectorized callable F (returning (n,) or (n, n_columns)) on [0, kappa_max].
        Give h, or rate (largest oscillation rate of F in κ) and tol for `suggest_spacing`.
        A few extra nodes beyond kappa_max keep the stencils centred at the top end.
        """
        if h is None:
            if rate is None:
                raise ValueError("give h, or rate (and tol)")
            h = suggest_spacing(rate, order, tol)
        n = int(np.ceil(kappa_max / h)) + order + 2
        nodes = h * np.arange(n)
        return cls(h, F(nodes), order=order, even=even)

    @classmethod
    def from_samples(cls, x, y, kappa_max, h=None, order=4, rate=None, tol=1e-12,
                     spacing="log", resample_order=10, below="constant", above="raise", even=True):
        """
        Resample tabulated data (e.g. r, ξ from mcfit.P2xi, uniform in ln r) onto
        the uniform κ grid once, with the high-order interpolant of
        mesh_interpolation.TabulatedKernel. y may have several columns.

        below : value for κ < x[0]: "constant" (y[0]; right when x[0] is far
                below every scale of F), "zero", or a callable f(κ).
        above : value for κ > x[-1]: "raise", "zero", "constant" or a callable.
        """
        import mesh_interpolation as mi

        if h is None:
            if rate is None:
                raise ValueError("give h, or rate (and tol)")
            h = suggest_spacing(rate, order, tol)
        source = mi.TabulatedKernel(x, y, spacing=spacing, order=resample_order, even=False)
        n = int(np.ceil(kappa_max / h)) + order + 2
        nodes = h * np.arange(n)
        y = np.asarray(y, dtype=float)
        n_columns = 1 if y.ndim == 1 else y.shape[1]
        values = np.empty((n, n_columns))
        inside = (nodes >= source.kappa_min) & (nodes <= source.kappa_max)
        values[inside] = np.asarray(source(nodes[inside])).reshape(-1, n_columns)
        for sel, policy, end, side in ((nodes < source.kappa_min, below, 0, "below"),
                                       (nodes > source.kappa_max, above, -1, "above")):
            if not sel.any():
                continue
            if policy == "constant":
                values[sel] = np.atleast_1d(y[end])
            elif policy == "zero":
                values[sel] = 0.0
            elif callable(policy):
                values[sel] = np.asarray(policy(nodes[sel]), dtype=float).reshape(-1, n_columns)
            else:
                raise ValueError(f"{sel.sum()} table nodes lie {side} the samples "
                                 f"[{source.kappa_min:.3e}, {source.kappa_max:.3e}]; set {side}=")
        return cls(h, values[:, 0] if n_columns == 1 else values, order=order, even=even)

    # -- evaluation and diagnostics ---------------------------------------------

    def __call__(self, kappa):
        """F at κ (any shape, 0 <= κ <= kappa_max); shape kappa.shape (+ (n_columns,))."""
        kappa = np.asarray(kappa, dtype=float)
        if kappa.size and (kappa.min() < 0 or kappa.max() > self.kappa_max):
            raise ValueError("κ outside [0, kappa_max]")
        out = _lagrange_numpy(np.abs(kappa.ravel()), self.s0, self.h, self.values, self.gamma)
        out = out.reshape(kappa.shape + (self.n_columns,))
        return out[..., 0] if self.single_column else out

    def error_estimate(self):
        """
        Rough interpolation error relative to max |F|: interpolate the odd nodes
        from the even ones (spacing 2h) and scale by 2^{-(p+1)}.
        """
        even_values = self.values[::2]
        s_odd = self.s0 + self.h * np.arange(1, self.n_nodes, 2)
        s_odd = s_odd[s_odd <= self.s0 + 2 * self.h * (even_values.shape[0] - 1)]
        coarse = _lagrange_numpy(s_odd, self.s0, 2 * self.h, even_values, self.gamma)
        error_2h = np.max(np.abs(coarse - self.values[1::2][:s_odd.size]))
        return error_2h / 2**(self.order + 1) / np.max(np.abs(self.values))


# ---------------------------------------------------------------------------
# numba kernels
# ---------------------------------------------------------------------------

if numba is not None:
    @numba.njit(inline="always", fastmath=True)
    def _stencil(kap, s0, inv_h, n_nodes, gamma, prefix, weights):
        """Fill the p + 1 Lagrange weights for κ; return the first node of the stencil."""
        p = gamma.size - 1
        u = (kap - s0) * inv_h
        start = int(u) - (p - 1) // 2
        if start < 0:
            start = 0
        if start > n_nodes - p - 1:
            start = n_nodes - p - 1
        tau = u - start
        prefix[0] = 1.0
        for j in range(p):
            prefix[j + 1] = prefix[j] * (tau - j)
        suffix = 1.0
        for j in range(p, -1, -1):
            weights[j] = gamma[j] * prefix[j] * suffix
            suffix *= tau - j
        return start

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def _mesh_numba(ks, qs, w, s0, h, gamma, values, zero_beyond, symmetric, out):
        n_k, n_q, n_mu = ks.size, qs.size, w.size
        n_nodes, n_columns = values.shape
        p = gamma.size - 1
        inv_h = 1.0 / h
        for i in numba.prange(n_k):
            prefix = np.empty(p + 1)
            weights = np.empty(p + 1)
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
                    start = _stencil(kap, s0, inv_h, n_nodes, gamma, prefix, weights)
                    for col in range(n_columns):
                        total = 0.0
                        for jj in range(p + 1):
                            total += weights[jj] * values[start + jj, col]
                        out[col, i, j, m] = total
                        if symmetric:
                            out[col, j, i, m] = total

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def _fold_numba(x1, x2, A, B, w, s0, h, gamma, values, zero_beyond, symmetric, cut, rows):
        n1, n2, n_mu = x1.size, x2.size, w.size
        n_nodes, n_columns = values.shape
        n_pairs = A.shape[0]
        p = gamma.size - 1
        inv_h = 1.0 / h
        for i in numba.prange(n1):
            acc = rows[i]                               # (n_columns, n_pairs, M), private to row i
            coef = np.empty(n_pairs)
            prefix = np.empty(p + 1)
            weights = np.empty(p + 1)
            for j in range(i if symmetric else 0, n2):
                largest = 0.0
                for c in range(n_pairs):
                    v = A[c, i] * B[c, j]
                    if symmetric and j != i:
                        v += A[c, j] * B[c, i]
                    coef[c] = v
                    largest = max(largest, abs(v))
                if largest <= cut:
                    continue
                d2, kq2 = (x1[i] - x2[j])**2, 2.0 * x1[i] * x2[j]
                for m in range(n_mu):
                    kap = np.sqrt(d2 + kq2 * w[m])
                    if kap > zero_beyond:
                        continue
                    start = _stencil(kap, s0, inv_h, n_nodes, gamma, prefix, weights)
                    for col in range(n_columns):
                        total = 0.0
                        for jj in range(p + 1):
                            total += weights[jj] * values[start + jj, col]
                        for c in range(n_pairs):
                            acc[col, c, m] += coef[c] * total


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def _check_range(table, kappa_max_needed, zero_beyond):
    limit = table.kappa_max if zero_beyond is None else min(zero_beyond, table.kappa_max)
    if zero_beyond is None and kappa_max_needed > table.kappa_max:
        raise ValueError(f"the mesh reaches κ = {kappa_max_needed:.4e} but the table stops at "
                         f"{table.kappa_max:.4e}; extend the table or set zero_beyond")
    return limit


def interpolate_on_mesh(table, ks, qs, one_minus_mu, zero_beyond=None, use_numba=None):
    """
    F(κ(k_i, q_j, μ_m)) for every column of `table` (a FastTabulatedKernel).

    ks, qs       : 1D arrays (positive).
    one_minus_mu : 1 - μ at the transform's points, from chebyshev_one_minus_mu(M, kind).
    zero_beyond  : κ above which F = 0 (lets the table stop before k_max + q_max).
    Returns (len(ks), len(qs), M), or (n_columns, len(ks), len(qs), M):
    ready for the Legendre transform (μ on the last axis). If ks and qs are the
    same grid only j >= i is computed and mirrored.
    """
    ks = np.ascontiguousarray(ks, dtype=float)
    qs = np.ascontiguousarray(qs, dtype=float)
    w = np.ascontiguousarray(one_minus_mu, dtype=float)
    limit = _check_range(table, ks.max() + qs.max(), zero_beyond)
    out = np.empty((table.n_columns, ks.size, qs.size, w.size))
    if use_numba is None:
        use_numba = numba is not None
    if use_numba:
        if numba is None:
            raise ImportError("numba is not installed")
        symmetric = ks.size == qs.size and np.array_equal(ks, qs)
        _mesh_numba(ks, qs, w, table.s0, table.h, table.gamma, table.values, limit, symmetric, out)
    else:
        rows = max(1, 2_000_000 // (qs.size * w.size))
        for i0 in range(0, ks.size, rows):
            kap = mesh_kappa(ks[i0:i0 + rows, None, None], qs[None, :, None], w).ravel()
            values = _lagrange_numpy(np.minimum(kap, table.kappa_max), table.s0, table.h,
                                     table.values, table.gamma)
            values[kap > limit] = 0.0
            out[:, i0:i0 + rows] = np.moveaxis(values.reshape(-1, qs.size, w.size, table.n_columns), -1, 0)
    return out[0] if table.single_column else out


def fold(table, x, A, B, one_minus_mu, x2=None, rel_cut=1e-16, zero_beyond=None, use_numba=None):
    """
    G[c, m] = Σ_{i,j} A[c, i] B[c, j] F(κ(x_i, x2_j, μ_m)), without storing the mesh.

    table        : FastTabulatedKernel (one or several columns).
    x            : nodes of the first side; x2: nodes of the second side (default: x).
    A, B         : weights, shape (n,) or (n_pairs, n): quadrature weight times
                   window (and any factor of x, e.g. the binomial powers of the
                   product formula). Several pairs share every interpolation.
    one_minus_mu : 1 - μ at the transform's points (chebyshev_one_minus_mu),
                   or any subset of them (see angular_split).
    rel_cut      : pairs with |weight| <= rel_cut × max|A| max|B| are skipped.
    zero_beyond  : κ above which F = 0.

    Returns (M,), (n_pairs, M), or (n_columns, n_pairs, M) depending on the
    inputs. Pass the result to the Legendre transform (μ on the last axis).

    The x-quadrature may differ between μ nodes (each G(μ_m) is a separate
    integral): e.g. fine nodes where angular_split(...) is True, coarse ones
    elsewhere, with two calls on the two subsets of one_minus_mu.
    """
    x1 = np.ascontiguousarray(x, dtype=float)
    same_nodes = x2 is None
    x2 = x1 if same_nodes else np.ascontiguousarray(x2, dtype=float)
    single_pair = np.ndim(A) == 1
    A = np.ascontiguousarray(np.atleast_2d(A), dtype=float)
    B = np.ascontiguousarray(np.atleast_2d(B), dtype=float)
    if A.shape != (B.shape[0], x1.size) or B.shape[1] != x2.size:
        raise ValueError("A must be (n_pairs, len(x)) and B (n_pairs, len(x2))")
    w = np.ascontiguousarray(one_minus_mu, dtype=float)
    limit = _check_range(table, x1.max() + x2.max(), zero_beyond)
    cut = rel_cut * float(np.max(np.max(np.abs(A), axis=1) * np.max(np.abs(B), axis=1)))

    if use_numba is None:
        use_numba = numba is not None
    if use_numba:
        if numba is None:
            raise ImportError("numba is not installed")
        rows = np.zeros((x1.size, table.n_columns, A.shape[0], w.size))
        _fold_numba(x1, x2, A, B, w, table.s0, table.h, table.gamma, table.values,
                    limit, same_nodes, cut, rows)
        G = rows.sum(axis=0)
    else:
        G = np.zeros((table.n_columns, A.shape[0], w.size))
        chunk = max(1, 2_000_000 // (x2.size * w.size))
        for i0 in range(0, x1.size, chunk):
            kap = mesh_kappa(x1[i0:i0 + chunk, None, None], x2[None, :, None], w)
            F = _lagrange_numpy(np.minimum(kap.ravel(), table.kappa_max), table.s0, table.h,
                                table.values, table.gamma)
            F[kap.ravel() > limit] = 0.0
            F = F.reshape(kap.shape + (table.n_columns,))
            G += np.einsum("ci,cj,ijmk->kcm", A[:, i0:i0 + chunk], B, F, optimize=True)

    if single_pair:
        G = G[:, 0]
    return G[0] if table.single_column else G


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    import bessel_product_kernels as bpk
    import mesh_interpolation as mi

    rng = np.random.default_rng(0)
    M = 513
    w = chebyshev_one_minus_mu(M, kind=2)

    # 1. Full mesh against the exact kernel (sharp-edged weight on [a, b]: F
    #    oscillates at rate b and decays only as a power of κ).
    a, b, u, Q = 500.0, 3000.0, 2, 2
    exact_F = lambda kap: bpk.radial_kernel(kap, u, Q, a, b)
    ks = np.sort(rng.uniform(0.001, 0.2, 48)); qs = np.sort(rng.uniform(0.001, 0.25, 40))
    reference = exact_F(mesh_kappa(ks[:, None, None], qs[None, :, None], w))
    for order in (3, 4, 6, 8):
        table = FastTabulatedKernel.from_function(exact_F, ks.max() + qs.max(), order=order, rate=b, tol=1e-12)
        result = interpolate_on_mesh(table, ks, qs, w)
        error = np.max(np.abs(result - reference)) / np.max(np.abs(reference))
        print(f"mesh, order {order}: {table.n_nodes:6d} nodes, max error / max|F| {error:.1e} "
              f"(error_estimate {table.error_estimate():.1e}, target 1e-12)")

    # 2. numba vs NumPy, symmetric path, two columns.
    two = lambda kap: np.stack([exact_F(kap), bpk.radial_kernel(kap, 0, 1, a, b)], axis=-1)
    table = FastTabulatedKernel.from_function(two, 2 * 0.2, order=4, rate=b, tol=1e-12)
    ks = np.linspace(0.001, 0.2, 30)
    r1 = interpolate_on_mesh(table, ks, ks, w)
    if numba is not None:
        r2 = interpolate_on_mesh(table, ks, ks, w, use_numba=False)
        print(f"mesh, numba vs NumPy (2 columns, symmetric): max difference / max|F| "
              f"{np.max(np.abs(r1 - r2) / np.max(np.abs(r1), axis=(1, 2, 3), keepdims=True)):.1e}")

    # 3. fold against an explicit contraction of the mesh, several weight pairs.
    x = np.linspace(500.0, 1500.0, 60)
    A = rng.standard_normal((3, x.size)); B = rng.standard_normal((3, x.size))
    smooth = lambda kap: np.exp(-(kap / 300.0)**2) * np.cos(kap / 20.0)
    table = FastTabulatedKernel.from_function(smooth, 2 * x.max(), order=4, rate=0.1, tol=1e-13)
    mesh = interpolate_on_mesh(table, x, x, w)
    explicit = np.einsum("ci,cj,ijm->cm", A, B, mesh)
    G = fold(table, x, A, B, w)
    print(f"fold vs mesh + contraction (3 pairs, symmetric path): "
          f"{np.max(np.abs(G - explicit)) / np.max(np.abs(explicit)):.1e}")
    x2 = np.linspace(800.0, 1900.0, 50)
    table = FastTabulatedKernel.from_function(smooth, x.max() + x2.max(), order=4, rate=0.1, tol=1e-13)
    B2 = rng.standard_normal((3, x2.size))
    explicit = np.einsum("ci,cj,ijm->cm", A, B2, interpolate_on_mesh(table, x, x2, w))
    print(f"fold vs mesh + contraction (different x2 nodes): "
          f"{np.max(np.abs(fold(table, x, A, B2, w, x2=x2) - explicit)) / np.max(np.abs(explicit)):.1e}")
    if numba is not None:
        G = fold(table, x, A, B, w)
        print(f"fold, numba vs NumPy: "
              f"{np.max(np.abs(G - fold(table, x, A, B, w, use_numba=False))) / np.max(np.abs(G)):.1e}")

    # 4. Timing against mesh_interpolation on a 256 x 256 x 1025 mesh.
    M = 1025
    w = chebyshev_one_minus_mu(M, kind=2)
    ks = np.linspace(0.001, 0.12, 256)
    nodes = np.arange(0.0, 0.25, 2 * np.pi / b / 20)
    old = mi.TabulatedKernel(nodes, exact_F(nodes), "linear", order=10)
    new = FastTabulatedKernel.from_function(exact_F, 0.25, order=4, rate=b, tol=1e-11)
    mi.interpolate_on_mesh(old, ks[:2], ks[:2], w); interpolate_on_mesh(new, ks[:2], ks[:2], w)
    t0 = time.perf_counter(); F_old = mi.interpolate_on_mesh(old, ks, ks, w); t1 = time.perf_counter()
    F_new = interpolate_on_mesh(new, ks, ks, w); t2 = time.perf_counter()
    print(f"256 x 256 x 1025 mesh: mesh_interpolation {t1 - t0:.2f} s, this module {t2 - t1:.2f} s, "
          f"max difference / max|F| {np.max(np.abs(F_old - F_new)) / np.max(np.abs(F_old)):.1e}")
