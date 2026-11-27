"""
rk_core.py -- shared tools for the numerical audit and figures of
"Where Have All the Kaczmarz Iterates Gone?"

Notation follows the paper: A = A-tilde (m x n), b = b-tilde, rows a_i,
p_i = ||a_i||^2/||A||_F^2, q_j = 1 - sigma_j^2/||A||_F^2.

Contents
  * linear-algebra helpers (SVD on the row space, projections, residual split)
  * exact first and second moments of RK (no Monte Carlo):
        - mean_exact_spectral : closed form of E[x_k]  (Prop. mean-limit)
        - mean_landweber      : the Landweber recursion for E[x_k]
        - moments_exact       : exact E[z_k] and E[z_k z_k^T], z_k = x_k - x_*
        - stationary_second_moment : exact lim E||x_k - x_LS~||^2 (small n)
  * rk_monte_carlo : vectorized Monte Carlo RK over many independent runs
"""
import numpy as np

TOL_RANK = 1e-10


# ---------------------------------------------------------------- algebra
class System:
    """Pre-computes everything the theory needs for a fixed (A, b)."""

    def __init__(self, A, b):
        A = np.asarray(A, float)
        b = np.asarray(b, float).ravel()
        keep = (A * A).sum(1) > 0            # zero rows are never sampled
        self.A, self.b = A[keep], b[keep]
        self.m, self.n = self.A.shape
        self.rn2 = (self.A * self.A).sum(1)          # ||a_i||^2
        self.F = self.rn2.sum()                      # ||A||_F^2
        self.p = self.rn2 / self.F
        self.Ahat = self.A / np.sqrt(self.rn2)[:, None]   # normalized rows
        U, s, Vt = np.linalg.svd(self.A, full_matrices=False)
        rho = int((s > TOL_RANK * s[0]).sum())
        self.rho = rho
        self.U, self.s, self.V = U[:, :rho], s[:rho], Vt[:rho].T  # V: n x rho
        self.smax, self.smin = self.s[0], self.s[-1]
        self.R = self.F / self.smin ** 2              # R-tilde
        self.R1 = self.F / self.smax ** 2             # R-tilde_1
        self.q = 1.0 - self.s ** 2 / self.F           # q_j, j = 1..rho
        self.xls = self.V @ ((self.U.T @ self.b) / self.s)   # A^dagger b
        self.b_R = self.U @ (self.U.T @ self.b)              # b projected on R(A)
        self.b_perp = self.b - self.b_R

    # projections onto R(A^T) and N(A)
    def proj_r(self, x):
        return self.V @ (self.V.T @ x)

    def proj_n(self, x):
        return x - self.proj_r(x)

    def residual(self, xs):
        return self.A @ xs - self.b

    # horizons of Theorem 2.2 (upper) and (rate1-lower) (lower)
    def horizon_upper(self, xs):
        return np.sum(self.residual(xs) ** 2) / self.smin ** 2

    def horizon_lower(self, xs):
        return np.sum(self.residual(xs) ** 2) / self.smax ** 2

    # bounds as functions of k (arrays)
    def bound_upper(self, x0, xs, ks):
        ks = np.asarray(ks, float)
        q = 1 - 1 / self.R
        d0 = np.sum((self.proj_r(x0) - self.proj_r(xs)) ** 2)
        return q ** ks * d0 + (1 - q ** ks) * self.horizon_upper(xs)

    def bound_upper_old(self, x0, xs, ks):
        """Theorem 2.1 as stated in the submitted version (no (1-q^k) factor)."""
        ks = np.asarray(ks, float)
        q = 1 - 1 / self.R
        d0 = np.sum((self.proj_r(x0) - self.proj_r(xs)) ** 2)
        return q ** ks * d0 + self.horizon_upper(xs)

    def bound_lower(self, x0, xs, ks):
        ks = np.asarray(ks, float)
        q1 = 1 - 1 / self.R1
        d0 = np.sum((self.proj_r(x0) - self.proj_r(xs)) ** 2)
        return q1 ** ks * d0 + (1 - q1 ** ks) * self.horizon_lower(xs)

    def bound_cor34(self, x0, xs, ks, use_full_b=False):
        """Corollary 3.4: ||E x_k - x0^n - xs^r|| <= q^k||x0^r-xs^r|| + ||A xs - b_R||/smin.
        use_full_b=True reproduces the bug in the original plotting code (b instead of b_R)."""
        ks = np.asarray(ks, float)
        q = 1 - 1 / self.R
        d0 = np.linalg.norm(self.proj_r(x0) - self.proj_r(xs))
        bb = self.b if use_full_b else self.b_R
        return q ** ks * d0 + np.linalg.norm(self.A @ xs - bb) / self.smin


# ---------------------------------------------------------------- exact moments
def mean_exact_spectral(S, x0, ks):
    """E[x_k] = x0^n + xls + sum_j q_j^k <x0 - xls, v_j> v_j   (Prop. mean-limit).
    Returns array (len(ks), n)."""
    ks = np.asarray(ks, float)
    c = S.V.T @ (x0 - S.xls)                      # coordinates of x0^r - xls
    base = S.proj_n(x0) + S.xls
    return base[None, :] + (S.q[None, :] ** ks[:, None] * c[None, :]) @ S.V.T


def mean_landweber(S, x0, K):
    """Landweber recursion E[x_{k+1}] = E[x_k] - A^T(A E[x_k] - b)/F, k = 0..K."""
    out = np.empty((K + 1, S.n))
    mu = np.array(x0, float)
    out[0] = mu
    for k in range(K):
        mu = mu - S.A.T @ (S.A @ mu - S.b) / S.F
        out[k + 1] = mu
    return out


def moments_exact(S, x0, xs, K):
    """Exact mean mu_k = E[z_k] and second moment M_k = E[z_k z_k^T], z_k = x_k - xs,
    for k = 0..K, from the one-step recursion
        z_{k+1} = Q_i z_k - s_i ahat_i,  Q_i = I - ahat_i ahat_i^T,  s_i = r_i/||a_i||,  r = A xs - b.
    Returns (mu: (K+1,n), M_trace: (K+1,), M_last: (n,n))."""
    Ah, p = S.Ahat, S.p
    r = S.residual(xs)
    s = r / np.sqrt(S.rn2)
    G = (Ah * p[:, None]).T @ Ah                  # sum p_i ahat ahat^T = A^T A / F
    g = Ah.T @ (p * s)                            # sum p_i s_i ahat_i = A^T r / F
    C = (Ah * (p * s * s)[:, None]).T @ Ah        # sum p_i s_i^2 ahat ahat^T
    z0 = np.asarray(x0, float) - xs
    mu = z0.copy()
    M = np.outer(z0, z0)
    mus = np.empty((K + 1, S.n))
    tr = np.empty(K + 1)
    mus[0], tr[0] = mu, np.trace(M)
    for k in range(K):
        AM = Ah @ M                                # rows: ahat_i^T M
        d = (AM * Ah).sum(1)                       # ahat_i^T M ahat_i
        GM = G @ M
        Mq = M - GM - GM.T + (Ah * (p * d)[:, None]).T @ Ah
        Amu = Ah @ mu
        cross = np.outer(mu, g) - (Ah * (p * s * Amu)[:, None]).T @ Ah
        M = Mq - cross - cross.T + C
        mu = mu - G @ mu - g
        mus[k + 1], tr[k + 1] = mu, np.trace(M)
    return mus, tr, M


def _L_operator(S, M):
    """Linear part of the second-moment map for a zero-mean z: E[Q_i M Q_i]."""
    Ah, p = S.Ahat, S.p
    d = ((Ah @ M) * Ah).sum(1)
    G = (Ah * p[:, None]).T @ Ah
    return M - G @ M - M @ G + (Ah * (p * d)[:, None]).T @ Ah


def stationary_second_moment(S):
    """Exact stationary covariance of x_k - xls for x0 in R(A^T): solves M = E[Q M Q] + C
    on the row space (dimension rho; rho^2 unknowns). Returns (V = trace, M)."""
    rho, Vb = S.rho, S.V
    r = S.residual(S.xls)                          # = -b_perp
    s = r / np.sqrt(S.rn2)
    C = (S.Ahat * (S.p * s * s)[:, None]).T @ S.Ahat
    # matrix of X -> Vb^T L(Vb X Vb^T) Vb on rho x rho matrices
    Lmat = np.empty((rho * rho, rho * rho))
    for a in range(rho):
        for c in range(rho):
            E = np.zeros((rho, rho)); E[a, c] = 1.0
            Lmat[:, a * rho + c] = (Vb.T @ _L_operator(S, Vb @ E @ Vb.T) @ Vb).ravel()
    Chat = (Vb.T @ C @ Vb).ravel()
    X = np.linalg.solve(np.eye(rho * rho) - Lmat, Chat).reshape(rho, rho)
    X = 0.5 * (X + X.T)
    return np.trace(X), Vb @ X @ Vb.T


# ---------------------------------------------------------------- Monte Carlo
def rk_monte_carlo(S, x0, n_iter, n_runs, refs, record, seed=0, chunk=2000,
                   keep_runs_mean=(), keep_samples=None):
    """Vectorized RK over n_runs independent runs (rows sampled with p_i).

    refs   : dict name -> reference vector; records the run-average of ||x_k - ref||^2
    record : sorted array of iteration indices at which to record
    keep_runs_mean : tuple of N's; also records ||mean of the first N runs - ref|| for each ref
    keep_samples   : (k_start, every) -> returns run-0 iterates after k_start every `every` steps
    Returns dict with 'k', 'mse'[name], 'mean' (run-average iterate at each record),
    'meanN'[(N,name)], 'samples'.
    """
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(S.p); cdf[-1] = 1.0
    A, b, An = S.A, S.b, S.A / S.rn2[:, None]
    X = np.tile(np.asarray(x0, float), (n_runs, 1))
    record = np.asarray(record)
    out = {'k': record, 'mse': {k: np.empty(len(record)) for k in refs},
           'mean': np.empty((len(record), S.n)),
           'meanN': {(N, k): np.empty(len(record)) for N in keep_runs_mean for k in refs},
           'samples': []}
    ri = 0

    def rec(ri):
        for name, ref in refs.items():
            out['mse'][name][ri] = np.mean(np.sum((X - ref) ** 2, 1))
            for N in keep_runs_mean:
                out['meanN'][(N, name)][ri] = np.linalg.norm(X[:N].mean(0) - ref)
        out['mean'][ri] = X.mean(0)

    if record[0] == 0:
        rec(0); ri = 1
    k = 0
    while k < n_iter:
        L = min(chunk, n_iter - k)
        idx = np.searchsorted(cdf, rng.random((L, n_runs)))
        for j in range(L):
            I = idx[j]
            res = b[I] - np.einsum('ij,ij->i', A[I], X)
            X += res[:, None] * An[I]
            k += 1
            if ri < len(record) and k == record[ri]:
                rec(ri); ri += 1
            if keep_samples is not None and k >= keep_samples[0] and (k - keep_samples[0]) % keep_samples[1] == 0:
                out['samples'].append(X[0].copy())
    out['samples'] = np.array(out['samples'])
    return out


def record_grid(n_iter, n_points=400):
    return np.unique(np.linspace(0, n_iter, n_points).astype(int))


# ---------------------------------------------------------------- generators
def random_system(m, n, rho, rng, beta=1.0, spread=None):
    """A = U diag(sigma) V^T with given rank; b = y + beta * w, y in R(A), w unit in R(A)^perp.
    spread=None: Gaussian factors (as in the paper); spread=kappa: singular values
    geometrically spaced in [1, kappa]."""
    if spread is None:
        A = rng.standard_normal((m, rho)) @ rng.standard_normal((rho, n))
    else:
        U, _ = np.linalg.qr(rng.standard_normal((m, rho)))
        V, _ = np.linalg.qr(rng.standard_normal((n, rho)))
        sig = np.geomspace(1.0, spread, rho)[::-1] if rho > 1 else np.array([1.0])
        A = U @ np.diag(sig) @ V.T
    S0 = System(A, np.zeros(m))
    y = S0.U @ rng.standard_normal(S0.rho)
    w = rng.standard_normal(m)
    w -= S0.U @ (S0.U.T @ w)
    if np.linalg.norm(w) > 0:
        w /= np.linalg.norm(w)
    return A, y + beta * w
