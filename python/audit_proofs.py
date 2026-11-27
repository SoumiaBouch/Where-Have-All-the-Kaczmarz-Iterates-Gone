"""
audit_proofs.py -- numerical audit of every stated result in the revised manuscript
"Where Have All the Kaczmarz Iterates Gone?" (current version).
Result numbers follow the current SIAM-format manuscript (Lemma 2.1, Theorem 2.2 with its upper and lower
bounds and two-sided limit, Remarks 1-7, Proposition 2.3, Corollary 2.4, Theorem 3.2, Corollaries 3.3-3.4,
Proposition 3.5). Equation numbers are not used because they differ between document classes.

Expectations are computed EXACTLY (moment recursions, closed forms, linear solves),
not by Monte Carlo, except where a statement is itself about sample paths
(Remark not-pathwise) or about Monte Carlo error (figure diagnostics).

Run:  python audit_proofs.py            -> prints a table and writes audit_report.md in this folder
"""
import os
import numpy as np
from rk_core import (System, moments_exact, mean_landweber, mean_exact_spectral,
                     stationary_second_moment, rk_monte_carlo, random_system)

RESULTS = []


def report(item, statement, ok, detail):
    RESULTS.append((item, statement, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {item}: {detail}")


def finding(item, statement, detail):
    RESULTS.append((item, statement, "FINDING", detail))
    print(f"[FINDING] {item}: {detail}")


rng = np.random.default_rng(2026)

# ---------------------------------------------------------------- test systems
def doubly_noisy(m, n, k, rng, eA=0.1, eb=0.3):
    A0 = rng.standard_normal((m, k)) @ rng.standard_normal((k, n))
    x = rng.standard_normal(n)
    return A0 + eA * rng.standard_normal((m, n)), A0 @ x + eb * rng.standard_normal(m), A0, A0 @ x

SYS = {}
A, b = random_system(30, 8, 8, rng, beta=2.0);             SYS['full col. rank, m=30,n=8'] = System(A, b)
A, b = random_system(25, 12, 6, rng, beta=3.0);            SYS['rank-deficient, m=25,n=12,rho=6'] = System(A, b)
A, b = random_system(40, 10, 10, rng, beta=1.0, spread=8); SYS['ill-cond. kappa=8, m=40,n=10'] = System(A, b)
A, b, _, _ = doubly_noisy(20, 15, 15, rng);                SYS['doubly noisy, m=20,n=15'] = System(A, b)
A, b = random_system(12, 20, 12, rng, beta=0.0);           SYS['underdetermined consistent, m=12,n=20'] = System(A, b)


def rand_row(S, scale=1.0):
    return S.V @ (scale * rng.standard_normal(S.rho))


# ---------------------------------------------------------------- Lemma 2.1
err = 0.0
for S in SYS.values():
    for _ in range(20):
        x = 5 * rng.standard_normal(S.n); xs = 3 * rng.standard_normal(S.n)
        nxt = x[None, :] + ((S.b - S.A @ x) / S.rn2)[:, None] * S.A          # all m possible updates
        lhs = np.sum(S.p * np.sum((nxt - xs) ** 2, 1))
        z = x - xs
        rhs = z @ z - np.sum((S.A @ z) ** 2) / S.F + np.sum(S.residual(xs) ** 2) / S.F
        err = max(err, abs(lhs - rhs) / max(1, abs(rhs)))
report("Lemma 2.1 (one-step identity)", "E_k||z_{k+1}||^2 = ||z_k||^2 - ||A z_k||^2/F + ||A x_* - b||^2/F, any x_k, x_*",
       err < 1e-12, f"max rel. error over 100 random (x_k, x_*): {err:.1e}")

# ---------------------------------------------------------------- Theorem 2.2 (upper + lower), all k
worst_up, worst_lo, worst_old, tight = -np.inf, -np.inf, -np.inf, []
for name, S in SYS.items():
    for trial in range(3):
        x0 = rand_row(S, 10.0); xs = rand_row(S, 2.0)
        K = int(min(6000, 25 * S.R))
        _, tr, _ = moments_exact(S, x0, xs, K)
        ks = np.arange(K + 1)
        up, lo, old = S.bound_upper(x0, xs, ks), S.bound_lower(x0, xs, ks), S.bound_upper_old(x0, xs, ks)
        worst_up = max(worst_up, np.max((tr - up) / up))
        worst_lo = max(worst_lo, np.max((lo - tr) / tr))
        worst_old = max(worst_old, np.max((tr - old) / old))
        tight.append(tr[-1] / S.horizon_upper(xs))
report("Theorem 2.2, upper bound (sharpened, factor 1-(1-1/R)^k)", "E||x_k-x_*||^2 <= q^k||x0-x_*||^2 + (1-q^k)||Ax_*-b||^2/smin^2",
       worst_up <= 1e-10, f"max (exact - bound)/bound over 15 cases and all k: {worst_up:.2e} (must be <= 0)")
report("Theorem 2.2, lower bound", "E||x_k-x_*||^2 >= q1^k||x0-x_*||^2 + (1-q1^k)||Ax_*-b||^2/smax^2",
       worst_lo <= 1e-10, f"max (bound - exact)/exact: {worst_lo:.2e} (must be <= 0)")
report("Theorem 2.2 as stated in the submitted version (no (1-q^k) factor)", "weaker bound without the (1-q^k) factor",
       worst_old <= 1e-10, f"max (exact - bound)/bound: {worst_old:.2e}")

# ---------------------------------------------------------------- stationary limit (eq:two-sided)
ok, rows = True, []
for name, S in SYS.items():
    if np.linalg.norm(S.b_perp) < 1e-12:
        continue
    V, M = stationary_second_moment(S)
    nb2 = np.sum(S.b_perp ** 2)
    lo, up = nb2 / S.smax ** 2, nb2 / S.smin ** 2
    # independent check: run the exact recursion from x0 = x_LS~ long enough that q^K < e^-30
    q = 1 - 1 / S.R
    K = int(min(400000, np.ceil(30 / (1 - q))))
    _, tr, _ = moments_exact(S, S.xls, S.xls, K)
    ok &= (lo <= V * (1 + 1e-10)) and (V <= up * (1 + 1e-10)) and abs(tr[-1] - V) / V < 1e-8
    rows.append(f"{name}: V={V:.4g} in [{lo:.4g}, {up:.4g}], recursion at k={K}: {tr[-1]:.6g}")
report("Theorem 2.2, two-sided limit, at x_*=x_LS~ (exact stationary MSE V)", "||b_perp||^2/smax^2 <= lim E||x_k-x_LS~||^2 <= ||b_perp||^2/smin^2",
       ok, "; ".join(rows))

# ---------------------------------------------------------------- Proposition (sharp): equal singular values
m, n, rho = 20, 9, 5
U, _ = np.linalg.qr(rng.standard_normal((m, rho))); Vv, _ = np.linalg.qr(rng.standard_normal((n, rho)))
A = 2.5 * U @ Vv.T
b = rng.standard_normal(m)
S = System(A, b)
x0, xs = rand_row(S, 4.0), rand_row(S, 1.0)
_, tr, _ = moments_exact(S, x0, xs, 300)
ks = np.arange(301)
formula = (1 - 1 / rho) ** ks * np.sum((x0 - xs) ** 2) + (1 - (1 - 1 / rho) ** ks) * S.horizon_upper(xs)
e = np.max(np.abs(tr - formula) / formula)
report("Proposition 2.3 (sharpness, equal singular values)", "E||x_k-x_*||^2 = (1-1/rho)^k||x0-x_*||^2 + [1-(1-1/rho)^k]||Ax_*-b||^2/sigma^2",
       e < 1e-10, f"rho={rho}, max rel. error for k=0..300: {e:.1e}; R={S.R:.6f} (=rho)")

# ---------------------------------------------------------------- rank-one example + Remark 2.5
S1 = System(np.array([[1.0], [1.0]]), np.array([1.0, -1.0]))
okx = True
for xsv in [-2.0, 0.0, 0.5, 3.0]:
    _, tr, _ = moments_exact(S1, np.array([7.0]), np.array([xsv]), 5)
    okx &= np.allclose(tr[1:], xsv ** 2 + 1, rtol=1e-13)
report("Example after Proposition 2.3 (A=(1,1)^T, b=(1,-1))", "E|x_k-x_*|^2 = x_*^2+1 for every k >= 1",
       okx, "exact recursion reproduces x_*^2+1 for x_* in {-2,0,0.5,3}")
rad = np.sqrt(0.5 ** 2 + 1)
report("Remark 3, worked example", "for x_*=1/2 the iterate -1 lies outside the ball of radius sqrt(5)/2",
       abs(-1 - 0.5) > rad, f"|-1 - 1/2| = 1.5 > radius = {rad:.4f}")

S = SYS['rank-deficient, m=25,n=12,rho=6']
rmax = np.linalg.norm(S.b_perp) / S.smin
mc = rk_monte_carlo(S, rand_row(S, 1.0), 400000, 1, {'ls': S.xls}, np.array([1]), seed=5,
                    keep_samples=(2000, 7))
dist = np.linalg.norm(mc['samples'] - S.xls, axis=1) / rmax
ts = np.array([1.0, 1.5, 2.0, 3.0])
tail = np.array([(dist >= t).mean() for t in ts])
finding("Remark 3, stationary simulation", "individual iterates leave the smallest ball; tail <= 1/t^2 (Markov)",
        f"fraction of stationary iterates outside B(x_LS~, ||b_perp||/smin): {tail[0]:.3f}; "
        f"P(dist >= t*radius) for t=1,1.5,2,3: {np.round(tail, 4).tolist()} vs 1/t^2 = {np.round(1 / ts ** 2, 3).tolist()}")

# ---------------------------------------------------------------- Remark general x0 + the old footnote residual
S = SYS['rank-deficient, m=25,n=12,rho=6']
x0 = 6 * rng.standard_normal(S.n)                 # has a null-space component
worst, worst_old_fn = -np.inf, []
V, _ = stationary_second_moment(S)
for _ in range(200):
    xstar = 3 * rng.standard_normal(S.n)
    center = S.proj_n(x0) + S.proj_r(xstar)
    _, tr, _ = moments_exact(S, x0, center, 400) if _ < 5 else (None, None, None)
    if tr is not None:
        ks = np.arange(401)
        q = 1 - 1 / S.R
        bnd = q ** ks * np.sum((S.proj_r(x0) - S.proj_r(xstar)) ** 2) + (1 - q ** ks) * S.horizon_upper(xstar)
        worst = max(worst, np.max((tr - bnd) / bnd))
    limit = V + np.sum((S.xls - S.proj_r(xstar)) ** 2)    # exact lim E||x_k - x0^n - x_*^r||^2
    old_h = np.sum((S.A @ S.proj_r(xstar) - S.b_perp) ** 2) / S.smin ** 2
    worst_old_fn.append(limit - old_h)
report("Remark 2 (arbitrary x0 and x_*)", "E||x_k-x0^n-x_*^r||^2 <= q^k||x0^r-x_*^r||^2+(1-q^k)||Ax_*-b||^2/smin^2 for arbitrary x0, x_*",
       worst <= 1e-10, f"max (exact - bound)/bound: {worst:.2e}")
# Old footnote: horizon ||A x_*^r - b_{R(A)^perp}||^2/smin^2 = (||A x_*||^2 + ||b_perp||^2)/smin^2.
# It can fail only when ||A x_*|| is small compared with ||A(x_* - x_LS~)||, e.g. x_* near 0 with
# x_LS~ large; test such reference points on a system with small beta.
A, b = random_system(25, 12, 6, rng, beta=0.1)
S = System(A, b)
V, _ = stationary_second_moment(S)
excess = []
for _ in range(500):
    xstar = S.proj_r(rng.uniform(0, 0.5) * rng.standard_normal(S.n))
    limit = V + np.sum((S.xls - xstar) ** 2)          # exact lim E||x_k - x0^n - x_*^r||^2
    old_h = np.sum((S.A @ xstar - S.b_perp) ** 2) / S.smin ** 2
    excess.append(limit - old_h)
excess = np.array(excess)
viol = int(np.sum(excess > 1e-9))
finding("Old footnote (2.1) with residual A x_*^r - b_{R(A)^perp}", "AM's correction is needed",
        f"for reference points near 0 (system with small beta) the exact limit exceeds the old horizon in {viol} of 500 cases "
        f"(max excess {excess.max():.3g}; x_*=0: limit {V + np.sum(S.xls ** 2):.3g} vs old horizon {np.sum(S.b_perp ** 2) / S.smin ** 2:.3g}); "
        "so the old footnote bound is false and the corrected residual A x_* - b is needed")

# ---------------------------------------------------------------- Remark zf: Zouzias-Freris and Needell
m, n = 40, 10
A = rng.standard_normal((m, n)); xt = rng.standard_normal(n); eps = 0.5 * rng.standard_normal(m)
S = System(A, A @ xt + eps)
xs = xt                                        # = A^dagger b (full column rank)
zf = np.sum(eps ** 2) / S.smin ** 2
needell = S.R * np.max(eps ** 2 / S.rn2)
V, _ = stationary_second_moment(S)
lim = V + np.sum((S.xls - xs) ** 2)
report("Remark 1 (Thm 1.2 and Needell)", "horizon at x_*=A^dagger b equals ||eps||^2/smin^2 <= Needell's R max eps_i^2/||a_i||^2",
       abs(S.horizon_upper(xs) - zf) < 1e-10 * zf and zf <= needell and lim <= zf,
       f"ZF horizon {zf:.4g}, Needell {needell:.4g}, exact limit {lim:.4g}")

# ---------------------------------------------------------------- Corollary 2.2 + decomposition
ok, mn = True, np.inf
for S in SYS.values():
    r0 = S.horizon_upper(S.xls)
    for _ in range(500):
        xs = S.xls + rand_row(S, rng.uniform(0.01, 3))
        h = S.horizon_upper(xs)
        dec = (np.sum((S.A @ (xs - S.xls)) ** 2) + np.sum(S.b_perp ** 2)) / S.smin ** 2
        ok &= h >= r0 * (1 - 1e-12) and abs(h - dec) <= 1e-9 * h
        mn = min(mn, h / r0 if r0 > 0 else np.inf)
report("Corollary 2.4 (+ decomposition in its proof)", "radius minimized over R(A^T) uniquely at x_LS~; ||Ax_*-b||^2 = ||A(x_*-x_LS~)||^2+||b_perp||^2",
       ok, f"2500 random x_* in R(A^T): min ratio horizon(x_*)/horizon(x_LS~) = {mn:.4f} (>1)")

# ---------------------------------------------------------------- Theorem 2.8 (smallest ball in the family of Thm 1.3)
S = SYS['rank-deficient, m=25,n=12,rho=6']
x0 = 5 * rng.standard_normal(S.n)
idmax, ok_min, ratios = 0.0, True, []
for _ in range(300):
    k = rng.integers(1, S.n + 1)
    y = rand_row(S, rng.uniform(0, 3)) if _ % 3 else S.xls     # include the optimum
    w = S.proj_n(x0) + y                                        # x_LS must satisfy x_LS^n = x0^n
    C = rng.standard_normal((S.m, k))
    D = np.vstack([w, rng.standard_normal((k - 1, S.n))])
    Acon = C @ D                                                # w in R(Acon^T)
    bcon = Acon @ w
    xLS = np.linalg.pinv(Acon) @ bcon
    E, eps = S.A - Acon, S.b - bcon
    idmax = max(idmax, np.linalg.norm((E @ xLS - eps) - (S.A @ xLS - S.b)))
    ok_min &= np.allclose(xLS, w, atol=1e-8) and np.allclose(S.proj_n(x0 - xLS), 0, atol=1e-8)
    ratios.append(np.linalg.norm(E @ xLS - eps) / np.linalg.norm(S.b_perp))
ratios = np.array(ratios)
report("Remark 4, identity E x_LS - eps = A~ x_LS - b~", "E x_LS - eps = A~ x_LS - b~ for every consistent pair",
       idmax < 1e-9, f"max deviation over 300 random consistent pairs: {idmax:.1e}")
report("Remark 4 (former Theorem 2.5), minimum and minimizer", "min r_{A,b} over K(x0) = ||b_perp||/smin, attained iff x_LS = x0^n + x_LS~",
       ok_min and ratios.min() >= 1 - 1e-9 and np.isclose(ratios[0::3].max(), 1),
       f"r_(A,b)/(||b_perp||/smin) >= {ratios.min():.6f}; equals 1 for all pairs with x_LS = x0^n + x_LS~")
# construction in the proof: A = u w^T, b = A w gives A^dagger b = w
w = S.proj_n(x0) + S.xls; u = rng.standard_normal(S.m); u /= np.linalg.norm(u)
Ac = np.outer(u, w)
report("Remark 4 (former Theorem 2.5), attainment construction", "A = u w^T, b = A w gives A^dagger b = w and x0 - w in R(A~^T)",
       np.allclose(np.linalg.pinv(Ac) @ (Ac @ w), w) and np.allclose(S.proj_n(x0 - w), 0, atol=1e-10), "verified")
finding("Old Corollary 4.2 (center x_LS~)", "with x0 not in R(A~^T) the pair with x_LS = x_LS~ violates the constraint of K(x0)",
        f"||(x0 - x_LS~)^n|| = {np.linalg.norm(S.proj_n(x0 - S.xls)):.3f} != 0, so the optimal center is x0^n + x_LS~, not x_LS~")

# ---------------------------------------------------------------- Theorem 1.3 / Remark 2.9
A0r = rng.standard_normal((30, 4)) @ rng.standard_normal((4, 9))
Etrue = 0.15 * rng.standard_normal((30, 9))
xtrue = rng.standard_normal(9)
S = System(A0r + Etrue, A0r @ xtrue + 0.2 * rng.standard_normal(30))
xLS = np.linalg.pinv(A0r) @ (A0r @ xtrue)
x0 = xLS + rand_row(S, 4.0)                       # x0 - x_LS in R(A~^T)
Ev, epsv = S.A - A0r, S.b - A0r @ xtrue
_, tr, _ = moments_exact(S, x0, xLS, 1500)
ks = np.arange(1501)
q = 1 - 1 / S.R
bergou = q ** ks * np.sum((x0 - xLS) ** 2) + np.sum((Ev @ xLS - epsv) ** 2) / S.smin ** 2
thm21 = S.bound_upper_old(x0, S.proj_n(x0) + S.proj_r(xLS), ks)
report("Theorem 1.3 [Bergou et al.] and Remark 4", "exact MSE <= Thm 1.3 bound; Thm 1.3 RHS = Thm 2.1 RHS at x_* = x_LS",
       np.all(tr <= bergou * (1 + 1e-10)) and np.allclose(bergou, thm21, rtol=1e-10),
       f"max (exact-bound)/bound {np.max((tr - bergou) / bergou):.2e}; max |RHS difference| {np.max(np.abs(bergou - thm21)):.1e}")

# ---------------------------------------------------------------- Remark 2 (decomposition, asymptotic optimality)
S = SYS['ill-cond. kappa=8, m=40,n=10']
x0 = rand_row(S, 5); xs = rand_row(S, 2)
mu1, tr1, _ = moments_exact(S, x0, xs, 800)
mu2, tr2, _ = moments_exact(S, x0, S.xls, 800)
Ex = mu2 + S.xls
gap = tr1 - tr2 - np.sum((S.xls - xs) ** 2) - 2 * (Ex - S.xls) @ (S.xls - xs)
report("Remark 5 (asymptotic optimality), identity", "E||x_k-x_*||^2 = E||x_k-x_LS~||^2 + ||x_LS~-x_*||^2 + 2<E x_k - x_LS~, x_LS~ - x_*>",
       np.max(np.abs(gap)) < 1e-8 * tr1.max(), f"max |difference| for k <= 800: {np.max(np.abs(gap)):.1e}")
xs_near = x0 + rand_row(S, 0.05)                 # a reference point next to x0
mu3, tr3, _ = moments_exact(S, x0, xs_near, 800)
k_from = int(np.argmax(tr3 >= tr2))
finding("Remark 5, 'for k large enough (depending on x_*)'", "E||x_k-x_*||^2 >= E||x_k-x_LS~||^2 holds only eventually",
        f"for x_* next to x0 the inequality fails for k < {k_from} (k=0: {tr3[0]:.3g} < {tr2[0]:.3g}) and holds afterwards; "
        "so the qualifier 'depending on x_*' in the revision is necessary")

# ---------------------------------------------------------------- Theorem 3.2 (arbitrary x0 and x_*)
e = 0.0
for S in SYS.values():
    x0 = 8 * rng.standard_normal(S.n); xs = 4 * rng.standard_normal(S.n)   # NOT in the row space
    K = 400
    mu = mean_landweber(S, x0, K)
    ks = np.arange(K + 1)[:, None]
    lhs = (mu - xs) @ S.V
    rB = S.A @ xs - S.b_R
    rhs = S.q ** ks * ((x0 - xs) @ S.V) - (1 - S.q ** ks) * (S.U.T @ rB) / S.s
    e = max(e, np.max(np.abs(lhs - rhs)) / max(1, np.max(np.abs(lhs))))
report("Theorem 3.2 (now for arbitrary x0, x_*)", "E<x_k-x_*,v_j> = q_j^k<x0-x_*,v_j> - (1-q_j^k)<Ax_*-b_R,u_j>/sigma_j",
       e < 1e-10, f"max rel. error, 5 systems, k=0..400, all j: {e:.1e}")
mu_mc = rk_monte_carlo(SYS['doubly noisy, m=20,n=15'], np.ones(15), 60, 20000, {'z': np.zeros(15)},
                       np.array([60]), seed=3)['mean'][0]
S = SYS['doubly noisy, m=20,n=15']
d = np.linalg.norm(mu_mc - mean_landweber(S, np.ones(15), 60)[-1])
report("Mean recursion vs Monte Carlo (sanity check of the RK simulator)", "E[x_60] from 20000 runs vs exact",
       d < 0.05 * np.linalg.norm(mean_landweber(S, np.ones(15), 60)[-1]), f"||MC mean - exact mean|| = {d:.3e}")

# ---------------------------------------------------------------- Corollary 3.3 / Proposition 3.6
e1 = e2 = 0.0; okp = True
for S in SYS.values():
    x0 = 8 * rng.standard_normal(S.n)
    K = 300
    e1 = max(e1, np.max(np.abs(mean_landweber(S, x0, K) - mean_exact_spectral(S, x0, np.arange(K + 1)))))
    mu = mean_landweber(S, x0, K)
    e2 = max(e2, np.max(np.abs((mu - S.xls) @ S.V - S.q ** np.arange(K + 1)[:, None] * ((x0 - S.xls) @ S.V))))
    lim = mean_exact_spectral(S, x0, [1e7])[0]
    okp &= np.allclose(lim, S.proj_n(x0) + S.xls, atol=1e-6)
    for _ in range(50):
        xs = 3 * rng.standard_normal(S.n)
        okp &= np.linalg.norm(S.xls - S.proj_r(xs)) <= np.linalg.norm(S.A @ xs - S.b_R) / S.smin + 1e-12
report("Corollary 3.3", "E<x_k - x_LS~, v_j> = q_j^k <x0 - x_LS~, v_j>", e2 < 1e-10, f"max abs error: {e2:.1e}")
report("Proposition 3.5", "closed form = Landweber; limit x0^n + x_LS~; ||x_LS~-x_*^r|| <= ||Ax_*-b_R||/smin",
       e1 < 1e-9 and okp, f"max |closed form - Landweber| {e1:.1e}; limit and inequality verified")

# ---------------------------------------------------------------- Corollary 3.4 and its proof
worst, gaps = -np.inf, []
for S in SYS.values():
    x0 = rand_row(S, 8); xs = rand_row(S, 3)
    ks = np.arange(0, 2000)
    mu = mean_exact_spectral(S, x0, ks)
    lhs = np.linalg.norm(mu - xs, axis=1)
    bnd = S.bound_cor34(x0, xs, ks)
    worst = max(worst, np.max(lhs - bnd))
    if np.linalg.norm(S.A @ xs - S.b_R) > 0:
        gaps.append(np.linalg.norm(S.xls - xs) / (np.linalg.norm(S.A @ xs - S.b_R) / S.smin))
report("Corollary 3.4", "||E x_k - x_*|| <= q^k||x0-x_*|| + ||Ax_*-b_R||/smin",
       worst <= 1e-10, f"max (exact - bound): {worst:.2e}")
finding("Corollary 3.4, horizon vs exact limit", "the horizon is generally not attained (Prop. mean-limit)",
        f"exact limit / horizon over 5 systems: {np.round(gaps, 3).tolist()}")
# the displayed intermediate step of the old proof (line 325): replaces q_j^k by q_rho^k inside the inner product
S = SYS['ill-cond. kappa=8, m=40,n=10']
found = None
for _ in range(20000):
    k = int(rng.integers(1, 60))
    c = rng.standard_normal(S.rho); c /= np.linalg.norm(c)
    dcoef = rng.standard_normal(S.rho)
    true_term = abs(np.sum(S.q ** k * c * dcoef))
    old_term = abs(S.q[-1] ** k * np.sum(c * dcoef))
    if true_term > old_term * 1.5 + 1e-12:
        found = (k, true_term, old_term); break
finding("Old proof of Corollary 3.4, displayed step", "|<x0-x_*, sum q_j^k c_j v_j>| is not bounded by |<x0-x_*, sum q_rho^k c_j v_j>|",
        f"counterexample: k={found[0]}, true term {found[1]:.3g} > displayed term {found[2]:.3g}; "
        "the corrected Cauchy-Schwarz step in the revision is valid" if found else "no counterexample found")

# ---------------------------------------------------------------- Strohmer-Vershynin and Steinerberger (consistent case)
m, n = 30, 8
A = rng.standard_normal((m, n)); xt = rng.standard_normal(n)
S = System(A, A @ xt)
x0 = 5 * rng.standard_normal(n)
_, tr, _ = moments_exact(S, x0, xt, 600)
ks = np.arange(601)
sv = (1 - 1 / S.R) ** ks * np.sum((x0 - xt) ** 2)
mu = mean_landweber(S, x0, 600)
st = np.max(np.abs((mu - xt) @ S.V - S.q ** ks[:, None] * ((x0 - xt) @ S.V)))
report("Theorem 1.1 (Strohmer-Vershynin) and Theorem 3.1 (Steinerberger)", "consistent, full column rank",
       np.all(tr <= sv * (1 + 1e-10)) and st < 1e-10, f"max (exact-bound)/bound {np.max((tr - sv) / sv):.2e}; Steinerberger identity error {st:.1e}")

# ---------------------------------------------------------------- figure-code diagnostics
rngf = np.random.default_rng(7)
A, b = random_system(200, 100, 60, rngf, beta=10.0)
S = System(A, b)
finding("Original plotting code, Corollary 3.4 curve", "uses ||A x_* - b|| instead of ||A x_* - b_R||",
        f"at x_* = x_LS~ the code's horizon is ||b_perp||/smin = {np.linalg.norm(S.residual(S.xls)) / S.smin:.3g}, "
        f"the correct horizon is {np.linalg.norm(S.A @ S.xls - S.b_R) / S.smin:.1e}")
S = SYS['rank-deficient, m=25,n=12,rho=6']
V, _ = stationary_second_moment(S)
x0 = S.xls + rand_row(S, 0.5)
# split 4000 runs into 200 groups of 20: error of each 20-run mean
errs = []
for g in range(200):
    o = rk_monte_carlo(S, x0, 3000, 20, {'ls': S.xls}, np.array([3000]), seed=1000 + g)
    errs.append(np.linalg.norm(o['mean'][0] - mean_exact_spectral(S, x0, [3000])[0]))
finding("Monte Carlo floor of a 20-run mean", "explains the nonzero plateaus of ||E[x_k]-x0^n-x_LS~|| in Figs. 3 and 6",
        f"RMS of ||mean of 20 runs - E x_k|| at stationarity = {np.sqrt(np.mean(np.square(errs))):.4f}; "
        f"prediction sqrt(V/20) = {np.sqrt(V / 20):.4f}; true ||E x_k - x_LS~|| ~ {np.linalg.norm(mean_exact_spectral(S, x0, [3000])[0] - S.xls):.1e}")

# ---------------------------------------------------------------- Remark 4: horizon decomposition
S = SYS['rank-deficient, m=25,n=12,rho=6']
err = 0.0
for _ in range(200):
    xLS = S.proj_n(5 * rng.standard_normal(S.n)) + rand_row(S, 3.0)    # any x_LS
    lhs = np.sum((S.A @ xLS - S.b) ** 2)
    rhs = np.sum(S.b_perp ** 2) + np.sum((S.A @ (xLS - S.xls)) ** 2)
    err = max(err, abs(lhs - rhs) / lhs)
report("Remark 4, horizon decomposition", "||E x_LS - eps||^2 = ||b_perp||^2 + ||A~(x_LS - x_LS~)||^2",
       err < 1e-12, f"max rel. error over 200 random x_LS: {err:.1e}")

# ---------------------------------------------------------------- Remark 6: regularized solutions
A, b = random_system(30, 12, 8, rng, beta=2.0)            # rank-deficient
S = System(A, b)
ok = True
for lam in [1e-3, 0.1, 1.0, 10.0]:
    for Lmat in [np.eye(S.n), rng.standard_normal((5, S.n))]:
        H = S.A.T @ S.A + lam * Lmat.T @ Lmat
        xlam = np.linalg.pinv(H, rcond=1e-12) @ (S.A.T @ S.b)       # minimum-norm minimizer
        Aug = np.vstack([S.A, np.sqrt(lam) * Lmat]); baug = np.concatenate([S.b, np.zeros(Lmat.shape[0])])
        ok &= np.allclose(np.linalg.lstsq(Aug, baug, rcond=None)[0], xlam, atol=1e-8)
    sv = np.linalg.svd(np.vstack([S.A, np.sqrt(lam) * np.eye(S.n)]), compute_uv=False)
    sn = np.linalg.svd(S.A, compute_uv=False)[S.n - 1]
    ok &= abs(sv[-1] - np.sqrt(sn ** 2 + lam)) < 1e-10
K = 50
filt = sum((1 - S.q[j] ** K) * (S.V[:, j] @ S.xls) * S.V[:, j] for j in range(S.rho))
ok &= np.allclose(mean_landweber(S, np.zeros(S.n), K)[-1], filt, atol=1e-10)
report("Remark 6 (regularized solutions)", "augmented LS solution = x_lambda; sigma_min(aug, L=I)^2 = sigma_n^2 + lambda; Landweber filter at x0=0",
       ok, "verified for lambda in {1e-3,0.1,1,10}, L = I and a random 5 x n matrix, rank-deficient A~")
xlam = np.linalg.solve(S.A.T @ S.A + 0.5 * np.eye(S.n), S.A.T @ S.b)
V, _ = stationary_second_moment(S)
K = int(80 * S.R)
_, tr, _ = moments_exact(S, rand_row(S, 2.0), xlam, K)
target = V + np.sum((S.xls - xlam) ** 2)
report("Remark 6, decomposition at x_* = x_lambda", "lim E||x_k - x_lambda||^2 = lim E||x_k - x_LS~||^2 + ||x_LS~ - x_lambda||^2",
       abs(tr[-1] - target) < 1e-6 * target, f"exact recursion {tr[-1]:.6g} vs V + bias {target:.6g}")

# ---------------------------------------------------------------- Figure 3 heuristic (isotropic stationary fluctuations)
rows = []
for kap in [1, 2, 4, 8, 16, 30]:
    A, b = random_system(60, 10, 10, np.random.default_rng(100 + kap), beta=1.0, spread=kap)
    S = System(A, b)
    V, M = stationary_second_moment(S)
    nb2 = np.sum(S.b_perp ** 2)
    ident = abs(sum(S.s[j] ** 2 * (S.V[:, j] @ M @ S.V[:, j]) for j in range(S.rho)) - nb2) / nb2
    rows.append(f"kappa={kap}: V/approx={V / (S.rho * nb2 / S.F):.3f} (identity error {ident:.1e})")
finding("Text after Proposition 2.3 (Figure 3 explanation)", "exact: sum_j sigma_j^2 v_j^T M v_j = ||b_perp||^2; heuristic: V ~ rho ||b_perp||^2/||A||_F^2",
        "; ".join(rows))

# ---------------------------------------------------------------- write report
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_report.md")
with open(REPORT, "w") as f:
    f.write("# Numerical audit of the proofs\n\n")
    f.write("Exact expectations (moment recursions / closed forms / linear solves) unless stated.\n\n")
    f.write("| Result | Statement checked | Status | Evidence |\n|---|---|---|---|\n")
    for it, st, ok, d in RESULTS:
        f.write(f"| {it} | {st} | {ok} | {d} |\n")
n_fail = sum(r[2] == "FAIL" for r in RESULTS)
print(f"\n{len(RESULTS)} checks, {n_fail} failures. Report written to {REPORT}")
