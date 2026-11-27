"""
make_figures.py -- regenerates every figure of "Where Have All the Kaczmarz Iterates Gone?"
(elsarticle version; job names follow the CURRENT figure numbers).

Jobs (python make_figures.py <job> ...), output in figures/
  fig1        Fig. 1      2D paths and circles          2d_circles.png, 2d_circles2.png
  fig2_3_new  Figs. 2-3   new figures                   fig_not_pathwise.png (Fig. 2),
                                                        fig_sharpness_spread.png (Fig. 3),
                                                        + fig_reference_landscape.png, fig_mc_floor.png
                                                          (not used in the paper)
  fig4_5      Figs. 4-5   synthetic noisy systems       comparing_bounds7_noisy_{small,large}.png (Fig. 4),
                                                        comparing_bounds7_noisy_{small,large}_xls.png (Fig. 5)
  fig6        Fig. 6      homogeneous system            comparing_bounds_hom_{low,full}.png
  fig7_8      Figs. 7-8   LIBSVM data (needs data/)     {a1a,w1a,dna,mush}_general4.png (Fig. 7),
                                                        {a1a,w1a,dna,mush}_xls_tld4.png (Fig. 8)
  fig9_10     Figs. 9-10  Theorem 3.2                   Thm3-2_SingularVectors.png (Fig. 9),
                                                        Thm3-2_xls_SingularVectors.png (Fig. 10)
  all         everything

Fixes relative to the original notebooks
  * The bound on the mean (Corollary 3.4) uses ||A x_* - b_R|| (the notebooks used ||A x_* - b||).
  * E[x_k] is computed EXACTLY (closed form of Prop. 3.5 = Landweber recursion), not as a
    20-run average; the 20-run average is shown as a thin gray curve in Figs. 5 and 8 to
    explain the old plateaus.
  * Theorem 2.2 is plotted with its (1-q^k) factor, together with its lower bound (2.3).
  * Plots contain no theorem or equation numbers; the captions in the paper give them.
  * Fig. 6 (left) now really uses a rank-deficient matrix.
  * Figs. 9-10 plot (b)-(c) as one curve against the Monte Carlo average (a).

Usage:  python make_figures.py [all | fig1 fig2_3_new fig4_5 fig6 fig7_8 fig9_10] [--quick] [--data DIR]
"""
import sys, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rk_core import (System, rk_monte_carlo, record_grid, mean_exact_spectral,
                     stationary_second_moment, random_system)

QUICK = "--quick" in sys.argv
if "--data" in sys.argv:
    DATA = sys.argv[sys.argv.index("--data") + 1]
elif os.path.isdir("data"):
    DATA = "data"
else:   # GitHub layout: CSV files in the repository root, this script in python/
    DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.environ.get("RK_FIG_OUT", "figures")
os.makedirs(OUT, exist_ok=True)
SCALE = 0.05 if QUICK else 1.0
RUNS = 20 if QUICK else 100

C = dict(up="#e41a1c", lo="#ff7f00", cor="#4daf4a", mse="#377eb8", mean="#984ea3", mc20="#7f7f7f")
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.5,
                     "legend.fontsize": 9.5, "savefig.dpi": 200, "savefig.bbox": "tight"})
LEG = dict(up="upper bound (square root)", lo="lower bound (square root)",
           cor="bound on the mean")


def it(n):
    return max(200, int(n * SCALE))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# =====================================================================================
def bound_panel(ax, S, x0, xs, n_iter, title, show_mc20=False, seed=0):
    """MSE (Monte Carlo) and error of the exact mean, with the three bounds, centered at
    c = x0^n + xs^r (the general form of Remark 2.4)."""
    c = S.proj_n(x0) + S.proj_r(xs)
    rec = record_grid(n_iter, 500)
    mc = rk_monte_carlo(S, x0, n_iter, RUNS, {"c": c}, rec, seed=seed,
                        keep_runs_mean=(20,) if show_mc20 else ())
    ks = rec.astype(float)
    mean_err = np.linalg.norm(mean_exact_spectral(S, x0, ks) - c, axis=1)
    ax.plot(ks, np.sqrt(S.bound_upper(x0, xs, ks)), color=C["up"], ls="-.", lw=2.2, label=LEG["up"])
    ax.plot(ks, np.sqrt(S.bound_lower(x0, xs, ks)), color=C["lo"], ls=":", lw=2.2, label=LEG["lo"])
    ax.plot(ks, S.bound_cor34(x0, xs, ks), color=C["cor"], ls="--", lw=2.2, label=LEG["cor"])
    ax.plot(ks, np.sqrt(mc["mse"]["c"]), color=C["mse"], lw=2, marker="^", markevery=60, ms=6,
            label=r"$\sqrt{\mathbb{E}\|x_k-x_0^n-x_*^r\|^2}$" + f" ({RUNS} runs)")
    ax.plot(ks, np.maximum(mean_err, 1e-30), color=C["mean"], lw=2, marker="x", markevery=70, ms=7,
            label=r"$\|\mathbb{E}[x_k]-x_0^n-x_*^r\|$ (exact)")
    if show_mc20:
        ax.plot(ks, mc["meanN"][(20, "c")], color=C["mc20"], lw=1, alpha=0.8,
                label="same, estimated by a 20-run average")
    ax.set_yscale("log")
    ymin = min(np.sqrt(S.bound_lower(x0, xs, ks)).min(), np.sqrt(mc["mse"]["c"]).min()) / 10
    if show_mc20:
        ymin = min(ymin, mc["meanN"][(20, "c")].min() / 3)
    ax.set_ylim(bottom=ymin)
    ax.set_xlim(0, n_iter)
    ax.set_xlabel("iteration $k$")
    ax.set_title(title, fontsize=11)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(3, 3))
    return mc


# =====================================================================================
def fig1():
    log("Fig. 1: 2D paths and circles")
    rng = np.random.default_rng(1)
    configs = [
        dict(A=np.array([[2.3, -1], [1.3, 1.3], [-1.5, 3]]), b=np.array([0.6, 10, 1]), x0=np.array([-2.0, 5.0]),
             refs=[np.array([1.68, 2.78]), np.array([2.95, 1.48]), np.array([0.0, 2.4])], lim=((-4, 6.5), (-2, 7)),
             fname="2d_circles.png", n_path=60, title=r"rank$(\widetilde A)=2$"),
        dict(A=np.array([[0.06, 0.18], [0.1, 0.3], [-0.2, -0.6]]), b=np.array([1, 2.5, 3.0]), x0=np.array([0.0, 60.0]),
             refs=[np.array([-40.0, 40]), np.array([-20.0, 20]), np.array([30.0, -30])], lim=((-85, 65), (-50, 80)),
             fname="2d_circles2.png", n_path=40, title=r"rank$(\widetilde A)=1$, $x_0\notin\mathcal{R}(\widetilde A^\top)$"),
    ]
    for cf in configs:
        S = System(cf["A"], cf["b"])
        x0 = cf["x0"]
        mc = rk_monte_carlo(S, x0, it(200000) + 3000, 1, {"z": np.zeros(2)}, np.array([1]), seed=3,
                            keep_samples=(3000, 10))
        cloud = mc["samples"]
        path = rk_monte_carlo(S, x0, cf["n_path"], 1, {"z": np.zeros(2)}, np.array([1]), seed=4,
                              keep_samples=(0, 1))["samples"]
        path = np.vstack([x0, path])
        Vst, _ = stationary_second_moment(S)
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        yy = np.linspace(-200, 200, 3)
        for i, col in enumerate(["blue", "red", "green"]):
            a = S.A[i]
            if abs(a[0]) > 1e-12:
                ax.plot((S.b[i] - a[1] * yy) / a[0], yy, c=col, lw=1.2, zorder=2)
        ax.scatter(cloud[:, 0], cloud[:, 1], s=5, c="0.3", alpha=0.25, zorder=1, lw=0,
                   label="iterates for large $k$ (one run)")
        ax.plot(path[:, 0], path[:, 1], c="dimgrey", ls="--", lw=0.9, zorder=3)
        ax.scatter(*x0, c="dimgrey", zorder=4); ax.annotate(r"$x_0$", x0, xytext=(-14, 4), textcoords="offset points")
        cols = ["orange", "dodgerblue", "magenta"]
        for xr, col, nm in zip([S.xls] + cf["refs"], ["black"] + cols, [r"$\widetilde x_{LS}$", "$x^1$", "$x^2$", "$x^3$"]):
            cen = S.proj_n(x0) + S.proj_r(xr)
            rad = np.linalg.norm(S.residual(xr)) / S.smin
            ax.add_patch(plt.Circle(cen, rad, fill=False, color=col, lw=1.6, zorder=3))
            ax.scatter(*cen, color=col, marker="*", s=70, zorder=4)
            ax.annotate(nm, cen, xytext=(5, 4), textcoords="offset points", color=col)
        cen = S.proj_n(x0) + S.xls
        ax.add_patch(plt.Circle(cen, np.sqrt(Vst), fill=False, color="black", ls=":", lw=1.6, zorder=3))
        r_star = np.linalg.norm(S.b_perp) / S.smin
        frac = np.mean(np.linalg.norm(cloud - cen, axis=1) > r_star)
        ax.plot([], [], c="black", lw=1.6, label=r"smallest ball, radius $\|\widetilde b_\perp\|/\widetilde\sigma_{\min}$")
        ax.plot([], [], c="black", ls=":", lw=1.6, label=r"radius $\sqrt{V}$, exact limiting RMS distance")
        ax.set_aspect("equal"); ax.set_xlim(*cf["lim"][0]); ax.set_ylim(*cf["lim"][1])
        ax.set_title(cf["title"] + f";  {100 * frac:.1f}% of late iterates outside the smallest ball", fontsize=10)
        ax.legend(loc="lower left", fontsize=8.5)
        fig.savefig(os.path.join(OUT, cf["fname"])); plt.close(fig)


# =====================================================================================
def fig4_5():
    log("Figs. 4-5: synthetic noisy systems, random reference point and x_LS~")
    m, n, r = 1000, 500, 300
    for beta, n_iter, tag in [(10.0, it(450000), "small"), (1e4, it(120000), "large")]:
        rng = np.random.default_rng(10 if beta == 10 else 11)
        A, b = random_system(m, n, r, rng, beta=beta)
        S = System(A, b)
        x0 = 40 * rng.standard_normal(n)
        xs = rng.standard_normal(n)
        for xref, fname, show20, lbl in [(xs, f"comparing_bounds7_noisy_{tag}.png", False, "random $x_*$"),
                                          (S.xls, f"comparing_bounds7_noisy_{tag}_xls.png", True, r"$x_*=\widetilde x_{LS}$")]:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            bound_panel(ax, S, x0, xref, n_iter,
                        f"m={m}, n={n}, rank={S.rho}, $\\beta$={beta:g}, {lbl}", show_mc20=show20, seed=2)
            ax.legend(loc="upper right")
            fig.savefig(os.path.join(OUT, fname)); plt.close(fig)
            log("   saved", fname)


# =====================================================================================
def fig6():
    log("Fig. 6: homogeneous systems, x_* = smallest right singular vector")
    for rank, fname in [(150, "comparing_bounds_hom_low.png"), (300, "comparing_bounds_hom_full.png")]:
        rng = np.random.default_rng(20 + rank)
        # full rank: a plain Gaussian matrix (a product of two Gaussian factors is far worse
        # conditioned, so RK does not reach the horizon in 1.4e5 steps)
        A = (rng.standard_normal((1000, rank)) @ rng.standard_normal((rank, 300)) if rank < 300
             else rng.standard_normal((1000, 300)))
        S = System(A, np.zeros(1000))
        x0 = 20 * rng.standard_normal(300)
        xs = S.V[:, -1]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        bound_panel(ax, S, x0, xs, it(140000),
                    f"$\\widetilde Ax=0$, m=1000, n=300, rank={S.rho}, $x_*=\\widetilde v_\\rho$", seed=3)
        ax.set_ylim(bottom=0.3)
        ax.legend(loc="upper right")
        fig.savefig(os.path.join(OUT, fname)); plt.close(fig)
        log("   saved", fname)


# =====================================================================================
def load_libsvm(name):
    import pandas as pd
    d = pd.read_csv(os.path.join(DATA, name), header=None).values
    return d[:, :-1].astype(float), d[:, -1].astype(float)


def fig7_8():
    log("Figs. 7-8: LIBSVM data")
    sets = [("a1a.csv", "a1a", 800000), ("w1a.csv", "w1a", 1400000),
            ("dna.scale.csv", "dna", 35000), ("mushrooms.csv", "mush", 2500000)]
    for fn, tag, n_iter in sets:
        A, b = load_libsvm(fn)
        S = System(A, b)
        rng = np.random.default_rng(sum(map(ord, tag)))
        x0 = 40 * rng.standard_normal(S.n)
        xs = rng.standard_normal(S.n)
        for xref, fname, show20, lbl in [(xs, f"{tag}_general4.png", False, "random $x_*$"),
                                          (S.xls, f"{tag}_xls_tld4.png", True, r"$x_*=\widetilde x_{LS}$")]:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            global RUNS
            keep = RUNS
            RUNS = min(RUNS, 50)
            bound_panel(ax, S, x0, xref, it(n_iter), f"{tag}: m={S.m}, n={S.n}, rank={S.rho}, {lbl}",
                        show_mc20=show20, seed=5)
            RUNS = keep
            ax.legend(loc="upper right", fontsize=8.5)
            fig.savefig(os.path.join(OUT, fname)); plt.close(fig)
            log("   saved", fname)


# =====================================================================================
def projections_mc(S, x0, c, J, n_iter, runs, every, seed):
    """Run-mean and run-std of <x_k - c, v_j> for j in J."""
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(S.p); cdf[-1] = 1
    A, b, An = S.A, S.b, S.A / S.rn2[:, None]
    X = np.tile(x0, (runs, 1))
    Vj = S.V[:, J]
    ks, mean, std = [0], [((X - c) @ Vj).mean(0)], [((X - c) @ Vj).std(0)]
    for k in range(1, n_iter + 1):
        I = np.searchsorted(cdf, rng.random(runs))
        X += ((b[I] - np.einsum("ij,ij->i", A[I], X)) / 1.0)[:, None] * An[I]
        if k % every == 0:
            P = (X - c) @ Vj
            ks.append(k); mean.append(P.mean(0)); std.append(P.std(0))
    return np.array(ks), np.array(mean), np.array(std)


def fig9_10():
    log("Figs. 9-10: Theorem 3.2 along right singular vectors")
    rng = np.random.default_rng(30)
    m, n, r = 1000, 200, 100
    A = rng.standard_normal((m, r)) @ rng.standard_normal((r, n))
    S = System(A, rng.standard_normal(m))
    x0 = 20 * rng.standard_normal(n)
    J = sorted(rng.choice(S.rho - 1, 5, replace=False).tolist()) + [S.rho - 1]
    n_iter = it(10000)
    for xs, fname_pre, lbl in [(10 * rng.standard_normal(n), "Thm3-2_SingularVector_", "random $x_*$"),
                               (S.xls, "Thm3-2_xls_SingularVector_", r"$x_*=\widetilde x_{LS}$")]:
        c = S.proj_n(x0) + S.proj_r(xs)
        ks, mean, std = projections_mc(S, x0, c, J, n_iter, RUNS, 10, seed=7)
        rB = S.A @ xs - S.b_R
        fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.4))
        for ax, jj, col in zip(axs.ravel(), J, range(len(J))):
            qj = S.q[jj]
            bq = qj ** ks * ((x0 - xs) @ S.V[:, jj])
            cq = (1 - qj ** ks) * (S.U[:, jj] @ rB) / S.s[jj]
            ax.fill_between(ks, mean[:, col] - std[:, col], mean[:, col] + std[:, col], color=C["mse"], alpha=0.18)
            ax.plot(ks, mean[:, col], color=C["mse"], lw=1.8, label=f"(a), average of {RUNS} runs")
            ax.plot(ks, bq - cq, color="black", ls="--", lw=1.6, label="(b) $-$ (c)")
            ax.plot(ks, bq, color=C["up"], ls="-.", lw=1, alpha=0.6, label="(b)")
            ax.plot(ks, -cq, color=C["cor"], ls=":", lw=1, alpha=0.8, label="$-$(c)")
            ax.set_title(r"$\widetilde v_{%d}$" % (jj + 1))
            ax.ticklabel_format(style="sci", axis="x", scilimits=(3, 3))
        axs[0, 0].legend(fontsize=8.5)
        for ax in axs[1]:
            ax.set_xlabel("iteration $k$")
        fig.suptitle(f"m={m}, n={n}, rank={S.rho}, {lbl}", fontsize=12)
        fig.tight_layout()
        fname = fname_pre[:-1] + "s.png"
        fig.savefig(os.path.join(OUT, fname)); plt.close(fig)
        log("   saved", fname)


# =====================================================================================
def fig2_3_new():
    log("Figs. 2-3 (new figures) and two extra figures")
    # ---- N1: exact limiting MSE vs two-sided bounds as the singular values spread
    rng = np.random.default_rng(40)
    kappas = np.geomspace(1, 30, 13)
    vals, iso = [], []
    for kap in kappas:
        row, irow = [], []
        for t in range(8):
            A, b = random_system(60, 10, 10, rng, beta=1.0, spread=kap)
            S = System(A, b)
            V, _ = stationary_second_moment(S)
            row.append(V * S.smin ** 2 / np.sum(S.b_perp ** 2))
            irow.append(S.rho * S.smin ** 2 / S.F)          # rho ||b_perp||^2/||A||_F^2, normalized
        vals.append(row); iso.append(irow)
    vals, iso = np.array(vals), np.array(iso)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.fill_between(kappas, vals.min(1), vals.max(1), color=C["mse"], alpha=0.2)
    ax.plot(kappas, vals.mean(1), color=C["mse"], lw=2, marker="o",
            label=r"exact $\lim_k\mathbb{E}\|x_k-\widetilde x_{LS}\|^2$ (8 random systems)")
    ax.plot(kappas, np.ones_like(kappas), color=C["up"], ls="-.", lw=2, label="upper horizon")
    ax.plot(kappas, 1 / kappas ** 2, color=C["lo"], ls=":", lw=2, label="lower horizon")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa=\widetilde\sigma_1/\widetilde\sigma_{\min}$")
    ax.set_ylabel(r"limit $\times\ \widetilde\sigma_{\min}^2/\|\widetilde b_\perp\|^2$")
    ax.plot(kappas, iso.mean(1), color="k", ls="--", lw=1.6,
            label=r"isotropic approximation $\rho\|\widetilde b_\perp\|^2/\|\widetilde A\|_F^2$")
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(OUT, "fig_sharpness_spread.png")); plt.close(fig)
    log("   saved fig_sharpness_spread.png")

    # ---- N2: asymptotic MSE as a function of the reference point
    rng = np.random.default_rng(41)
    A, b = random_system(60, 10, 10, rng, beta=1.0, spread=5)
    S = System(A, b)
    V, _ = stationary_second_moment(S)
    nb2 = np.sum(S.b_perp ** 2)
    ts = np.linspace(-1.5, 1.5, 301)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, j, nm in [(axs[0], S.rho - 1, r"$d=\widetilde v_\rho$ (smallest $\widetilde\sigma$)"),
                      (axs[1], 0, r"$d=\widetilde v_1$ (largest $\widetilde\sigma$)")]:
        sd = S.s[j]
        exact = V + ts ** 2
        ax.plot(ts, np.sqrt(exact), color=C["mse"], lw=2.4, label=r"exact $\lim_k(\mathbb{E}\|x_k-x_*\|^2)^{1/2}$")
        ax.plot(ts, np.sqrt((nb2 + ts ** 2 * sd ** 2) / S.smin ** 2), color=C["up"], ls="-.", lw=2,
                label="upper horizon")
        ax.plot(ts, np.sqrt((nb2 + ts ** 2 * sd ** 2) / S.smax ** 2), color=C["lo"], ls=":", lw=2,
                label="lower horizon")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel(r"$t$, reference point $x_*=\widetilde x_{LS}+t\,d$")
        ax.set_title(nm, fontsize=11)
    axs[0].set_yscale("log")
    axs[0].legend(loc="upper center", fontsize=9)
    fig.suptitle(r"Both the bound and the true asymptotic MSE are minimized at $x_*=\widetilde x_{LS}$",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_reference_landscape.png")); plt.close(fig)
    log("   saved fig_reference_landscape.png")

    # ---- N3: iterates are not confined to the ball: stationary tail vs Markov, t >= 1 only.
    # Systems with equal singular values (kappa = 1) of growing size, and the 2D example of Fig. 1.
    # (For spread singular values, e.g. 200x50 with kappa = 20, no late iterate leaves the ball.)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    systems = [("2D example of Fig. 1 (left)", System(np.array([[2.3, -1], [1.3, 1.3], [-1.5, 3]]), np.array([0.6, 10, 1]))),
               (r"$40\times10$, equal singular values", System(*random_system(40, 10, 10, np.random.default_rng(44), beta=1.0, spread=1.0))),
               (r"$800\times200$, equal singular values", System(*random_system(800, 200, 200, np.random.default_rng(45), beta=1.0, spread=1.0)))]
    tgrid = np.linspace(1.0, 2.0, 300)
    fracs = []
    for (nm, S), col in zip(systems, [C["mse"], C["cor"], C["mean"]]):
        burn = int(max(5000, 40 * S.R))
        mc = rk_monte_carlo(S, S.xls, it(400000) + burn, 1, {"z": S.xls}, np.array([1]), seed=8,
                            keep_samples=(burn, 3))
        rstar = np.linalg.norm(S.b_perp) / S.smin
        d = np.sort(np.linalg.norm(mc["samples"] - S.xls, axis=1) / rstar)
        tail = 1 - np.searchsorted(d, tgrid, side="left") / len(d)
        fracs.append(tail[0])
        ax.plot(tgrid, np.where(tail > 0, tail, np.nan), color=col, lw=2, label=nm)
    ax.plot(tgrid, 1 / tgrid ** 2, color="k", ls="--", lw=1.5, label=r"Markov bound $1/t^2$")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2); ax.set_xlim(1, 2)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$P(\|x_k-\widetilde x_{LS}\|\geq t\,\|\widetilde b_\perp\|/\widetilde\sigma_{\min})$, $k$ large")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig_not_pathwise.png")); plt.close(fig)
    log("   saved fig_not_pathwise.png; fraction outside the ball:", [round(float(f), 3) for f in fracs])
    # the spread case quoted in the caption
    S = System(*random_system(200, 50, 50, np.random.default_rng(42), beta=1.0, spread=20))
    mc = rk_monte_carlo(S, S.xls, it(400000) + 5000, 1, {"z": S.xls}, np.array([1]), seed=8, keep_samples=(5000, 3))
    out = np.mean(np.linalg.norm(mc["samples"] - S.xls, axis=1) >= np.linalg.norm(S.b_perp) / S.smin)
    log("   200x50, kappa=20: fraction outside the ball =", out)

    # ---- N4 (for the co-authors): Monte Carlo floor of an N-run average
    rng = np.random.default_rng(43)
    A, b = random_system(100, 30, 30, rng, beta=3.0, spread=4)
    S = System(A, b)
    V, _ = stationary_second_moment(S)
    x0 = S.xls + S.V @ rng.standard_normal(S.rho)
    K = 4000
    Ex = mean_exact_spectral(S, x0, [K])[0]
    Ns = np.array([5, 10, 20, 50, 100, 200, 500])
    rms = []
    for N in Ns:
        reps = 60 if not QUICK else 10
        e = []
        for g in range(reps):
            o = rk_monte_carlo(S, x0, K, int(N), {"z": S.xls}, np.array([K]), seed=1000 * int(N) + g)
            e.append(np.sum((o["mean"][0] - Ex) ** 2))
        rms.append(np.sqrt(np.mean(e)))
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.loglog(Ns, rms, "o-", color=C["mc20"], lw=2, label=r"RMS of $\|\frac{1}{N}\sum_{\mathrm{runs}}x_k-\mathbb{E}[x_k]\|$")
    ax.loglog(Ns, np.sqrt(V / Ns), "k--", lw=1.5, label=r"$\sqrt{V/N}$ (exact $V$)")
    ax.axhline(np.linalg.norm(Ex - S.xls) + 1e-16, color=C["mean"], lw=1.5,
               label=r"true $\|\mathbb{E}[x_k]-\widetilde x_{LS}\|$ = %.0e (off scale)" % np.linalg.norm(Ex - S.xls))
    ax.set_ylim(1e-3, 1)
    ax.set_xlabel("number of runs $N$")
    ax.set_title("Why the old plots of $\\|\\mathbb{E}[x_k]-\\widetilde x_{LS}\\|$ plateau", fontsize=11)
    ax.legend(fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig_mc_floor.png")); plt.close(fig)
    log("   saved fig_mc_floor.png")


# =====================================================================================
if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if not a.startswith("--") and a != DATA] or ["all"]
    bad = [w for w in which if w != "all" and w not in ("fig1", "fig2_3_new", "fig4_5", "fig6", "fig7_8", "fig9_10")]
    if bad:
        sys.exit(f"unknown job(s) {bad}; valid jobs: all fig1 fig2_3_new fig4_5 fig6 fig7_8 fig9_10 "
                 "(job names follow the current figure numbers)")
    jobs = dict(fig1=fig1, fig2_3_new=fig2_3_new, fig4_5=fig4_5, fig6=fig6, fig7_8=fig7_8, fig9_10=fig9_10)
    for name, f in jobs.items():
        if "all" in which or name in which:
            t0 = time.time(); f(); log(f"{name} done in {time.time() - t0:.0f}s")
