# Scripts for the figures and the numerical audit

| File | Purpose |
|---|---|
| `rk_core.py` | RK simulator (vectorized over independent runs) and exact moment computations: the closed form / Landweber recursion for `E[x_k]`, the exact recursion for `E[z_k z_k^T]`, and the exact stationary second moment |
| `make_figures.py` | all figures of the paper, written to `figures/` (or to the folder in the environment variable `RK_FIG_OUT`) |
| `audit_proofs.py` | checks every result of the paper numerically, with exact expectations; writes `audit_report.md` |

Run from the repository root:

```
python python/make_figures.py all                 # ~15 min; the LIBSVM job fig7_8 takes ~6 min
python python/make_figures.py fig1 fig9_10        # any subset of: fig1 fig2_3_new fig4_5 fig6 fig7_8 fig9_10
python python/make_figures.py fig4_5 --quick      # low-quality preview, not for the paper
python python/make_figures.py fig7_8 --data DIR   # LIBSVM CSV files in another folder
python python/audit_proofs.py
```

The LIBSVM CSV files are read from `data/` if that folder exists in the working directory, and otherwise from the repository root.

Job names follow the figure numbers of the current paper. The plots contain no theorem or equation numbers; the captions in the paper give them.

`fig2_3_new` also writes two figures that are not in the paper: `fig_reference_landscape.png` (asymptotic error as a function of the reference point) and `fig_mc_floor.png` (Monte Carlo error of an N-run average of the iterates).

Result numbers in `audit_proofs.py` and `audit_report.md` follow the current manuscript (Lemma 2.1, Theorem 2.2, Remarks 1-7, Proposition 2.3, Corollary 2.4, Theorem 3.2, Corollaries 3.3-3.4, Proposition 3.5).
