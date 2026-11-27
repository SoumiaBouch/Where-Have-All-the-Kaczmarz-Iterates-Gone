# Where Have All the Kaczmarz Iterates Gone?

This repository contains the code for the numerical results in the paper _Where Have All the Kaczmarz Iterates Gone?_

The real datasets (`a1a`, `w1a`, `dna`, `mushrooms`) are from [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/) and are included in this repository as CSV files.

## Figures of the paper: `python/`

All figures of the current version of the paper are produced by the scripts in `python/` (Python 3, numpy, scipy, matplotlib, pandas). Run them from the repository root:

```
python python/make_figures.py all          # all figures, written to figures/ (about 15 minutes)
python python/make_figures.py fig2_3_new   # any subset of the jobs below
python python/audit_proofs.py              # numerical check of every result of the paper (about 15 seconds)
```

| Job | Figure(s) | Output files in `figures/` |
|---|---|---|
| `fig1` | 1 | `2d_circles.png`, `2d_circles2.png` |
| `fig2_3_new` | 2, 3 | `fig_not_pathwise.png`, `fig_sharpness_spread.png` |
| `fig4_5` | 4, 5 | `comparing_bounds7_noisy_{small,large}.png`, `comparing_bounds7_noisy_{small,large}_xls.png` |
| `fig6` | 6 | `comparing_bounds_hom_{low,full}.png` |
| `fig7_8` | 7, 8 | `{a1a,w1a,dna,mush}_general4.png`, `{a1a,w1a,dna,mush}_xls_tld4.png` |
| `fig9_10` | 9, 10 | `Thm3-2_SingularVectors.png`, `Thm3-2_xls_SingularVectors.png` |

`--quick` gives a fast low-quality preview. See `python/README.md` for details.

The expectations are computed as follows:
- `E[x_k]` exactly, from the closed form of Proposition 3.5 (equivalently, the Landweber recursion);
- `E||x_k - x_*||^2` by averaging 100 independent runs (50 for the LIBSVM data);
- the limit `V = lim E||x_k - x_LS||^2` (Figure 3) exactly, by solving the stationary second-moment equation.

## Original notebooks

The Jupyter notebooks reproduce the experiments of the first version of the paper:

- `comparing_bounds_noisy.ipynb`: bounds for noisy linear systems;
- `evaluating_theorem_3-2.ipynb`: empirical validation of Theorem 3.2;
- `limitting_balls_2D.ipynb`: the two-dimensional examples.

They were corrected in this update (see `CHANGES.md`). The figures of the current paper are produced by `python/make_figures.py`, which uses different random draws, so the notebooks show the same behavior but not identical curves.
