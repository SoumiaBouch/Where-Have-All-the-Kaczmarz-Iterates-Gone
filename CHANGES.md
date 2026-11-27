# Changes in this update

## New
- `python/rk_core.py`, `python/make_figures.py`, `python/audit_proofs.py`, `python/audit_report.md`, `python/README.md`: the code for all figures of the current paper and a numerical check of every result.
- `figures/`: the 20 figure files of the current paper.
- `README.md`: rewritten for the new layout.

## Fixes to the original notebooks

Cell numbers count from 1, from the top of each notebook, as in Jupyter. Line numbers are within the cell. "Was" gives the line in the original notebook, "now" the line in the corrected one. All outputs were cleared, so the notebooks no longer show plots made with the old code.

### The two errors in `comparing_bounds_noisy.ipynb`

1. **The bound on the mean (Corollary 3.4) used the full right-hand side.** Cell 9 (`# computing the smallest non zero singular value of noisy_A`).
   - Was: line 10 defines `h` with `noisy_b`, and line 13 uses this `h` in `bound_cor`.
   - Now: lines 11-13 compute the projection `b_R` of `noisy_b` onto the column space of `noisy_A` and the horizon `h_cor = ||noisy_A @ x_star - b_R|| / sigma_min`. Line 16 uses `h_cor` in `bound_cor`.
   - With `x_star` equal to the least-squares solution, the corrected horizon is 0 (about 1e-13 in a test run), while the old curve levelled off at the same height as the Theorem 2.2 curve.
2. **`E[x_k]` was estimated by averaging 20 runs.** Cell 8 (`# computing the approximation errors`).
   - Was: line 3 sets `approx_error_norm` from `mean_iterates`, the 20-run average. Its plateau is Monte Carlo error of size about `sqrt(V/20)`.
   - Now: lines 3-16 compute `||E[x_k] - x_0^n - x_*^r||` exactly from the closed form of Proposition 3.5. In a test run it matches `rk_core.py` to about 3e-16 (relative).

### Other problems found and fixed
3. **The least-squares solution was wrong for the rank-deficient matrix.**
   - Where: `comparing_bounds_noisy.ipynb`, cell 5 (`# reference point`), line 3: `x_star = np.linalg.pinv(noisy_A)@noisy_b`.
   - Cause: with its default cutoff, `pinv` keeps singular values of `noisy_A` that are numerically zero (about 1e-12; `noisy_A` is a product of Gaussian factors of rank 300). In a test run, `||x_star||` was about 1.5e11 and `||noisy_A @ x_star - noisy_b||` was 54 instead of beta = 10. This inflated the horizon in the "x_* = least-squares solution" plots.
   - Now: `np.linalg.pinv(noisy_A, rcond=1e-10)`, and the same in the commented alternative in `evaluating_theorem_3-2.ipynb`, cell 6, line 3.
   - The LIBSVM matrices `a1a` and `mushrooms` show the same symptom (`||x_star||` about 1e12 and 1e11), but there the residual changes only in the fourth digit.
4. **`sqrt` was never imported.** `comparing_bounds_noisy.ipynb`, cell 9: was line 12, now line 15. It now uses `np.sqrt` and includes the factor `1 - (1 - 1/Rtld)**k` of the revised Theorem 2.2. The loop on line 14 (was line 11) now runs over `n_iter + 1` iterates, matching the length of the error curves.
5. **`random` was never imported.** `evaluating_theorem_3-2.ipynb`, cell 1, new line 2: `import random` (used by `random.sample` in cell 5).
6. **Incompatibility with NumPy 2.** `int(np.random.choice(A.shape[0], 1, p=probas))` raises `TypeError` with current NumPy. Changed to `np.random.choice(A.shape[0], p=probas)` in:
   - `comparing_bounds_noisy.ipynb`, cell 2, line 23;
   - `evaluating_theorem_3-2.ipynb`, cell 2, line 23;
   - `limitting_balls_2D.ipynb`, cell 2, line 20.
7. **Legends.** `comparing_bounds_noisy.ipynb`, cell 10, lines 5-6: "Bound Theorem 2.2" and "Bound Corollary 3.5" became "upper bound (square root)" and "bound on the mean". The corollary is 3.4 in the current paper; the comments in cell 9, lines 7-8, were updated to match.

## Suggested commit

From a clone of the repository, copy the contents of this folder over it (the CSV files stay where they are), then:

```
git checkout -b paper-revision-code
git add README.md CHANGES.md python figures *.ipynb
git commit -m "Add scripts for the revised paper; fix bound on the mean, exact E[x_k], pinv cutoff in notebooks"
git push -u origin paper-revision-code
```
