# Numerical audit of the proofs

Exact expectations (moment recursions / closed forms / linear solves) unless stated.

| Result | Statement checked | Status | Evidence |
|---|---|---|---|
| Lemma 2.1 (one-step identity) | E_k||z_{k+1}||^2 = ||z_k||^2 - ||A z_k||^2/F + ||A x_* - b||^2/F, any x_k, x_* | PASS | max rel. error over 100 random (x_k, x_*): 5.1e-16 |
| Theorem 2.2, upper bound (sharpened, factor 1-(1-1/R)^k) | E||x_k-x_*||^2 <= q^k||x0-x_*||^2 + (1-q^k)||Ax_*-b||^2/smin^2 | PASS | max (exact - bound)/bound over 15 cases and all k: 1.81e-15 (must be <= 0) |
| Theorem 2.2, lower bound | E||x_k-x_*||^2 >= q1^k||x0-x_*||^2 + (1-q1^k)||Ax_*-b||^2/smax^2 | PASS | max (bound - exact)/exact: 2.97e-15 (must be <= 0) |
| Theorem 2.2 as stated in the submitted version (no (1-q^k) factor) | weaker bound without the (1-q^k) factor | PASS | max (exact - bound)/bound: -1.84e-01 |
| Theorem 2.2, two-sided limit, at x_*=x_LS~ (exact stationary MSE V) | ||b_perp||^2/smax^2 <= lim E||x_k-x_LS~||^2 <= ||b_perp||^2/smin^2 | PASS | full col. rank, m=30,n=8: V=0.01181 in [0.003744, 0.4396], recursion at k=8558: 0.0118118; rank-deficient, m=25,n=12,rho=6: V=0.02498 in [0.006819, 0.1049], recursion at k=882: 0.0249795; ill-cond. kappa=8, m=40,n=10: V=0.07171 in [0.01563, 1], recursion at k=5138: 0.0717143; doubly noisy, m=20,n=15: V=0.001174 in [0.000233, 1.516], recursion at k=400000: 0.00117388 |
| Proposition 2.3 (sharpness, equal singular values) | E||x_k-x_*||^2 = (1-1/rho)^k||x0-x_*||^2 + [1-(1-1/rho)^k]||Ax_*-b||^2/sigma^2 | PASS | rho=5, max rel. error for k=0..300: 2.2e-15; R=5.000000 (=rho) |
| Example after Proposition 2.3 (A=(1,1)^T, b=(1,-1)) | E|x_k-x_*|^2 = x_*^2+1 for every k >= 1 | PASS | exact recursion reproduces x_*^2+1 for x_* in {-2,0,0.5,3} |
| Remark 3, worked example | for x_*=1/2 the iterate -1 lies outside the ball of radius sqrt(5)/2 | PASS | |-1 - 1/2| = 1.5 > radius = 1.1180 |
| Remark 3, stationary simulation | individual iterates leave the smallest ball; tail <= 1/t^2 (Markov) | FINDING | fraction of stationary iterates outside B(x_LS~, ||b_perp||/smin): 0.002; P(dist >= t*radius) for t=1,1.5,2,3: [0.002, 0.0, 0.0, 0.0] vs 1/t^2 = [1.0, 0.444, 0.25, 0.111] |
| Remark 2 (arbitrary x0 and x_*) | E||x_k-x0^n-x_*^r||^2 <= q^k||x0^r-x_*^r||^2+(1-q^k)||Ax_*-b||^2/smin^2 for arbitrary x0, x_* | PASS | max (exact - bound)/bound: 0.00e+00 |
| Old footnote (2.1) with residual A x_*^r - b_{R(A)^perp} | AM's correction is needed | FINDING | for reference points near 0 (system with small beta) the exact limit exceeds the old horizon in 21 of 500 cases (max excess 0.0164; x_*=0: limit 0.0162 vs old horizon 0.000408); so the old footnote bound is false and the corrected residual A x_* - b is needed |
| Remark 1 (Thm 1.2 and Needell) | horizon at x_*=A^dagger b equals ||eps||^2/smin^2 <= Needell's R max eps_i^2/||a_i||^2 | PASS | ZF horizon 1.018, Needell 3.989, exact limit 0.2916 |
| Corollary 2.4 (+ decomposition in its proof) | radius minimized over R(A^T) uniquely at x_LS~; ||Ax_*-b||^2 = ||A(x_*-x_LS~)||^2+||b_perp||^2 | PASS | 2500 random x_* in R(A^T): min ratio horizon(x_*)/horizon(x_LS~) = 1.0192 (>1) |
| Remark 4, identity E x_LS - eps = A~ x_LS - b~ | E x_LS - eps = A~ x_LS - b~ for every consistent pair | PASS | max deviation over 300 random consistent pairs: 2.1e-11 |
| Remark 4 (former Theorem 2.5), minimum and minimizer | min r_{A,b} over K(x0) = ||b_perp||/smin, attained iff x_LS = x0^n + x_LS~ | PASS | r_(A,b)/(||b_perp||/smin) >= 1.000000; equals 1 for all pairs with x_LS = x0^n + x_LS~ |
| Remark 4 (former Theorem 2.5), attainment construction | A = u w^T, b = A w gives A^dagger b = w and x0 - w in R(A~^T) | PASS | verified |
| Old Corollary 4.2 (center x_LS~) | with x0 not in R(A~^T) the pair with x_LS = x_LS~ violates the constraint of K(x0) | FINDING | ||(x0 - x_LS~)^n|| = 11.519 != 0, so the optimal center is x0^n + x_LS~, not x_LS~ |
| Theorem 1.3 [Bergou et al.] and Remark 4 | exact MSE <= Thm 1.3 bound; Thm 1.3 RHS = Thm 2.1 RHS at x_* = x_LS | PASS | max (exact-bound)/bound -3.83e-02; max |RHS difference| 3.4e-13 |
| Remark 5 (asymptotic optimality), identity | E||x_k-x_*||^2 = E||x_k-x_LS~||^2 + ||x_LS~-x_*||^2 + 2<E x_k - x_LS~, x_LS~ - x_*> | PASS | max |difference| for k <= 800: 1.9e-13 |
| Remark 5, 'for k large enough (depending on x_*)' | E||x_k-x_*||^2 >= E||x_k-x_LS~||^2 holds only eventually | FINDING | for x_* next to x0 the inequality fails for k < 41 (k=0: 0.0292 < 329) and holds afterwards; so the qualifier 'depending on x_*' in the revision is necessary |
| Theorem 3.2 (now for arbitrary x0, x_*) | E<x_k-x_*,v_j> = q_j^k<x0-x_*,v_j> - (1-q_j^k)<Ax_*-b_R,u_j>/sigma_j | PASS | max rel. error, 5 systems, k=0..400, all j: 2.0e-14 |
| Mean recursion vs Monte Carlo (sanity check of the RK simulator) | E[x_60] from 20000 runs vs exact | PASS | ||MC mean - exact mean|| = 4.729e-03 |
| Corollary 3.3 | E<x_k - x_LS~, v_j> = q_j^k <x0 - x_LS~, v_j> | PASS | max abs error: 8.3e-14 |
| Proposition 3.5 | closed form = Landweber; limit x0^n + x_LS~; ||x_LS~-x_*^r|| <= ||Ax_*-b_R||/smin | PASS | max |closed form - Landweber| 5.6e-14; limit and inequality verified |
| Corollary 3.4 | ||E x_k - x_*|| <= q^k||x0-x_*|| + ||Ax_*-b_R||/smin | PASS | max (exact - bound): -1.18e+01 |
| Corollary 3.4, horizon vs exact limit | the horizon is generally not attained (Prop. mean-limit) | FINDING | exact limit / horizon over 5 systems: [0.262, 0.382, 0.235, 0.036, 0.025] |
| Old proof of Corollary 3.4, displayed step | |<x0-x_*, sum q_j^k c_j v_j>| is not bounded by |<x0-x_*, sum q_rho^k c_j v_j>| | FINDING | counterexample: k=54, true term 0.243 > displayed term 0.0683; the corrected Cauchy-Schwarz step in the revision is valid |
| Theorem 1.1 (Strohmer-Vershynin) and Theorem 3.1 (Steinerberger) | consistent, full column rank | PASS | max (exact-bound)/bound 0.00e+00; Steinerberger identity error 5.8e-15 |
| Original plotting code, Corollary 3.4 curve | uses ||A x_* - b|| instead of ||A x_* - b_R|| | FINDING | at x_* = x_LS~ the code's horizon is ||b_perp||/smin = 0.313, the correct horizon is 5.5e-16 |
| Monte Carlo floor of a 20-run mean | explains the nonzero plateaus of ||E[x_k]-x0^n-x_LS~|| in Figs. 3 and 6 | FINDING | RMS of ||mean of 20 runs - E x_k|| at stationarity = 0.0359; prediction sqrt(V/20) = 0.0353; true ||E x_k - x_LS~|| ~ 1.7e-15 |
| Remark 4, horizon decomposition | ||E x_LS - eps||^2 = ||b_perp||^2 + ||A~(x_LS - x_LS~)||^2 | PASS | max rel. error over 200 random x_LS: 6.4e-16 |
| Remark 6 (regularized solutions) | augmented LS solution = x_lambda; sigma_min(aug, L=I)^2 = sigma_n^2 + lambda; Landweber filter at x0=0 | PASS | verified for lambda in {1e-3,0.1,1,10}, L = I and a random 5 x n matrix, rank-deficient A~ |
| Remark 6, decomposition at x_* = x_lambda | lim E||x_k - x_lambda||^2 = lim E||x_k - x_LS~||^2 + ||x_LS~ - x_lambda||^2 | PASS | exact recursion 0.0143329 vs V + bias 0.0143329 |
| Text after Proposition 2.3 (Figure 3 explanation) | exact: sum_j sigma_j^2 v_j^T M v_j = ||b_perp||^2; heuristic: V ~ rho ||b_perp||^2/||A||_F^2 | FINDING | kappa=1: V/approx=1.000 (identity error 3.3e-15); kappa=2: V/approx=1.019 (identity error 5.1e-15); kappa=4: V/approx=1.129 (identity error 1.1e-15); kappa=8: V/approx=1.053 (identity error 3.1e-15); kappa=16: V/approx=1.262 (identity error 1.7e-14); kappa=30: V/approx=1.587 (identity error 1.6e-14) |
