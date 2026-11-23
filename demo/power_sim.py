"""How many human observers do we need? Monte-Carlo for the planned 4AFC psychometric design.

Each simulated observer has a Weibull psychometric function (guess 0.25, lapse 0.02, slope 3)
with an individual threshold drawn log-normally around a group threshold (between-observer
spread = CV). Each observer does 7 log-spaced levels x T trials per condition, the threshold is
fitted per observer by maximum likelihood, and the group threshold is the geometric mean.

Reported per N:
  * half-width of the 95% CI of the group threshold (as % of its value), i.e. how precisely the
    "blind-spot ratio" denominator is known;
  * power to detect a within-observer threshold increase (masked 200 ms vs free viewing) of
    +30% with a paired t-test on log thresholds (alpha 0.05).
All spreads/effects are assumptions, not measurements; two CV values bracket them.
Usage: python power_sim.py
"""
import numpy as np
from scipy import optimize, stats

G, LAM, BETA = 0.25, 0.02, 3.0
LEVELS = np.geomspace(0.5, 2.0, 7)  # relative to the group threshold
RNG = np.random.default_rng(0)


def pcorrect(x, alpha, beta=BETA):
    return G + (1 - G - LAM) * (1 - np.exp(-(x / alpha) ** beta))


def fit_threshold(k, n):
    def nll(p):
        a, b = np.exp(p)
        pc = np.clip(pcorrect(LEVELS, a, b), 1e-6, 1 - 1e-6)
        return -np.sum(k * np.log(pc) + (n - k) * np.log(1 - pc))
    r = optimize.minimize(nll, [0.0, np.log(3.0)], method="Nelder-Mead")
    return np.exp(r.x[0])


def observer_thresholds(n_obs, cv, trials, shift=1.0, rho=0.7):
    """Fitted thresholds for two within-observer conditions (free, masked)."""
    sd = np.sqrt(np.log(1 + cv ** 2))
    z = RNG.standard_normal((n_obs, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    true = np.exp(sd * z) * np.array([1.0, shift])
    fit = np.empty_like(true)
    for i in range(n_obs):
        for c in range(2):
            k = RNG.binomial(trials, pcorrect(LEVELS, true[i, c]))
            fit[i, c] = fit_threshold(k, np.full_like(k, trials))
    return fit


def run(n_obs, cv, trials, reps=300):
    halfw, hits = [], 0
    for _ in range(reps):
        f = observer_thresholds(n_obs, cv, trials, shift=1.3)
        lf = np.log(f[:, 0])
        se = lf.std(ddof=1) / np.sqrt(n_obs)
        halfw.append(np.expm1(stats.t.ppf(0.975, n_obs - 1) * se))
        hits += stats.ttest_rel(np.log(f[:, 1]), np.log(f[:, 0])).pvalue < 0.05
    return 100 * np.median(halfw), 100 * hits / reps


if __name__ == "__main__":
    print("trials/level  CV    N  | 95% CI half-width of group threshold | power (+30% masked)")
    for trials in [24]:
        for cv in [0.25, 0.5]:
            for n in [6, 8, 12, 16, 24]:
                hw, pw = run(n, cv, trials)
                print(f"{trials:12d}  {cv:.2f}  {n:3d}  |  +/-{hw:5.1f}%{'':28s}| {pw:5.1f}%")
    print("\nfewer trials per observer (CV 0.25, N 12):")
    for trials in [8, 12, 24]:
        hw, pw = run(12, 0.25, trials)
        print(f"  {trials:2d} trials/level ({7 * trials:3d} per curve): +/-{hw:4.1f}%   power {pw:5.1f}%")
