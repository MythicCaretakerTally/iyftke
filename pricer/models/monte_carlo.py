"""Monte Carlo pricing under geometric Brownian motion (GBM).

Under the risk-neutral measure the underlying follows
    dS = b S dt + sigma S dW
whose exact solution is
    S_T = S_0 exp( (b - sigma^2/2) T + sigma sqrt(T) Z ),   Z ~ N(0, 1).
The option price is the discounted expected payoff
    V = e^{-rT} E[ payoff(S_T) ],
estimated by the average over n simulated scenarios. By the Central Limit
Theorem the estimation error shrinks like 1/sqrt(n): to divide the error
by 10 you need 100 times more paths. Variance reduction techniques
(antithetic variates, control variates) reduce the error for a given n.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pricer.models.black_scholes import _check_type


# --- Block 1: the result object ----------------------------------------------
@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float   # standard error of the estimate (sigma_hat / sqrt(n))
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        """95% confidence interval: price +/- 1.96 standard errors."""
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


# --- Block 2: random numbers -------------------------------------------------
def _normals(rng: np.random.Generator, shape: tuple, antithetic: bool) -> np.ndarray:
    """Standard normals. With antithetic=True, the second half is -1 x the first.

    Rows are ordered [Z_1..Z_m, -Z_1..-Z_m] so that row k and row k+m form a pair.
    """
    if not antithetic:
        return rng.standard_normal(shape)
    half = rng.standard_normal((shape[0] // 2,) + shape[1:])
    return np.concatenate([half, -half], axis=0)


# --- Block 3: simulation of the underlying -----------------------------------
def simulate_terminal(spot: float, maturity: float, carry: float, vol: float,
                      n_paths: int, seed: int | None = None,
                      antithetic: bool = False) -> np.ndarray:
    """Simulate S_T directly (one step is exact for GBM)."""
    rng = np.random.default_rng(seed)
    z = _normals(rng, (n_paths,), antithetic)
    return spot * np.exp((carry - 0.5 * vol**2) * maturity + vol * np.sqrt(maturity) * z)


def simulate_paths(spot: float, maturity: float, carry: float, vol: float,
                   n_steps: int, n_paths: int, seed: int | None = None,
                   antithetic: bool = False) -> np.ndarray:
    """Full paths, shape (n_paths, n_steps + 1), first column = spot.

    Needed for path-dependent options (barriers, Asians, lookbacks, step 3).
    Each step uses the exact GBM transition, so there is no discretisation
    error on the distribution of S at the monitoring dates.
    """
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = _normals(rng, (n_paths, n_steps), antithetic)
    log_increments = (carry - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
    log_paths = np.cumsum(log_increments, axis=1)
    return spot * np.exp(np.hstack([np.zeros((n_paths, 1)), log_paths]))


# --- Block 4: the estimator --------------------------------------------------
def mc_estimate(discounted_payoffs: np.ndarray, antithetic: bool = False,
                control: np.ndarray | None = None, control_mean: float | None = None) -> MCResult:
    """Turn simulated discounted payoffs into a price and a standard error.

    antithetic: average each pair (Y_k + Y_k') / 2 FIRST. The pairs are
      independent of each other, but the two members of a pair are not,
      so the standard error must be computed on the pair averages.
    control: a variable X simulated with the same random numbers whose true
      mean E[X] is known. We use Y_cv = Y - beta (X - E[X]) with
      beta = Cov(Y, X) / Var(X), which has the same mean as Y but a smaller
      variance when X and Y are correlated.
    """
    y = np.asarray(discounted_payoffs, dtype=float)
    x = None if control is None else np.asarray(control, dtype=float)
    if antithetic:
        m = len(y) // 2
        y = 0.5 * (y[:m] + y[m:2 * m])
        if x is not None:
            x = 0.5 * (x[:m] + x[m:2 * m])
    if x is not None:
        beta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
        y = y - beta * (x - control_mean)
    n_obs = len(y)
    return MCResult(float(y.mean()), float(y.std(ddof=1) / np.sqrt(n_obs)),
                    n_paths=n_obs * (2 if antithetic else 1))


# --- Block 5: European option ------------------------------------------------
def mc_european(spot: float, strike: float, maturity: float, rate: float, carry: float,
                vol: float, option_type: str, n_paths: int = 100_000,
                seed: int | None = None, antithetic: bool = False,
                control_variate: bool = False) -> MCResult:
    """European option by Monte Carlo.

    The control variate is the discounted terminal spot e^{-rT} S_T, whose
    exact mean is S e^{(b-r)T} (the discounted forward).
    """
    _check_type(option_type)
    s_t = simulate_terminal(spot, maturity, carry, vol, n_paths, seed, antithetic)
    disc = np.exp(-rate * maturity)
    payoff = np.maximum(s_t - strike, 0.0) if option_type == "call" else np.maximum(strike - s_t, 0.0)
    if control_variate:
        return mc_estimate(disc * payoff, antithetic, control=disc * s_t,
                           control_mean=spot * np.exp((carry - rate) * maturity))
    return mc_estimate(disc * payoff, antithetic)
