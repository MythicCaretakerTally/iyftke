# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Finite-difference (PDE) pricing with the Crank-Nicolson scheme.

Black-Scholes PDE in time-to-maturity tau = T - t (generalized with carry b):

    dV/dtau = 1/2 sigma^2 S^2 d2V/dS2 + b S dV/dS - r V

We put V on a grid of spots S_i = i dS (i = 0..M) and times tau_n = n dtau
(n = 0..N). We start from the payoff at tau = 0 (maturity) and march
forward in tau (= backward in calendar time) until tau = T (today).

Theta-scheme: (I - theta dtau L) V^{n+1} = (I + (1 - theta) dtau L) V^n
    theta = 1   -> fully implicit (stable, 1st order in time)
    theta = 1/2 -> Crank-Nicolson (stable, 2nd order in time)
Crank-Nicolson can produce spurious oscillations because of the kink of
the payoff at the strike; "Rannacher smoothing" fixes this by doing the
first few steps fully implicit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from pricer.models.black_scholes import _check_type


# --- Block 1: result object --------------------------------------------------
@dataclass(frozen=True)
class FDResult:
    price: float
    delta: float
    gamma: float
    grid: np.ndarray                 # spot grid S_i
    values: np.ndarray               # option values today on the grid
    boundary_times: np.ndarray | None = None   # time to maturity tau_n
    boundary_spots: np.ndarray | None = None   # early-exercise boundary S*(tau_n)


def _payoff(s: np.ndarray, strike: float, option_type: str) -> np.ndarray:
    return np.maximum(s - strike, 0.0) if option_type == "call" else np.maximum(strike - s, 0.0)


# --- Block 2: boundary conditions at S = 0 and S = S_max ---------------------
def _boundaries(tau: float, s_max: float, strike: float, rate: float, carry: float,
                option_type: str, american: bool) -> tuple[float, float]:
    """Values imposed at the two edges of the grid.

    S = 0: the underlying stays at 0 forever, so the call is worth 0 and the
           put is worth the discounted strike (or K itself if American:
           you would exercise immediately).
    S = S_max (deep in the money for a call): the call behaves like a forward,
           S e^{(b-r)tau} - K e^{-r tau}; the put is worth 0.
    """
    if option_type == "call":
        low = 0.0
        high = s_max * np.exp((carry - rate) * tau) - strike * np.exp(-rate * tau)
        if american:
            high = max(high, s_max - strike)
    else:
        low = strike if american else strike * np.exp(-rate * tau)
        high = 0.0
    return low, high


# --- Block 3: the solver -----------------------------------------------------
def fd_price(spot: float, strike: float, maturity: float, rate: float, carry: float,
             vol: float, option_type: str, american: bool = False,
             n_space: int = 300, n_time: int = 300, s_max_mult: float = 4.0,
             rannacher_steps: int = 2) -> FDResult:
    """Price a European or American option on a Crank-Nicolson grid."""
    _check_type(option_type)
    if maturity <= 0:
        raise ValueError("maturity must be positive")

    # Grid: S_max far enough that the boundary condition is accurate
    s_max = s_max_mult * max(spot, strike)
    ds = s_max / n_space
    s = np.linspace(0.0, s_max, n_space + 1)
    dtau = maturity / n_time
    i = np.arange(1, n_space)                 # interior nodes 1..M-1

    # Discretised operator L V_i = a_i V_{i-1} + c_i V_i + e_i V_{i+1}
    # (central differences: S = i dS, so S^2/dS^2 = i^2 and S/dS = i)
    a = 0.5 * vol**2 * i**2 - 0.5 * carry * i
    c = -vol**2 * i**2 - rate
    e = 0.5 * vol**2 * i**2 + 0.5 * carry * i

    payoff = _payoff(s, strike, option_type)
    v = payoff.copy()
    boundary_spots = np.full(n_time, np.nan) if american else None

    for n in range(n_time):
        theta = 1.0 if n < rannacher_steps else 0.5
        tau_new = (n + 1) * dtau
        low, high = _boundaries(tau_new, s_max, strike, rate, carry, option_type, american)

        # Right-hand side: (I + (1-theta) dtau L) V^n on interior nodes
        rhs = v[1:-1] + (1 - theta) * dtau * (a * v[:-2] + c * v[1:-1] + e * v[2:])
        # Known boundary values of the new time level move to the right-hand side
        rhs[0] += theta * dtau * a[0] * low
        rhs[-1] += theta * dtau * e[-1] * high

        # Left-hand side: tridiagonal matrix (I - theta dtau L), stored in banded form
        banded = np.zeros((3, n_space - 1))
        banded[0, 1:] = -theta * dtau * e[:-1]   # upper diagonal
        banded[1, :] = 1 - theta * dtau * c       # main diagonal
        banded[2, :-1] = -theta * dtau * a[1:]   # lower diagonal
        v_interior = solve_banded((1, 1), banded, rhs)

        v = np.concatenate([[low], v_interior, [high]])
        if american:
            # Early exercise: the option can never be worth less than exercising now.
            v = np.maximum(v, payoff)
            boundary_spots[n] = _exercise_boundary(s, v, payoff, strike, option_type)

    # Read price, delta, gamma at the spot (interpolating between nodes)
    price = float(np.interp(spot, s, v))
    dv = np.gradient(v, ds)
    d2v = np.gradient(dv, ds)
    result = FDResult(price, float(np.interp(spot, s, dv)), float(np.interp(spot, s, d2v)), s, v)
    if american:
        times = dtau * np.arange(1, n_time + 1)
        result = FDResult(result.price, result.delta, result.gamma, s, v, times, boundary_spots)
    return result


# --- Block 4: early-exercise boundary ----------------------------------------
def _exercise_boundary(s, v, payoff, strike, option_type, tol=1e-8):
    """Critical spot S*: where holding stops being worth more than exercising.

    Put: exercise for S <= S* (the largest in-the-money node where V = payoff).
    Call: exercise for S >= S* (the smallest in-the-money node where V = payoff).
    """
    exercised = (v - payoff <= tol) & (payoff > 0)
    if not exercised.any():
        return np.nan
    return s[exercised].max() if option_type == "put" else s[exercised].min()
