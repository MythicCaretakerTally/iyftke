# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Cox-Ross-Rubinstein (CRR) binomial tree, European and American exercise.

The tree discretises the risk-neutral dynamics of the underlying:
over each step dt the price goes up by a factor u or down by d = 1/u,

    u = exp(sigma * sqrt(dt)),   d = 1/u,
    p = (exp(b dt) - d) / (u - d)        (risk-neutral up probability)

p is chosen so the expected growth of the underlying over dt is e^{b dt}
(the cost of carry), which is exactly the condition used by GBSM.
The price is obtained by backward induction from the payoff at maturity:
    V = e^{-r dt} [ p V_up + (1 - p) V_down ]
and, for an American option, V = max(continuation value, exercise value)
at every node.

All functions are vectorised over `spot`: one call prices the option
for a whole grid of spots (each spot gets its own tree, computed in parallel).
"""

from __future__ import annotations

import numpy as np

from pricer.models.black_scholes import _check_type, _to_output, intrinsic_value

DEFAULT_STEPS = 300


# --- Block 1: tree parameters ------------------------------------------------
def crr_parameters(maturity: float, carry: float, vol: float, steps: int):
    """Return (dt, u, d, p) and check that p is a valid probability."""
    dt = maturity / steps
    u = np.exp(vol * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(carry * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"risk-neutral probability p={p:.4f} outside (0,1): increase the number of steps")
    return dt, u, d, p


def _payoff(prices: np.ndarray, strike: float, option_type: str) -> np.ndarray:
    if option_type == "call":
        return np.maximum(prices - strike, 0.0)
    return np.maximum(strike - prices, 0.0)


# --- Block 2: backward induction (the core) ----------------------------------
def _backward_induction(spot, strike, maturity, rate, carry, vol, option_type,
                        american, steps):
    """Run the tree. Returns (V0, values at step 1, values at step 2, dt, u, d).

    Shapes: spot is (M,), the values at step i are (M, i+1), node j counting
    the number of up-moves (j = 0 is the lowest node).
    """
    s = np.atleast_1d(np.asarray(spot, dtype=float))[:, None]   # (M, 1)
    dt, u, d, p = crr_parameters(maturity, carry, vol, steps)
    disc = np.exp(-rate * dt)

    # Since d = 1/u, the node with j up-moves after i steps is S * u^(2j - i).
    # Precompute all the powers of u once (speed): u_pow[k + N] = u^k.
    u_pow = u ** np.arange(-steps, steps + 1)

    def node_prices(i):
        return s * u_pow[2 * np.arange(i + 1) - i + steps]       # (M, i+1)

    # Payoff at maturity (step N)
    values = _payoff(node_prices(steps), strike, option_type)    # (M, N+1)

    step1 = step2 = None
    for i in range(steps - 1, -1, -1):
        # continuation value: discounted risk-neutral expectation
        values = disc * (p * values[:, 1:i + 2] + (1 - p) * values[:, 0:i + 1])
        if american:
            # early exercise: keep the best of holding and exercising now
            values = np.maximum(values, _payoff(node_prices(i), strike, option_type))
        if i == 2:
            step2 = values.copy()
        elif i == 1:
            step1 = values.copy()
    return values[:, 0], step1, step2, dt, u, d


# --- Block 3: price ----------------------------------------------------------
def binomial_price(spot, strike: float, maturity: float, rate: float, carry: float,
                   vol: float, option_type: str, american: bool = False,
                   steps: int = DEFAULT_STEPS):
    """Option price from a CRR tree with `steps` time steps."""
    _check_type(option_type)
    if maturity <= 0:
        return intrinsic_value(spot, strike, option_type)
    v0, *_ = _backward_induction(spot, strike, maturity, rate, carry, vol,
                                 option_type, american, steps)
    return _to_output(v0 if np.ndim(spot) else v0[0])


# --- Block 4: Greeks ---------------------------------------------------------
def binomial_greeks(spot, strike: float, maturity: float, rate: float, carry: float,
                    vol: float, option_type: str, american: bool = False,
                    steps: int = DEFAULT_STEPS, carry_moves_with_rate: bool = True) -> dict:
    """Greeks in raw units (same conventions as gbsm_greeks).

    delta, gamma, theta are read directly from the first nodes of the tree
    (no extra computation). vega and rho need a re-pricing with bumped
    inputs ("bump and reprice", central differences).
    """
    _check_type(option_type)
    scalar = np.ndim(spot) == 0
    s = np.atleast_1d(np.asarray(spot, dtype=float))

    if maturity <= 0:
        delta = (s > strike).astype(float) if option_type == "call" else -(s < strike).astype(float)
        zero = np.zeros_like(s)
        out = {"delta": delta, "gamma": zero, "vega": zero, "theta": zero, "rho": zero,
               "carry_rho": zero}
        return {k: _to_output(v[0] if scalar else v) for k, v in out.items()}

    v0, v1, v2, dt, u, d = _backward_induction(s, strike, maturity, rate, carry, vol,
                                               option_type, american, steps)
    s_ = s
    # Delta: slope between the two nodes of step 1
    delta = (v1[:, 1] - v1[:, 0]) / (s_ * u - s_ * d)
    # Gamma: change in slope across the three nodes of step 2
    up_slope = (v2[:, 2] - v2[:, 1]) / (s_ * u * u - s_)
    down_slope = (v2[:, 1] - v2[:, 0]) / (s_ - s_ * d * d)
    gamma = (up_slope - down_slope) / (0.5 * (s_ * u * u - s_ * d * d))
    # Theta: the middle node of step 2 has the same spot as today (u*d = 1)
    theta = (v2[:, 1] - v0) / (2 * dt)

    # Vega, rho, carry rho: bump and reprice
    def price(r=rate, b=carry, v=vol):
        return _backward_induction(s, strike, maturity, r, b, v, option_type,
                                   american, steps)[0]

    h_vol, h_rate = 1e-2, 1e-4  # a larger vol bump smooths the tree's lattice noise
    vega = (price(v=vol + h_vol) - price(v=vol - h_vol)) / (2 * h_vol)
    carry_rho = (price(b=carry + h_rate) - price(b=carry - h_rate)) / (2 * h_rate)
    if carry_moves_with_rate:
        rho = (price(r=rate + h_rate, b=carry + h_rate)
               - price(r=rate - h_rate, b=carry - h_rate)) / (2 * h_rate)
    else:
        rho = (price(r=rate + h_rate) - price(r=rate - h_rate)) / (2 * h_rate)

    out = {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho,
           "carry_rho": carry_rho}
    return {k: _to_output(v[0] if scalar else v) for k, v in out.items()}
