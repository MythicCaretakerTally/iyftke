# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Tests of the numerical methods (step 2): binomial tree, Monte Carlo, PDE.

Idea: every numerical method must (1) converge to the Black-Scholes closed
form for European options, (2) agree with each other and with published
benchmarks for American options, (3) respect no-arbitrage relations.
"""

import numpy as np
import pytest

from pricer import AssetClass, ExerciseStyle, Leg, LegType, MarketData
from pricer.models.binomial import binomial_greeks, binomial_price, crr_parameters
from pricer.models.black_scholes import gbsm_greeks, gbsm_price
from pricer.models.finite_difference import fd_price
from pricer.models.monte_carlo import mc_european, simulate_paths, simulate_terminal

CASES = [  # (spot, strike, T, r, b, vol)
    (100, 105, 1.0, 0.03, 0.01, 0.25),    # equity with dividend
    (1.10, 1.08, 0.5, 0.03, -0.01, 0.10),  # FX
    (75, 70, 0.75, 0.04, 0.0, 0.35),     # futures (Black-76)
]


# --- Block 1: binomial tree --------------------------------------------------
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_tree_converges_to_black_scholes(case, kind):
    S, K, T, r, b, v = case
    tree = binomial_price(S, K, T, r, b, v, kind, steps=2000)
    assert tree == pytest.approx(gbsm_price(S, K, T, r, b, v, kind), abs=2e-3 * S / 100 + 1e-4)


def test_hull_american_put_benchmark():
    # Hull, American put: S=50, K=50, r=10%, sigma=40%, T=5 months -> about 4.28
    assert binomial_price(50, 50, 5 / 12, 0.10, 0.10, 0.40, "put", american=True,
                          steps=1000) == pytest.approx(4.28, abs=0.01)


def test_american_call_without_dividends_equals_european():
    # b = r (no dividend): early exercise of a call is never optimal (Merton)
    am = binomial_price(100, 100, 1.0, 0.05, 0.05, 0.2, "call", american=True, steps=500)
    eu = binomial_price(100, 100, 1.0, 0.05, 0.05, 0.2, "call", american=False, steps=500)
    assert am == pytest.approx(eu, abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_american_worth_at_least_european_and_intrinsic(kind):
    S, K, T, r, b, v = 100, 110, 1.0, 0.05, 0.0, 0.3   # b < r: early exercise can pay
    am = binomial_price(S, K, T, r, b, v, kind, american=True, steps=500)
    eu = binomial_price(S, K, T, r, b, v, kind, american=False, steps=500)
    assert am >= eu - 1e-12
    assert am >= max(S - K, 0) if kind == "call" else am >= max(K - S, 0)


def test_tree_greeks_close_to_black_scholes():
    S, K, T, r, b, v = 100, 95, 0.6, 0.03, 0.02, 0.22
    tree = binomial_greeks(S, K, T, r, b, v, "put", steps=1000)
    bs = gbsm_greeks(S, K, T, r, b, v, "put")
    for g, tol in [("delta", 1e-3), ("gamma", 1e-3), ("theta", 0.02), ("rho", 0.05)]:
        assert tree[g] == pytest.approx(bs[g], abs=tol), g
    assert tree["vega"] == pytest.approx(bs["vega"], rel=0.01)


def test_tree_vectorised_matches_scalar():
    spots = np.array([90.0, 100.0, 110.0])
    vec = binomial_price(spots, 100, 1, 0.03, 0.03, 0.2, "put", american=True, steps=200)
    for s, p in zip(spots, vec):
        assert p == pytest.approx(binomial_price(s, 100, 1, 0.03, 0.03, 0.2, "put", True, 200))


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        crr_parameters(maturity=1.0, carry=0.5, vol=0.05, steps=2)


# --- Block 2: Monte Carlo ----------------------------------------------------
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic, control", [(False, False), (True, False),
                                                 (False, True), (True, True)])
def test_mc_within_confidence_interval(kind, antithetic, control):
    S, K, T, r, b, v = CASES[0]
    res = mc_european(S, K, T, r, b, v, kind, 200_000, seed=123,
                      antithetic=antithetic, control_variate=control)
    assert abs(res.price - gbsm_price(S, K, T, r, b, v, kind)) < 4 * res.std_error


def test_variance_reduction_reduces_error():
    S, K, T, r, b, v = CASES[0]
    plain = mc_european(S, K, T, r, b, v, "call", 100_000, seed=1)
    anti = mc_european(S, K, T, r, b, v, "call", 100_000, seed=1, antithetic=True)
    both = mc_european(S, K, T, r, b, v, "call", 100_000, seed=1, antithetic=True,
                       control_variate=True)
    assert anti.std_error < plain.std_error
    assert both.std_error < 0.5 * plain.std_error


def test_mc_is_reproducible_with_seed():
    a = mc_european(100, 100, 1, 0.03, 0.03, 0.2, "call", 10_000, seed=99)
    b = mc_european(100, 100, 1, 0.03, 0.03, 0.2, "call", 10_000, seed=99)
    assert a.price == b.price


def test_simulated_forward_is_unbiased():
    s_t = simulate_terminal(100, 1.0, 0.02, 0.2, 400_000, seed=5, antithetic=True)
    assert s_t.mean() == pytest.approx(100 * np.exp(0.02), rel=2e-3)
    paths = simulate_paths(100, 1.0, 0.02, 0.2, 52, 50_000, seed=5)
    assert paths.shape == (50_000, 53)
    assert np.all(paths[:, 0] == 100)
    assert paths[:, -1].mean() == pytest.approx(100 * np.exp(0.02), rel=5e-3)


# --- Block 3: finite differences ---------------------------------------------
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_pde_matches_black_scholes(case, kind):
    S, K, T, r, b, v = case
    res = fd_price(S, K, T, r, b, v, kind, n_space=400, n_time=400)
    bs = gbsm_greeks(S, K, T, r, b, v, kind)
    assert res.price == pytest.approx(gbsm_price(S, K, T, r, b, v, kind), abs=2e-3 * S / 100 + 1e-4)
    assert res.delta == pytest.approx(bs["delta"], abs=2e-3)


def test_pde_american_put_matches_tree():
    tree = binomial_price(50, 50, 5 / 12, 0.10, 0.10, 0.40, "put", american=True, steps=2000)
    pde = fd_price(50, 50, 5 / 12, 0.10, 0.10, 0.40, "put", american=True, n_space=400, n_time=400)
    assert pde.price == pytest.approx(tree, abs=5e-3)


def test_exercise_boundary_is_below_strike_and_tends_to_strike():
    res = fd_price(100, 100, 1.0, 0.05, 0.05, 0.25, "put", american=True, n_space=400, n_time=400)
    b = res.boundary_spots
    assert np.nanmax(b) <= 100
    assert b[0] > b[-1]           # close to maturity S* is near K, further away it is lower
    assert 90 < b[0] < 100       # one time step before maturity S* is just below K


# --- Block 4: integration with legs ------------------------------------------
def test_american_leg_in_strategy():
    m = MarketData(100, 0.05, 0.25, AssetClass.EQUITY)
    eu = Leg(LegType.PUT, 1, 100, 1.0)
    am = Leg(LegType.PUT, 1, 100, 1.0, style=ExerciseStyle.AMERICAN)
    assert float(am.value(m)) > float(eu.value(m))   # early-exercise premium of a put
    assert float(am.greeks(m)["delta"]) < 0
