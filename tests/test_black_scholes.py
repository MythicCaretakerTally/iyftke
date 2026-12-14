# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Tests of the generalized Black-Scholes-Merton engine.

Strategy: (1) reproduce published textbook values, (2) check model-free
identities (put-call parity), (3) check every analytic Greek against a
finite-difference bump, (4) check implied vol inverts the price.
"""

import numpy as np
import pytest

from pricer.market import AssetClass, MarketData
from pricer.models.black_scholes import gbsm_greeks, gbsm_price, implied_vol


# --- Block 1: reference values from textbooks --------------------------------
@pytest.mark.parametrize(
    "spot, strike, T, r, b, vol, kind, expected, source",
    [
        (42, 40, 0.5, 0.10, 0.10, 0.20, "call", 4.7594, "Hull, BSM example"),
        (42, 40, 0.5, 0.10, 0.10, 0.20, "put", 0.8086, "Hull, BSM example"),
        (75, 70, 0.5, 0.10, 0.05, 0.35, "put", 4.0870, "Haug, generalized BSM"),
        (100, 95, 0.5, 0.10, 0.05, 0.20, "put", 2.4648, "Haug, Merton (dividend yield)"),
        (19, 19, 0.75, 0.10, 0.00, 0.28, "call", 1.7011, "Haug, Black-76 (futures)"),
        (1.56, 1.60, 0.5, 0.06, -0.02, 0.12, "call", 0.0291, "Haug, Garman-Kohlhagen (FX)"),
    ],
)
def test_reference_values(spot, strike, T, r, b, vol, kind, expected, source):
    assert gbsm_price(spot, strike, T, r, b, vol, kind) == pytest.approx(expected, abs=1e-4), source


# --- Block 2: the asset-class mapping gives the right carry ------------------
def test_carry_by_asset_class():
    assert MarketData(100, 0.05, 0.2, AssetClass.EQUITY, dividend_yield=0.02).carry == pytest.approx(0.03)
    assert MarketData(1.1, 0.03, 0.1, AssetClass.FX, foreign_rate=0.04).carry == pytest.approx(-0.01)
    assert MarketData(80, 0.04, 0.3, AssetClass.COMMODITY,
                      storage_cost=0.01, convenience_yield=0.03).carry == pytest.approx(0.02)
    assert MarketData(80, 0.04, 0.3, AssetClass.FUTURES).carry == 0.0


# --- Block 3: put-call parity ------------------------------------------------
@pytest.mark.parametrize("b", [0.05, 0.0, -0.02, 0.10])
def test_put_call_parity(b):
    S, K, T, r, vol = 100.0, 105.0, 0.75, 0.04, 0.25
    call = gbsm_price(S, K, T, r, b, vol, "call")
    put = gbsm_price(S, K, T, r, b, vol, "put")
    assert call - put == pytest.approx(S * np.exp((b - r) * T) - K * np.exp(-r * T), abs=1e-10)


# --- Block 4: analytic Greeks vs finite differences --------------------------
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("carry_moves_with_rate", [True, False])
def test_greeks_match_finite_differences(kind, carry_moves_with_rate):
    S, K, T, r, vol = 100.0, 95.0, 0.6, 0.03, 0.22
    q = 0.01
    b = r - q if carry_moves_with_rate else 0.0

    def p(S=S, T=T, r=r, vol=vol, b=b):
        return gbsm_price(S, K, T, r, b, vol, kind)

    g = gbsm_greeks(S, K, T, r, b, vol, kind, carry_moves_with_rate)
    h = 1e-4
    assert g["delta"] == pytest.approx((p(S=S + h) - p(S=S - h)) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((p(S=S + h) - 2 * p() + p(S=S - h)) / h**2, rel=1e-3)
    assert g["vega"] == pytest.approx((p(vol=vol + h) - p(vol=vol - h)) / (2 * h), rel=1e-5)
    # theta = dV/dt = -dV/dT
    assert g["theta"] == pytest.approx(-(p(T=T + h) - p(T=T - h)) / (2 * h), rel=1e-5)
    # rho: when b = r - q, bumping r also bumps b
    if carry_moves_with_rate:
        fd_rho = (p(r=r + h, b=b + h) - p(r=r - h, b=b - h)) / (2 * h)
    else:
        fd_rho = (p(r=r + h) - p(r=r - h)) / (2 * h)
    assert g["rho"] == pytest.approx(fd_rho, rel=1e-5)
    assert g["carry_rho"] == pytest.approx((p(b=b + h) - p(b=b - h)) / (2 * h), rel=1e-5)


# --- Block 5: implied volatility round-trip ----------------------------------
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("true_vol", [0.05, 0.2, 0.6, 1.5])
def test_implied_vol_roundtrip(kind, true_vol):
    S, K, T, r, b = 100.0, 110.0, 1.0, 0.03, 0.01
    price = gbsm_price(S, K, T, r, b, true_vol, kind)
    assert implied_vol(price, S, K, T, r, b, kind) == pytest.approx(true_vol, abs=1e-6)


def test_implied_vol_rejects_arbitrage_price():
    with pytest.raises(ValueError):
        implied_vol(150.0, 100, 100, 1.0, 0.03, 0.03, "call")  # call > spot: impossible


# --- Block 6: edge cases -----------------------------------------------------
def test_expired_option_is_intrinsic():
    assert gbsm_price(110, 100, 0.0, 0.05, 0.05, 0.2, "call") == pytest.approx(10.0)
    assert gbsm_price(110, 100, 0.0, 0.05, 0.05, 0.2, "put") == 0.0


def test_vectorised_over_spot():
    spots = np.array([80.0, 100.0, 120.0])
    prices = gbsm_price(spots, 100, 1.0, 0.03, 0.03, 0.2, "call")
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) > 0)  # call price increases with spot
