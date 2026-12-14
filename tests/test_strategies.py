"""Tests of legs, strategies and presets."""

import numpy as np
import pytest

from pricer import AssetClass, Leg, LegType, MarketData, PRESETS, build_preset
from pricer.models.black_scholes import gbsm_price

MKT = MarketData(100.0, 0.03, 0.2, AssetClass.EQUITY, dividend_yield=0.01)
GRID = np.linspace(40, 160, 2401)


# --- Block 1: linearity -------------------------------------------------------
def test_straddle_equals_call_plus_put():
    s = build_preset("Long straddle", 100, 0.5)
    b = MKT.carry
    expected = gbsm_price(100, 100, 0.5, 0.03, b, 0.2, "call") + gbsm_price(100, 100, 0.5, 0.03, b, 0.2, "put")
    assert s.price(MKT) == pytest.approx(expected)


def test_short_is_minus_long():
    long_ = build_preset("Long straddle", 100, 0.5)
    short = build_preset("Short straddle", 100, 0.5)
    assert short.price(MKT) == pytest.approx(-long_.price(MKT))
    for g in ("delta", "gamma", "vega", "theta"):
        assert float(short.greeks(MKT)[g]) == pytest.approx(-float(long_.greeks(MKT)[g]))


# --- Block 2: no-arbitrage shape checks ---------------------------------------
def test_butterfly_payoff_non_negative_and_price_positive():
    s = build_preset("Long call butterfly", 100, 0.5, 0.1)
    assert np.all(s.value_at(MKT, GRID, s.first_expiry) >= -1e-12)
    assert s.price(MKT) > 0  # a non-negative payoff cannot cost a negative amount


def test_iron_condor_max_loss_is_bounded():
    s = build_preset("Short iron condor", 100, 0.5, 0.05)
    pnl = s.pnl_at(MKT, GRID, s.first_expiry)
    wing = 100 * 0.05  # distance between short and long strikes
    # worst case at expiry: lose the wing, keep the credit (price < 0 = credit received)
    assert pnl.min() == pytest.approx(-wing - s.price(MKT), abs=1e-6)


def test_same_strike_call_minus_put_is_a_forward():
    T, K = 1.0, 100.0
    synth = [Leg(LegType.CALL, 1, K, T), Leg(LegType.PUT, -1, K, T)]
    from pricer import Strategy
    s = Strategy("synthetic forward", synth)
    assert float(s.greeks(MKT)["delta"]) == pytest.approx(np.exp((MKT.carry - MKT.rate) * T))
    assert float(s.greeks(MKT)["gamma"]) == pytest.approx(0.0, abs=1e-12)


# --- Block 3: breakevens -------------------------------------------------------
def test_straddle_breakevens_are_strike_plus_minus_premium():
    s = build_preset("Long straddle", 100, 0.5)
    lo, hi = s.breakevens(MKT, GRID)
    prem = s.price(MKT)
    assert lo == pytest.approx(100 - prem, abs=1e-3)
    assert hi == pytest.approx(100 + prem, abs=1e-3)


# --- Block 4: calendar spread uses the remaining maturity ---------------------
def test_calendar_long_leg_still_alive_at_first_expiry():
    s = build_preset("Call calendar spread", 100, 0.25)
    v = s.value_at(MKT, np.array([100.0]), s.first_expiry)[0]
    remaining = gbsm_price(100, 100, 0.25, 0.03, MKT.carry, 0.2, "call")
    assert v == pytest.approx(remaining)  # short leg expired ATM (=0), long leg has 0.25y left


# --- Block 5: every preset builds and prices -----------------------------------
@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_prices(name):
    s = build_preset(name, 100, 0.5)
    assert np.isfinite(s.price(MKT))
    assert len(s.legs) >= 1


@pytest.mark.parametrize("asset", list(AssetClass))
def test_works_for_every_asset_class(asset):
    m = MarketData(1.10 if asset is AssetClass.FX else 100.0, 0.03, 0.15, asset,
                   dividend_yield=0.01, foreign_rate=0.02, storage_cost=0.01, convenience_yield=0.02)
    s = build_preset("Long straddle", m.spot, 0.5)
    assert s.price(m) > 0
