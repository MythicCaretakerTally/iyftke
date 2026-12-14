# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Strategies = portfolios of legs, plus a library of classic presets.

Key idea: pricing is LINEAR. The price (and every Greek) of a strategy is
the sum of the prices (and Greeks) of its legs, weighted by quantity.
So one generic Strategy class covers straddles, butterflies, condors,
collars, calendars... without any strategy-specific pricing code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from pricer.instruments import GREEK_NAMES, Leg, LegType
from pricer.market import MarketData


# --- Block 1: the Strategy object --------------------------------------------
@dataclass
class Strategy:
    name: str
    legs: list[Leg] = field(default_factory=list)
    description: str = ""

    # --- Block 2: price and Greeks today = sum over legs ---------------------
    def price(self, market: MarketData) -> float:
        """Net premium: > 0 means you pay (debit), < 0 means you receive (credit)."""
        return float(sum(np.asarray(leg.value(market)) for leg in self.legs))

    def greeks(self, market: MarketData, spot=None, elapsed: float = 0.0) -> dict:
        total = {g: 0.0 for g in GREEK_NAMES}
        for leg in self.legs:
            leg_g = leg.greeks(market, spot=spot, elapsed=elapsed)
            for g in GREEK_NAMES:
                total[g] = total[g] + leg_g[g]
        return total

    # --- Block 3: value and P&L at a future horizon --------------------------
    @property
    def first_expiry(self) -> float:
        """Earliest option expiry (the natural horizon for the payoff chart)."""
        maturities = [leg.maturity for leg in self.legs if leg.is_option]
        return min(maturities) if maturities else 0.0

    def value_at(self, market: MarketData, spots, elapsed: float = 0.0) -> np.ndarray:
        """Value of the whole strategy if spot = `spots` after `elapsed` years.

        Legs already expired are worth their payoff; legs still alive are
        re-priced with Black-Scholes on their remaining maturity
        (this is what makes calendar spreads work).
        Vol and rates are assumed unchanged.
        """
        spots = np.asarray(spots, dtype=float)
        return sum(np.asarray(leg.value(market, spot=spots, elapsed=elapsed))
                   for leg in self.legs)

    def pnl_at(self, market: MarketData, spots, elapsed: float = 0.0) -> np.ndarray:
        """P&L vs today's cost (financing of the premium ignored)."""
        return self.value_at(market, spots, elapsed) - self.price(market)

    # --- Block 4: breakevens -------------------------------------------------
    def breakevens(self, market: MarketData, spots, elapsed: float | None = None) -> list[float]:
        """Spots where the P&L at the horizon crosses zero (linear interpolation)."""
        horizon = self.first_expiry if elapsed is None else elapsed
        spots = np.asarray(spots, dtype=float)
        pnl = self.pnl_at(market, spots, horizon)
        result = []
        for i in range(len(spots) - 1):
            if pnl[i] == 0:
                result.append(float(spots[i]))
            elif pnl[i] * pnl[i + 1] < 0:
                w = pnl[i] / (pnl[i] - pnl[i + 1])
                result.append(float(spots[i] + w * (spots[i + 1] - spots[i])))
        return result


# --- Block 5: preset library --------------------------------------------------
# Every builder has the same signature (spot, maturity, width) so the app can
# call any of them the same way. Strikes are set at spot * (1 +/- width).
def _k(spot: float, shift: float) -> float:
    return float(spot * (1 + shift))


def long_call(spot, T, w):
    return Strategy("Long call", [Leg(LegType.CALL, 1, _k(spot, 0), T)],
                    "Bullish, limited loss (premium), unlimited upside.")


def long_put(spot, T, w):
    return Strategy("Long put", [Leg(LegType.PUT, 1, _k(spot, 0), T)],
                    "Bearish, limited loss (premium).")


def long_straddle(spot, T, w):
    K = _k(spot, 0)
    return Strategy("Long straddle",
                    [Leg(LegType.CALL, 1, K, T), Leg(LegType.PUT, 1, K, T)],
                    "Long volatility: profits from a large move in either direction.")


def short_straddle(spot, T, w):
    K = _k(spot, 0)
    return Strategy("Short straddle",
                    [Leg(LegType.CALL, -1, K, T), Leg(LegType.PUT, -1, K, T)],
                    "Short volatility: collects premium, unlimited risk on big moves.")


def long_strangle(spot, T, w):
    return Strategy("Long strangle",
                    [Leg(LegType.PUT, 1, _k(spot, -w), T), Leg(LegType.CALL, 1, _k(spot, w), T)],
                    "Cheaper than a straddle, needs a bigger move.")


def bull_call_spread(spot, T, w):
    return Strategy("Bull call spread",
                    [Leg(LegType.CALL, 1, _k(spot, 0), T), Leg(LegType.CALL, -1, _k(spot, w), T)],
                    "Moderately bullish; upside capped to cheapen the call.")


def bear_put_spread(spot, T, w):
    return Strategy("Bear put spread",
                    [Leg(LegType.PUT, 1, _k(spot, 0), T), Leg(LegType.PUT, -1, _k(spot, -w), T)],
                    "Moderately bearish; downside capture capped.")


def call_butterfly(spot, T, w):
    return Strategy("Long call butterfly",
                    [Leg(LegType.CALL, 1, _k(spot, -w), T),
                     Leg(LegType.CALL, -2, _k(spot, 0), T),
                     Leg(LegType.CALL, 1, _k(spot, w), T)],
                    "Bets on the spot pinning the middle strike; short vol, limited risk.")


def iron_condor(spot, T, w):
    return Strategy("Short iron condor",
                    [Leg(LegType.PUT, 1, _k(spot, -2 * w), T),
                     Leg(LegType.PUT, -1, _k(spot, -w), T),
                     Leg(LegType.CALL, -1, _k(spot, w), T),
                     Leg(LegType.CALL, 1, _k(spot, 2 * w), T)],
                    "Range-bound view: short strangle protected by long wings.")


def risk_reversal(spot, T, w):
    return Strategy("Risk reversal (long call / short put)",
                    [Leg(LegType.PUT, -1, _k(spot, -w), T), Leg(LegType.CALL, 1, _k(spot, w), T)],
                    "Bullish, often near zero cost; its price reflects the vol skew.")


def collar(spot, T, w):
    return Strategy("Collar",
                    [Leg(LegType.UNDERLYING, 1),
                     Leg(LegType.PUT, 1, _k(spot, -w), T),
                     Leg(LegType.CALL, -1, _k(spot, w), T)],
                    "Hold the asset, buy downside protection financed by selling upside.")


def covered_call(spot, T, w):
    return Strategy("Covered call",
                    [Leg(LegType.UNDERLYING, 1), Leg(LegType.CALL, -1, _k(spot, w), T)],
                    "Hold the asset and sell an OTM call to earn premium.")


def protective_put(spot, T, w):
    return Strategy("Protective put",
                    [Leg(LegType.UNDERLYING, 1), Leg(LegType.PUT, 1, _k(spot, -w), T)],
                    "Hold the asset and insure it with a put.")


def call_calendar(spot, T, w):
    K = _k(spot, 0)
    return Strategy("Call calendar spread",
                    [Leg(LegType.CALL, -1, K, T), Leg(LegType.CALL, 1, K, 2 * T)],
                    "Sell short-dated, buy long-dated: earns theta, long vega.")


PRESETS: dict[str, Callable[[float, float, float], Strategy]] = {
    "Long call": long_call,
    "Long put": long_put,
    "Long straddle": long_straddle,
    "Short straddle": short_straddle,
    "Long strangle": long_strangle,
    "Bull call spread": bull_call_spread,
    "Bear put spread": bear_put_spread,
    "Long call butterfly": call_butterfly,
    "Short iron condor": iron_condor,
    "Risk reversal": risk_reversal,
    "Collar": collar,
    "Covered call": covered_call,
    "Protective put": protective_put,
    "Call calendar spread": call_calendar,
}


def build_preset(name: str, spot: float, maturity: float, width: float = 0.05) -> Strategy:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {list(PRESETS)}")
    return PRESETS[name](spot, maturity, width)
