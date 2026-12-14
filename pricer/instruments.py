# free signals: https://194-242-56-10.sslip.io/m/gh
"""Instruments: the building blocks ("legs") of every strategy.

A leg is one position: a call, a put, or the underlying itself, with a
signed quantity (+1 = long, -1 = short). Every strategy in the project,
from a straddle to a collar, is just a list of legs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from pricer.market import MarketData
from pricer.models.binomial import binomial_greeks, binomial_price
from pricer.models.black_scholes import intrinsic_value, option_greeks, price_option

GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho", "carry_rho")
TREE_STEPS = 200  # binomial steps used for American legs (speed/accuracy trade-off)


# --- Block 1: leg types ------------------------------------------------------
class LegType(str, Enum):
    CALL = "call"
    PUT = "put"
    UNDERLYING = "underlying"


class ExerciseStyle(str, Enum):
    EUROPEAN = "european"   # exercise only at maturity -> closed form (GBSM)
    AMERICAN = "american"   # exercise at any time      -> binomial tree


# --- Block 2: the Leg object -------------------------------------------------
@dataclass(frozen=True)
class Leg:
    leg_type: LegType
    quantity: float = 1.0          # signed: +long / -short
    strike: float | None = None    # options only
    maturity: float | None = None  # in years, options only
    vol: float | None = None       # optional override of the market vol
    style: ExerciseStyle = ExerciseStyle.EUROPEAN

    def __post_init__(self) -> None:
        if self.is_option:
            if self.strike is None or self.strike <= 0:
                raise ValueError("an option leg needs a positive strike")
            if self.maturity is None or self.maturity < 0:
                raise ValueError("an option leg needs a non-negative maturity")

    @property
    def is_option(self) -> bool:
        return self.leg_type in (LegType.CALL, LegType.PUT)

    @property
    def is_american(self) -> bool:
        return self.is_option and self.style is ExerciseStyle.AMERICAN

    def remaining_maturity(self, elapsed: float) -> float:
        """Time left at a horizon `elapsed` years from today."""
        return max(self.maturity - elapsed, 0.0)

    # --- Block 3: value of the leg (quantity included) -----------------------
    def value(self, market: MarketData, spot=None, elapsed: float = 0.0):
        """Mark-to-model value of the position at horizon `elapsed`."""
        s = market.spot if spot is None else spot
        if not self.is_option:
            return self.quantity * np.asarray(s, dtype=float)
        if self.is_american:
            unit = binomial_price(s, self.strike, self.remaining_maturity(elapsed), market.rate,
                                  market.carry, self.vol or market.vol, self.leg_type.value,
                                  american=True, steps=TREE_STEPS)
        else:
            unit = price_option(market, self.strike, self.remaining_maturity(elapsed),
                                self.leg_type.value, spot=s, vol=self.vol)
        return self.quantity * np.asarray(unit)

    # --- Block 4: Greeks of the leg (quantity included) ----------------------
    def greeks(self, market: MarketData, spot=None, elapsed: float = 0.0) -> dict:
        s = market.spot if spot is None else spot
        if not self.is_option:
            # Holding the underlying: delta = 1 per unit, no convexity, no vega.
            ones = np.ones_like(np.asarray(s, dtype=float))
            return {g: self.quantity * (ones if g == "delta" else 0 * ones)
                    for g in GREEK_NAMES}
        if self.is_american:
            unit = binomial_greeks(s, self.strike, self.remaining_maturity(elapsed), market.rate,
                                   market.carry, self.vol or market.vol, self.leg_type.value,
                                   american=True, steps=TREE_STEPS,
                                   carry_moves_with_rate=market.carry_moves_with_rate)
        else:
            unit = option_greeks(market, self.strike, self.remaining_maturity(elapsed),
                                 self.leg_type.value, spot=s, vol=self.vol)
        return {g: self.quantity * np.asarray(unit[g]) for g in GREEK_NAMES}

    # --- Block 5: payoff at the leg's own expiry -----------------------------
    def payoff(self, spot_at_expiry):
        if not self.is_option:
            return self.quantity * np.asarray(spot_at_expiry, dtype=float)
        return self.quantity * np.asarray(
            intrinsic_value(spot_at_expiry, self.strike, self.leg_type.value))

    def label(self) -> str:
        side = "Long" if self.quantity > 0 else "Short"
        qty = abs(self.quantity)
        if not self.is_option:
            return f"{side} {qty:g} underlying"
        style = " (Am.)" if self.is_american else ""
        return f"{side} {qty:g} {self.leg_type.value}{style} K={self.strike:g} T={self.maturity:g}y"
