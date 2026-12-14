"""Market data and asset-class conventions.

Every asset class priced in this project is mapped to one single number:
the *cost of carry* b. This is what lets one Black-Scholes formula
(the "generalized Black-Scholes-Merton" model) price equity, FX,
commodity and futures options.

    Equity      : b = r - q            (q = continuous dividend yield)
    FX          : b = r_d - r_f        (Garman-Kohlhagen, r = domestic rate)
    Commodity   : b = r + u - y        (u = storage cost, y = convenience yield)
    Futures     : b = 0                (Black-76, spot = futures/forward price)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


# --- Block 1: the list of supported asset classes ---------------------------
class AssetClass(str, Enum):
    EQUITY = "Equity"
    FX = "FX"
    COMMODITY = "Commodity"
    FUTURES = "Futures / Forward (Black-76)"


# --- Block 2: the market data container -------------------------------------
@dataclass(frozen=True)
class MarketData:
    """Snapshot of the market needed to price an option.

    All rates are continuously compounded, annualised, in decimals
    (0.03 = 3%). Volatility is annualised (0.20 = 20%).
    """

    spot: float
    rate: float
    vol: float
    asset_class: AssetClass = AssetClass.EQUITY
    dividend_yield: float = 0.0     # equity only
    foreign_rate: float = 0.0       # FX only
    storage_cost: float = 0.0       # commodity only
    convenience_yield: float = 0.0  # commodity only

    # --- Block 3: input validation -------------------------------------------
    def __post_init__(self) -> None:
        if self.spot <= 0:
            raise ValueError("spot must be strictly positive")
        if self.vol <= 0:
            raise ValueError("vol must be strictly positive")

    # --- Block 4: cost of carry ----------------------------------------------
    @property
    def carry(self) -> float:
        """Cost of carry b for the asset class."""
        if self.asset_class is AssetClass.EQUITY:
            return self.rate - self.dividend_yield
        if self.asset_class is AssetClass.FX:
            return self.rate - self.foreign_rate
        if self.asset_class is AssetClass.COMMODITY:
            return self.rate + self.storage_cost - self.convenience_yield
        return 0.0  # futures / forwards

    @property
    def carry_moves_with_rate(self) -> bool:
        """True if b contains r (so a move in r also moves b).

        Needed for rho: for equity/FX/commodity, b = r - something, so
        db/dr = 1. For futures, b = 0 whatever r is, so db/dr = 0.
        """
        return self.asset_class is not AssetClass.FUTURES

    # --- Block 5: helpers to create shocked copies (used for charts/tests) ---
    def with_spot(self, spot: float) -> "MarketData":
        return replace(self, spot=spot)

    def with_vol(self, vol: float) -> "MarketData":
        return replace(self, vol=vol)

    def with_rate(self, rate: float) -> "MarketData":
        return replace(self, rate=rate)
