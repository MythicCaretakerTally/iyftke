# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""derivatives-pricer: multi-asset derivatives pricing engine."""

from pricer.instruments import ExerciseStyle, Leg, LegType
from pricer.market import AssetClass, MarketData
from pricer.models.black_scholes import (
    gbsm_greeks,
    gbsm_price,
    implied_vol,
    option_greeks,
    price_option,
    to_market_units,
)
from pricer.models.binomial import binomial_greeks, binomial_price
from pricer.models.finite_difference import FDResult, fd_price
from pricer.models.monte_carlo import MCResult, mc_european, simulate_paths
from pricer.strategies import PRESETS, Strategy, build_preset

__version__ = "0.2.0"

__all__ = [
    "AssetClass", "MarketData", "Leg", "LegType", "Strategy", "PRESETS",
    "build_preset", "gbsm_price", "gbsm_greeks", "implied_vol",
    "price_option", "option_greeks", "to_market_units", "ExerciseStyle",
    "binomial_price", "binomial_greeks", "mc_european", "simulate_paths", "MCResult",
    "fd_price", "FDResult",
]
