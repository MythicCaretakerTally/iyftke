# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Generalized Black-Scholes-Merton (GBSM) model.

One closed-form formula prices European calls and puts on equity, FX,
commodities and futures, thanks to the cost-of-carry parameter b
(see pricer/market.py):

    d1 = [ln(S/K) + (b + sigma^2/2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)
    Call = S e^{(b-r)T} N(d1) - K e^{-rT} N(d2)
    Put  = K e^{-rT} N(-d2)  - S e^{(b-r)T} N(-d1)

Reference: E. G. Haug, "The Complete Guide to Option Pricing Formulas".

All functions accept `spot` as a float OR a numpy array, so the same code
prices one option or a whole grid of spots (for the payoff charts).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from pricer.market import MarketData

OptionType = Literal["call", "put"]


# --- Block 1: small utilities ------------------------------------------------
def _check_type(option_type: str) -> None:
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _to_output(x: np.ndarray) -> float | np.ndarray:
    """Return a plain float when the input was a scalar, an array otherwise."""
    return float(x) if np.ndim(x) == 0 else x


def intrinsic_value(spot, strike: float, option_type: OptionType):
    """Payoff at expiry: max(S-K, 0) for a call, max(K-S, 0) for a put."""
    _check_type(option_type)
    s = np.asarray(spot, dtype=float)
    out = np.maximum(s - strike, 0.0) if option_type == "call" else np.maximum(strike - s, 0.0)
    return _to_output(out)


# --- Block 2: d1 and d2 ------------------------------------------------------
def _d1_d2(spot, strike, maturity, carry, vol):
    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (carry + 0.5 * vol**2) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    return d1, d2


# --- Block 3: the price ------------------------------------------------------
def gbsm_price(spot, strike: float, maturity: float, rate: float, carry: float,
               vol: float, option_type: OptionType):
    """Price of a European option under generalized Black-Scholes-Merton."""
    _check_type(option_type)
    s = np.asarray(spot, dtype=float)

    # At or after expiry the option is worth its payoff.
    if maturity <= 0:
        return intrinsic_value(s, strike, option_type)

    d1, d2 = _d1_d2(s, strike, maturity, carry, vol)
    df_r = np.exp(-rate * maturity)              # discount factor e^{-rT}
    df_b = np.exp((carry - rate) * maturity)     # carry factor e^{(b-r)T}

    if option_type == "call":
        price = s * df_b * norm.cdf(d1) - strike * df_r * norm.cdf(d2)
    else:
        price = strike * df_r * norm.cdf(-d2) - s * df_b * norm.cdf(-d1)
    return _to_output(price)


# --- Block 4: the Greeks (analytic) ------------------------------------------
def gbsm_greeks(spot, strike: float, maturity: float, rate: float, carry: float,
                vol: float, option_type: OptionType,
                carry_moves_with_rate: bool = True) -> dict:
    """Analytic Greeks in raw mathematical units.

    delta     = dV/dS
    gamma     = d2V/dS2
    vega      = dV/dsigma          (per 1.00 of vol, i.e. per 100 vol points)
    theta     = dV/dt              (per year of calendar time; = -dV/dT)
    rho       = dV/dr              (per 1.00 of rate; includes the effect of r on b)
    carry_rho = dV/db              (sensitivity to the cost of carry; for FX,
                                    -carry_rho is the foreign-rate rho)
    Use `to_market_units` to convert into desk conventions.
    """
    _check_type(option_type)
    s = np.asarray(spot, dtype=float)

    # Expired option: delta is 0 or +/-1, every other Greek is 0.
    if maturity <= 0:
        if option_type == "call":
            delta = (s > strike).astype(float)
        else:
            delta = -(s < strike).astype(float)
        zero = np.zeros_like(s)
        return {k: _to_output(v) for k, v in {
            "delta": delta, "gamma": zero, "vega": zero,
            "theta": zero, "rho": zero, "carry_rho": zero}.items()}

    sqrt_t = np.sqrt(maturity)
    d1, d2 = _d1_d2(s, strike, maturity, carry, vol)
    df_r = np.exp(-rate * maturity)
    df_b = np.exp((carry - rate) * maturity)
    pdf_d1 = norm.pdf(d1)  # standard normal density n(d1)

    # Gamma and vega are identical for calls and puts.
    gamma = df_b * pdf_d1 / (s * vol * sqrt_t)
    vega = s * df_b * pdf_d1 * sqrt_t
    time_decay = -s * df_b * pdf_d1 * vol / (2 * sqrt_t)  # common part of theta

    if option_type == "call":
        delta = df_b * norm.cdf(d1)
        theta = (time_decay
                 - (carry - rate) * s * df_b * norm.cdf(d1)
                 - rate * strike * df_r * norm.cdf(d2))
        carry_rho = maturity * s * df_b * norm.cdf(d1)
    else:
        delta = df_b * (norm.cdf(d1) - 1.0)
        theta = (time_decay
                 + (carry - rate) * s * df_b * norm.cdf(-d1)
                 + rate * strike * df_r * norm.cdf(-d2))
        carry_rho = -maturity * s * df_b * norm.cdf(-d1)

    # Rho: r appears in the discounting (-T * V) and, for equity/FX/commodity,
    # also inside b (chain rule: dV/db * db/dr with db/dr = 1).
    price = np.asarray(gbsm_price(s, strike, maturity, rate, carry, vol, option_type))
    rho = -maturity * price + (carry_rho if carry_moves_with_rate else 0.0)

    return {k: _to_output(v) for k, v in {
        "delta": delta, "gamma": gamma, "vega": vega,
        "theta": theta, "rho": rho, "carry_rho": carry_rho}.items()}


def to_market_units(greeks: dict) -> dict:
    """Convert raw Greeks into the units a trading desk quotes.

    vega      -> per 1 vol point (1%)
    theta     -> per calendar day
    rho       -> per 1% move in rates
    carry_rho -> per 1% move in carry
    """
    out = dict(greeks)
    out["vega"] = greeks["vega"] / 100
    out["theta"] = greeks["theta"] / 365
    out["rho"] = greeks["rho"] / 100
    out["carry_rho"] = greeks["carry_rho"] / 100
    return out


# --- Block 5: implied volatility ---------------------------------------------
def implied_vol(target_price: float, spot: float, strike: float, maturity: float,
                rate: float, carry: float, option_type: OptionType,
                lower: float = 1e-6, upper: float = 5.0) -> float:
    """Volatility that makes the GBSM price equal `target_price`.

    The price is strictly increasing in vol (vega > 0), so there is at most
    one solution. We first check the no-arbitrage bounds, then solve with
    Brent's method (a robust bracketing root finder).
    """
    _check_type(option_type)
    if maturity <= 0:
        raise ValueError("implied vol is undefined for an expired option")

    fwd_part = spot * np.exp((carry - rate) * maturity)   # S e^{(b-r)T}
    strike_part = strike * np.exp(-rate * maturity)       # K e^{-rT}
    if option_type == "call":
        lo_bound, hi_bound = max(fwd_part - strike_part, 0.0), fwd_part
    else:
        lo_bound, hi_bound = max(strike_part - fwd_part, 0.0), strike_part
    if not lo_bound < target_price < hi_bound:
        raise ValueError(
            f"price {target_price:.6f} outside no-arbitrage bounds "
            f"({lo_bound:.6f}, {hi_bound:.6f})")

    def objective(vol: float) -> float:
        return gbsm_price(spot, strike, maturity, rate, carry, vol, option_type) - target_price

    return brentq(objective, lower, upper, xtol=1e-10)


# --- Block 6: convenience wrappers taking a MarketData object ----------------
def price_option(market: MarketData, strike: float, maturity: float,
                 option_type: OptionType, spot=None, vol: float | None = None):
    """Price using a MarketData snapshot. `spot` can override (e.g. a grid)."""
    s = market.spot if spot is None else spot
    v = market.vol if vol is None else vol
    return gbsm_price(s, strike, maturity, market.rate, market.carry, v, option_type)


def option_greeks(market: MarketData, strike: float, maturity: float,
                  option_type: OptionType, spot=None, vol: float | None = None) -> dict:
    s = market.spot if spot is None else spot
    v = market.vol if vol is None else vol
    return gbsm_greeks(s, strike, maturity, market.rate, market.carry, v,
                       option_type, market.carry_moves_with_rate)
