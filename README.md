> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Derivatives Pricer

A Python pricing engine for multi-asset derivatives, paired with an interactive strategy builder built on Streamlit.

![tests](https://github.com/gaspardboissier/derivatives-pricer/actions/workflows/tests.yml/badge.svg)

**Live demo:** _coming soon (Streamlit Community Cloud)_

![app screenshot](docs/app_screenshot.png)

## What it does (v0.2)

- Prices **European calls and puts** on **equity, FX, commodities and futures** using a single, generalized Black-Scholes-Merton engine (cost-of-carry formulation: Merton, Garman-Kohlhagen, Black-76).
- Computes **analytic Greeks** — delta, gamma, vega, theta, rho and carry rho — each one validated against finite differences.
- Solves for **implied volatility** with Brent's method, including no-arbitrage bounds checks.
- Includes a **strategy builder**: 14 presets (straddle, strangle, spreads, butterfly, iron condor, risk reversal, collar, covered call, protective put, calendar...) along with fully editable legs.
- Provides **interactive charts**: P&L at expiry and today, with profit/loss zones and breakevens; a what-if panel (spot move, days forward, vol change); a spot × time risk grid; and Greeks plotted against spot through time.
- Supports **American options**, letting any leg switch to American exercise, priced on a Cox-Ross-Rubinstein binomial tree.
- Offers a **numerical methods lab** that prices a single option four ways — closed form, binomial tree, Monte Carlo (antithetic + control variates, 95% confidence intervals) and a Crank-Nicolson PDE solver (Rannacher smoothing) — complete with convergence charts and the early-exercise boundary.

![risk grid](docs/risk_grid.png)

![pricing lab](docs/pricing_lab.png)

## Quick start

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/derivatives-pricer.git
cd derivatives-pricer
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                              # run the test suite
streamlit run app/streamlit_app.py  # launch the app
```

You can also use the engine directly from Python:

```python
from pricer import MarketData, AssetClass, build_preset, to_market_units

mkt = MarketData(spot=100, rate=0.03, vol=0.20, asset_class=AssetClass.EQUITY, dividend_yield=0.01)
straddle = build_preset("Long straddle", spot=100, maturity=0.5)
print(straddle.price(mkt))                                    # net premium
print(to_market_units(straddle.greeks(mkt)))                  # desk-convention Greeks
```

## Project structure

```
pricer/
  market.py               MarketData + asset classes -> cost of carry b
  models/black_scholes.py generalized BSM: price, Greeks, implied vol
  models/binomial.py      CRR tree (European & American), tree Greeks
  models/monte_carlo.py   GBM simulation, variance reduction, confidence intervals
  models/finite_difference.py  Crank-Nicolson PDE solver, early-exercise boundary
  instruments.py          Leg = one position (call / put / underlying)
  strategies.py           Strategy = list of legs + preset library
app/streamlit_app.py      interactive front-end (layout and interactions)
app/theme.py              visual identity: colours, CSS, chart style, HTML components
.streamlit/config.toml    Streamlit theme (fonts, colours)
tests/                    pytest suite (84 tests: textbook values, parity, Greeks, convergence)
```

## Validation

Prices are checked against published values (Hull; Haug, *The Complete Guide to Option Pricing Formulas*)
for each asset class, plus put-call parity, Greeks vs bump-and-reprice, implied-vol round trips and
no-arbitrage shape checks on strategies (butterfly payoff >= 0, bounded condor loss...).
Numerical methods are checked against the closed form (European) and against each other and
Hull's benchmark (American put), with Monte Carlo prices required to fall within their confidence interval.

## Roadmap

| Step | Content | Status |
|---|---|---|
| 1 | Generalized BSM, Greeks, implied vol, strategy builder, app MVP | done |
| 2 | Numerical methods: binomial tree (American options), Monte Carlo, finite differences (Crank-Nicolson), convergence charts | done |
| 3 | Exotics: barriers (8 types incl. down-and-in put), digitals, Asians, lookbacks; in-out parity tests | planned |
| 4 | Rates: discount curve, caps/floors and swaptions (Black-76 & Bachelier); live market data APIs | planned |
| 5 | Volatility smile/surface (SVI), structured products (reverse convertible, autocall), deployment & polish | planned |

## License

MIT


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
