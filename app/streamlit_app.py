"""Interactive front-end: build an options strategy, price it, explore scenarios.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""

# --- Block 0: make `pricer` (repo root) and `theme` (this folder) importable --
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as ui
from pricer import AssetClass, ExerciseStyle, Leg, LegType, MarketData, Strategy, build_preset
from pricer.instruments import GREEK_NAMES
from pricer.models.binomial import binomial_price
from pricer.models.black_scholes import gbsm_price, to_market_units
from pricer.models.finite_difference import fd_price
from pricer.models.monte_carlo import mc_european

st.set_page_config(page_title="Derivatives Pricer", page_icon="📈", layout="wide",
                   initial_sidebar_state="auto")
ui.inject_css()

# --- Block 1: vocabulary of the app -------------------------------------------
DEFAULT_SPOT = {AssetClass.EQUITY: 100.0, AssetClass.FX: 1.08,
                AssetClass.COMMODITY: 75.0, AssetClass.FUTURES: 100.0}
STRATEGY_GROUPS = {
    "Directional": ["Long call", "Long put", "Bull call spread", "Bear put spread", "Risk reversal"],
    "Volatility": ["Long straddle", "Short straddle", "Long strangle", "Long call butterfly",
                   "Short iron condor", "Call calendar spread"],
    "Hedging & income": ["Protective put", "Covered call", "Collar"],
}
TENORS = {"1W": 7 / 365, "1M": 1 / 12, "2M": 2 / 12, "3M": 0.25, "6M": 0.5, "9M": 0.75,
          "1Y": 1.0, "18M": 1.5, "2Y": 2.0, "3Y": 3.0}
GREEK_LABELS = {"delta": "Delta", "gamma": "Gamma", "vega": "Vega (per vol point)",
                "theta": "Theta (per day)", "rho": "Rho (per 1% rates)",
                "carry_rho": "Carry rho (per 1% carry)"}


def decimals_for(spot: float) -> int:
    """FX quotes need 4 decimals, everything else 2."""
    return 4 if spot < 10 else 2


# --- Block 2: market inputs (sidebar) -------------------------------------------
def market_inputs() -> MarketData:
    with st.sidebar:
        st.markdown("### Market")
        asset = st.selectbox("Asset class", list(AssetClass), format_func=lambda a: a.value)
        d = decimals_for(DEFAULT_SPOT[asset])
        spot_label = {AssetClass.FX: "Spot (domestic per 1 foreign)",
                      AssetClass.FUTURES: "Futures price"}.get(asset, "Spot")
        spot = st.number_input(spot_label, min_value=1e-6, value=DEFAULT_SPOT[asset],
                               step=0.01 if d == 4 else 1.0, format=f"%.{d}f")
        vol = st.slider("Volatility (%)", 1.0, 100.0, 20.0, 0.5) / 100
        rate_label = "Domestic rate r_d (%)" if asset is AssetClass.FX else "Risk-free rate (%)"
        rate = st.number_input(rate_label, value=3.0, step=0.25, format="%.2f") / 100

        extra = {}
        if asset is AssetClass.EQUITY:
            extra["dividend_yield"] = st.number_input("Dividend yield (%)", value=1.0, step=0.25,
                                                      format="%.2f") / 100
        elif asset is AssetClass.FX:
            extra["foreign_rate"] = st.number_input("Foreign rate r_f (%)", value=2.0, step=0.25,
                                                    format="%.2f") / 100
        elif asset is AssetClass.COMMODITY:
            extra["storage_cost"] = st.number_input("Storage cost (%)", value=1.0, step=0.25,
                                                    format="%.2f") / 100
            extra["convenience_yield"] = st.number_input("Convenience yield (%)", value=2.0,
                                                         step=0.25, format="%.2f") / 100
        market = MarketData(spot, rate, vol, asset, **extra)
        st.caption(f"Cost of carry b = {market.carry:.2%}. It is the only parameter that "
                   "changes between asset classes in the model.")
    return market


# --- Block 3: strategy builder ------------------------------------------------
def strategy_builder(market: MarketData) -> Strategy:
    ui.section("Build a strategy")
    group = st.segmented_control("Market view", list(STRATEGY_GROUPS), default="Volatility",
                                 key="group") or "Volatility"
    options = STRATEGY_GROUPS[group]
    preset = st.pills("Strategy", options, default=options[0], key=f"preset-{group}") or options[0]

    c3, c4 = st.columns(2)
    tenor = c3.select_slider("Maturity", options=list(TENORS), value="6M")
    width = c4.slider("Strike spacing (% of spot)", 1.0, 30.0, 5.0, 0.5) / 100
    base = build_preset(preset, market.spot, TENORS[tenor], width)
    st.markdown(f'<div class="dp-note">{ui.esc(base.description)} Edit any leg below: '
                f'side and size, strike, maturity, European or American exercise.</div>',
                unsafe_allow_html=True)

    d = decimals_for(market.spot)
    table = pd.DataFrame([{
        "Type": leg.leg_type.value,
        "Quantity": leg.quantity,
        "Strike": leg.strike,
        "Maturity (y)": leg.maturity,
        "Exercise": leg.style.value if leg.is_option else None,
    } for leg in base.legs])
    edited = st.data_editor(
        table, num_rows="dynamic", width="stretch", hide_index=True,
        key=f"legs-{preset}-{tenor}-{width}-{market.spot}-{market.asset_class.value}",
        column_config={
            "Type": st.column_config.SelectboxColumn(options=[t.value for t in LegType], required=True),
            "Quantity": st.column_config.NumberColumn(help="Positive = long, negative = short", step=1.0),
            "Strike": st.column_config.NumberColumn(format=f"%.{d}f"),
            "Maturity (y)": st.column_config.NumberColumn(format="%.3f"),
            "Exercise": st.column_config.SelectboxColumn(
                options=[x.value for x in ExerciseStyle],
                help="american = can be exercised any day (priced on a binomial tree)"),
        },
    )

    legs = []
    for i, row in edited.iterrows():
        try:
            leg_type = LegType(row["Type"])
            if leg_type is LegType.UNDERLYING:
                legs.append(Leg(leg_type, float(row["Quantity"])))
                continue
            if pd.isna(row["Strike"]) or pd.isna(row["Maturity (y)"]):
                raise ValueError("missing strike or maturity")
            style = ExerciseStyle(row["Exercise"]) if pd.notna(row.get("Exercise")) else ExerciseStyle.EUROPEAN
            legs.append(Leg(leg_type, float(row["Quantity"]), float(row["Strike"]),
                            float(row["Maturity (y)"]), style=style))
        except (ValueError, TypeError):
            st.warning(f"Row {i + 1} is incomplete, so it is left out of the price. "
                       "Fill in its type, strike and maturity.")
    return Strategy(base.name, legs, base.description)


# --- Block 4: the ticket (premium, max gain / loss, breakevens) ----------------
def expiry_profile(strategy: Strategy, market: MarketData):
    """P&L at first expiry on a wide grid (0 to 3x spot) + whether it is unbounded."""
    grid = np.linspace(market.spot * 1e-3, market.spot * 3, 3001)
    pnl = strategy.pnl_at(market, grid, strategy.first_expiry)
    slope = (pnl[-1] - pnl[-2]) / (grid[-1] - grid[-2])  # behaviour for very high spots
    return grid, pnl, slope


def show_ticket(strategy: Strategy, market: MarketData) -> None:
    d = decimals_for(market.spot)
    premium = strategy.price(market)
    grid, pnl, slope = expiry_profile(strategy, market)
    max_gain = "Unlimited" if slope > 0.05 else ui.pnl_span(pnl.max(), d)
    max_loss = "Unlimited" if slope < -0.05 else ui.pnl_span(pnl.min(), d)
    bes = strategy.breakevens(market, grid)
    be_txt = ", ".join(f"{b:,.{d}f}" for b in bes) if bes else "None"
    n_am = sum(leg.is_american for leg in strategy.legs)
    ui.ticket(premium, d, [
        ("Max gain at expiry", max_gain),
        ("Max loss at expiry", max_loss),
        ("Breakeven(s)", f'<span class="num">{be_txt}</span>'),
        ("Legs", f"{len(strategy.legs)}" + (f", {n_am} American" if n_am else "")),
    ])


def show_greeks(strategy: Strategy, market: MarketData) -> None:
    g = to_market_units({k: float(v) for k, v in strategy.greeks(market).items()})
    one_pct = market.spot * 0.01
    ui.greeks_strip([
        ("Delta", ui.signed(g["delta"], 3), f"P&L if spot rises 1%: {ui.signed(g['delta'] * one_pct)}"),
        ("Gamma", ui.signed(g["gamma"], 4), f"Delta change if spot rises 1%: {ui.signed(g['gamma'] * one_pct, 3)}"),
        ("Vega", ui.signed(g["vega"], 3), "P&L if implied vol rises 1 point"),
        ("Theta", ui.signed(g["theta"], 4), "P&L from one day passing"),
        ("Rho", ui.signed(g["rho"], 3), "P&L if rates rise 1%"),
    ])


# --- Block 5: payoff chart with what-if scenario -------------------------------
def payoff_tab(strategy: Strategy, market: MarketData) -> None:
    d = decimals_for(market.spot)
    horizon = strategy.first_expiry
    days_max = max(int(round(horizon * 365)), 1)
    chart_col, ctrl_col = st.columns([3.2, 1], gap="large")

    with ctrl_col:
        st.markdown("**What if…**")
        move = st.slider("Spot move (%)", -30, 30, 0, 1)
        days = st.slider("Days forward", 0, days_max, 0, 1)
        dvol = st.slider("Vol change (points)", -15, 15, 0, 1)

    shocked = market.with_vol(max(market.vol + dvol / 100, 0.005))
    spot_s = market.spot * (1 + move / 100)
    premium = strategy.price(market)
    value_s = float(strategy.value_at(shocked, np.array([spot_s]), days / 365)[0])
    pnl_s = value_s - premium

    with ctrl_col:
        pct = f"{pnl_s / abs(premium):+.0%} of premium".replace("-", "−") if abs(premium) > 1e-9 else ""
        st.markdown(f"""
<div class="dp-readout">
  <div class="small">Scenario P&amp;L</div>
  <div class="big">{ui.pnl_span(pnl_s, d)}</div>
  <div class="small">{pct}</div>
  <div class="small" style="margin-top:.5rem">Spot {spot_s:,.{d}f}, vol {shocked.vol:.0%},
  {days} day{'s' if days != 1 else ''} forward. Strategy worth {value_s:,.{d}f}.</div>
</div>""", unsafe_allow_html=True)

    american = any(leg.is_american for leg in strategy.legs)
    grid = np.linspace(market.spot * 0.5, market.spot * 1.5, 241 if american else 601)
    at_expiry = strategy.pnl_at(market, grid, horizon)
    today = strategy.pnl_at(market, grid, 0.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=np.where(at_expiry > 0, at_expiry, 0), fill="tozeroy",
                             fillcolor=ui.GAIN_FILL, line=dict(width=0), name="Profit zone",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=grid, y=np.where(at_expiry < 0, at_expiry, 0), fill="tozeroy",
                             fillcolor=ui.LOSS_FILL, line=dict(width=0), name="Loss zone",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=grid, y=at_expiry, name=f"At expiry ({horizon * 12:.3g}M)",
                             line=dict(color=ui.COBALT, width=2.5)))
    fig.add_trace(go.Scatter(x=grid, y=today, name="Today",
                             line=dict(color=ui.VIOLET, width=2, dash="dot")))
    if days > 0 or dvol != 0:
        scen = strategy.value_at(shocked, grid, days / 365) - premium
        fig.add_trace(go.Scatter(x=grid, y=scen, name=f"Scenario ({days}d, vol {shocked.vol:.0%})",
                                 line=dict(color=ui.AMBER, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=[spot_s], y=[pnl_s], mode="markers", name="Your scenario",
                             marker=dict(size=13, color=ui.AMBER, line=dict(color="#FFFFFF", width=2.5)),
                             hovertemplate=f"Scenario P&L %{{y:+.{d}f}}<extra></extra>"))
    bes = strategy.breakevens(market, grid)
    if bes:
        fig.add_trace(go.Scatter(x=bes, y=[0] * len(bes), mode="markers", name="Breakeven",
                                 marker=dict(symbol="diamond", size=10, color=ui.INK,
                                             line=dict(color="#FFFFFF", width=1.5)),
                                 hovertemplate=f"Breakeven %{{x:,.{d}f}}<extra></extra>"))
        for be in bes:  # label each breakeven just above the x axis, clear of the curves
            fig.add_annotation(x=be, y=0, yref="paper", yanchor="bottom", showarrow=False,
                               text=f"BE {be:,.{d}f}", font=dict(size=11, color=ui.MUTED),
                               bgcolor="rgba(255,255,255,0.85)")
    fig.add_hline(y=0, line_color=ui.INK, line_width=1)
    fig.add_vline(x=market.spot, line_color=ui.MUTED, line_width=1, line_dash="dot",
                  annotation_text="spot today", annotation_position="top left",
                  annotation_font=dict(size=11, color=ui.MUTED))
    ui.style_figure(fig, 470, x_title="Spot", y_title="P&L")
    fig.update_xaxes(hoverformat=f",.{d}f")
    fig.update_yaxes(hoverformat=f"+,.{d}f")
    chart_col.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
    chart_col.caption("P&L compared with the premium paid today; financing of the premium is ignored. "
                      "Rates stay constant in every scenario.")


# --- Block 6: risk grid (spot x time heatmap) --------------------------------------
def risk_grid_tab(strategy: Strategy, market: MarketData) -> None:
    d = decimals_for(market.spot)
    horizon = strategy.first_expiry
    moves = np.arange(-20, 21, 5)
    day_points = sorted({0, *np.round(np.array([0.25, 0.5, 0.75, 1.0]) * horizon * 365).astype(int)})
    spots = market.spot * (1 + moves / 100)
    premium = strategy.price(market)
    z = np.array([strategy.value_at(market, spots, dd / 365) - premium for dd in day_points])
    limit = float(np.abs(z).max()) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{m:+d}%".replace("-", "−") for m in moves],
        y=[f"Day {dd}" if dd < day_points[-1] else f"Day {dd} (expiry)" for dd in day_points], zmid=0, zmin=-limit, zmax=limit,
        colorscale=[[0, "#E07A72"], [0.5, "#F3F5F8"], [1, "#46AE91"]],
        text=[[ui.signed(v, d) for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(size=12, color=ui.INK), xgap=2, ygap=2,
        hovertemplate="Spot move %{x}<br>%{y}<br>P&L %{text}<extra></extra>",
        colorbar=dict(title=dict(text="P&L", font=dict(size=12, color=ui.MUTED)), thickness=10,
                      outlinewidth=0, tickfont=dict(size=11, color=ui.MUTED))))
    ui.style_figure(fig, 360, x_title="Spot move from today", legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top", type="category")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
    st.caption("Each cell is the strategy's P&L if the spot moves by the column amount and the "
               "row's number of days passes, with vol and rates unchanged. Read across a row for "
               "delta and gamma, down a column for theta.")


# --- Block 7: Greeks against spot -------------------------------------------------
def greeks_tab(strategy: Strategy, market: MarketData) -> None:
    greek = st.segmented_control("Greek", GREEK_NAMES, default="gamma",
                                 format_func=lambda g: GREEK_LABELS[g].split(" (")[0],
                                 key="greek_pick") or "gamma"
    american = any(leg.is_american for leg in strategy.legs)
    grid = np.linspace(market.spot * 0.5, market.spot * 1.5, 161 if american else 401)
    horizon = strategy.first_expiry
    fig = go.Figure()
    for label, t, color, dash in [("Today", 0.0, ui.VIOLET, "dot"),
                                  ("Halfway to expiry", horizon / 2, ui.AMBER, "dash"),
                                  ("One week before expiry", max(horizon - 7 / 365, 0), ui.COBALT, "solid")]:
        g = to_market_units(strategy.greeks(market, spot=grid, elapsed=t))
        fig.add_trace(go.Scatter(x=grid, y=np.asarray(g[greek]) * np.ones_like(grid), name=label,
                                 line=dict(color=color, width=2.2, dash=dash)))
    fig.add_vline(x=market.spot, line_color=ui.MUTED, line_width=1, line_dash="dot")
    ui.style_figure(fig, 420, x_title="Spot", y_title=GREEK_LABELS[greek])
    st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
    st.caption("As expiry approaches, gamma and theta concentrate around the strikes: "
               "the position becomes more and more sensitive to small moves near them.")


# --- Block 8: leg-by-leg breakdown ------------------------------------------------
def legs_tab(strategy: Strategy, market: MarketData) -> None:
    rows = []
    for leg in strategy.legs:
        g = to_market_units({k: float(v) for k, v in leg.greeks(market).items()})
        rows.append({"Leg": leg.label(), "Value": float(leg.value(market)),
                     **{GREEK_LABELS[k]: g[k] for k in GREEK_NAMES}})
    df = pd.DataFrame(rows)
    total = {"Leg": "Total", **df.drop(columns="Leg").sum().to_dict()}
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)
    st.dataframe(df, width="stretch", hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in df.columns if c != "Leg"})
    st.caption("Pricing is linear: the value and every Greek of the strategy are the sums of its legs.")


# --- Block 9: pricing lab (cached heavy computations) -----------------------------
@st.cache_data(show_spinner=False)
def tree_convergence(S, K, T, r, b, v, kind, american):
    ns = np.arange(10, 401, 3)
    return ns, np.array([binomial_price(S, K, T, r, b, v, kind, american, int(n)) for n in ns])


@st.cache_data(show_spinner=False)
def mc_convergence(S, K, T, r, b, v, kind, n_max):
    ns = np.unique(np.logspace(3, np.log10(max(n_max, 2000)), 14).astype(int) // 2 * 2)
    out = {}
    for label, kw in [("Plain Monte Carlo", {}),
                      ("With variance reduction", {"antithetic": True, "control_variate": True})]:
        res = [mc_european(S, K, T, r, b, v, kind, int(n), seed=7, **kw) for n in ns]
        out[label] = (np.array([x.price for x in res]), np.array([x.std_error for x in res]))
    return ns, out


@st.cache_data(show_spinner=False)
def exercise_boundary(S, K, T, r, b, v, kind):
    res = fd_price(S, K, T, r, b, v, kind, True, 400, 400)
    return res.boundary_times, res.boundary_spots


def pricing_lab(market: MarketData) -> None:
    d = decimals_for(market.spot)
    st.markdown("Price one option four different ways and see how each method converges.")
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.segmented_control("Option", ["call", "put"], default="put", key="lab_kind") or "put"
    style = c2.segmented_control("Exercise", ["european", "american"], default="american",
                                 key="lab_style") or "american"
    strike = c3.number_input("Strike", min_value=1e-6, value=float(market.spot), key="lab_k",
                             format=f"%.{d}f")
    maturity = c4.number_input("Maturity (years)", min_value=0.01, value=1.0, step=0.25, key="lab_t")
    with st.expander("Method settings"):
        e1, e2, e3, e4 = st.columns(4)
        steps = e1.number_input("Tree steps", 10, 5000, 500, step=50)
        n_paths = e2.number_input("Monte Carlo paths", 1000, 2_000_000, 100_000, step=10_000)
        antithetic = e3.checkbox("Antithetic variates", value=True)
        control = e4.checkbox("Control variate", value=True)
    american = style == "american"
    S, r, b, v = market.spot, market.rate, market.carry, market.vol

    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        return out, 1000 * (time.perf_counter() - t0)

    rows = []
    bs, ms = timed(lambda: gbsm_price(S, strike, maturity, r, b, v, kind))
    rows.append(("Black-Scholes formula", bs, None, ms, "European exercise only" if american else "Exact"))
    tree, ms = timed(lambda: binomial_price(S, strike, maturity, r, b, v, kind, american, int(steps)))
    rows.append((f"Binomial tree, {steps} steps", tree, None, ms, ""))
    fd, ms = timed(lambda: fd_price(S, strike, maturity, r, b, v, kind, american, 300, 300))
    rows.append(("Crank-Nicolson PDE, 300×300 grid", fd.price, None, ms, ""))
    if american:
        rows.append(("Monte Carlo", None, None, None, "Not available: early exercise needs Longstaff-Schwartz"))
    else:
        mc, ms = timed(lambda: mc_european(S, strike, maturity, r, b, v, kind, int(n_paths), seed=42,
                                           antithetic=antithetic, control_variate=control))
        lo, hi = mc.ci95
        rows.append((f"Monte Carlo, {mc.n_paths:,} paths", mc.price, mc.std_error, ms,
                     f"95% interval {lo:.{d + 2}f} to {hi:.{d + 2}f}"))
    ref = tree if american else bs
    df = pd.DataFrame(rows, columns=["Method", "Price", "Std error", "Time (ms)", "Note"])
    df[["Price", "Std error", "Time (ms)"]] = df[["Price", "Std error", "Time (ms)"]].astype(float)
    df["Gap to reference"] = df["Price"] - ref
    formats = {"Price": f"{{:.{d + 3}f}}", "Std error": "{:.5f}",
               "Gap to reference": "{:+.5f}", "Time (ms)": "{:.1f}"}
    for col, f in formats.items():  # format as text so missing values show as blank cells
        df[col] = [f.format(x) if pd.notna(x) else "" for x in df[col]]
    st.dataframe(df, width="stretch", hide_index=True)
    st.caption("Reference: the Black-Scholes formula for European options, the binomial tree for American options.")

    if american:
        euro = gbsm_price(S, strike, maturity, r, b, v, kind)
        ui.greeks_strip([
            ("American price", f"{tree:,.{d + 2}f}", "Binomial tree"),
            ("European price", f"{euro:,.{d + 2}f}", "Black-Scholes formula"),
            ("Early-exercise premium", f"{tree - euro:,.{d + 2}f}", "What the right to exercise early is worth"),
        ])

    t1, t2, t3 = st.tabs(["Tree convergence", "Monte Carlo convergence", "Early-exercise boundary"])
    with t1:
        ns, prices = tree_convergence(S, strike, maturity, r, b, v, kind, american)
        target = bs if not american else binomial_price(S, strike, maturity, r, b, v, kind, True, 3000)
        fig = go.Figure(go.Scatter(x=ns, y=prices, name="Binomial tree", mode="lines+markers",
                                   line=dict(color=ui.COBALT, width=1.5), marker=dict(size=4)))
        fig.add_hline(y=target, line_color=ui.INK, line_dash="dash", line_width=1,
                      annotation_text="Black-Scholes" if not american else "Tree with 3,000 steps",
                      annotation_position="bottom right", annotation_font=dict(size=11, color=ui.MUTED))
        ui.style_figure(fig, 380, "Number of steps", "Price", legend=False)
        st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
        st.caption("The tree price zigzags (odd and even step counts, strike position between nodes) "
                   "while it closes in on the exact value at a rate of about 1/N.")
    with t2:
        if american:
            st.info("Switch the exercise to european to see Monte Carlo convergence.")
        else:
            ns, series = mc_convergence(S, strike, maturity, r, b, v, kind, int(n_paths))
            fig = go.Figure()
            for (label, (p, e)), color in zip(series.items(), [ui.AMBER, ui.COBALT]):
                fig.add_trace(go.Scatter(x=ns, y=p, name=label, mode="lines+markers",
                                         line=dict(color=color, width=2), marker=dict(size=7),
                                         error_y=dict(type="data", array=1.96 * e, color=color,
                                                      thickness=1.2, width=4)))
            fig.add_hline(y=bs, line_color=ui.INK, line_dash="dash", line_width=1,
                          annotation_text="Black-Scholes", annotation_position="bottom right",
                          annotation_font=dict(size=11, color=ui.MUTED))
            ui.style_figure(fig, 380, "Number of paths (log scale)", "Price with 95% interval")
            fig.update_xaxes(type="log")
            st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
            st.caption("The error bars shrink like 1/√n. Variance reduction reaches the same "
                       "accuracy with far fewer paths.")
    with t3:
        if not american:
            st.info("Switch the exercise to american to see when early exercise becomes optimal.")
        else:
            times, spots = exercise_boundary(S, strike, maturity, r, b, v, kind)
            if spots is None or np.all(np.isnan(spots)):
                st.info("Early exercise is never optimal here (for example an American call with "
                        "b ≥ r), so the American price equals the European price.")
            else:
                fig = go.Figure(go.Scatter(x=times, y=spots, name="Critical spot",
                                           line=dict(color=ui.COBALT, width=2.2)))
                fig.add_hline(y=strike, line_color=ui.INK, line_dash="dot", line_width=1,
                              annotation_text="strike", annotation_font=dict(size=11, color=ui.MUTED))
                ui.style_figure(fig, 380, "Time left to maturity (years)", "Critical spot", legend=False)
                st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)
                zone = "below" if kind == "put" else "above"
                st.caption(f"Exercising immediately is optimal when the spot is {zone} this line. "
                           "Close to maturity the line tends to the strike.")


# --- Block 10: methodology ----------------------------------------------------------
def methodology() -> None:
    st.markdown("European options are priced with the generalized Black-Scholes-Merton formula, "
                "where the cost of carry *b* adapts the model to each asset class:")
    st.latex(r"C = S e^{(b-r)T} N(d_1) - K e^{-rT} N(d_2), \qquad "
             r"P = K e^{-rT} N(-d_2) - S e^{(b-r)T} N(-d_1)")
    st.latex(r"d_1 = \frac{\ln(S/K) + (b + \sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}")
    st.markdown("""
| Asset class | Cost of carry *b* | Model |
|---|---|---|
| Equity | r − q | Merton (1973) |
| FX | r_d − r_f | Garman-Kohlhagen (1983) |
| Commodity | r + u − y | Cost-of-carry model |
| Futures | 0 | Black (1976) |

American legs are priced on a 200-step Cox-Ross-Rubinstein binomial tree. The pricing lab
compares the formula, the tree, Monte Carlo with variance reduction, and a Crank-Nicolson
finite-difference solver. Every method is covered by automated tests against published values.
""")


# --- Block 11: page layout ------------------------------------------------------------
def main() -> None:
    market = market_inputs()
    d = decimals_for(market.spot)
    st.title("Derivatives Pricer")
    st.markdown(
        f'<div class="dp-sub">Build an options strategy, price it and stress it. Pricing '
        f'<b>{ui.esc(market.asset_class.value.split(" (")[0].lower())}</b> options with spot at '
        f'<b class="num">{market.spot:,.{d}f}</b> and volatility at <b class="num">{market.vol:.1%}</b>.</div>',
        unsafe_allow_html=True)

    left, right = st.columns([2.3, 1], gap="large")
    with left:
        strategy = strategy_builder(market)
    with right:
        ui.section("Ticket")
        if strategy.legs:
            show_ticket(strategy, market)
        else:
            st.info("Add a leg to see its price.")

    if strategy.legs:
        show_greeks(strategy, market)
        tabs = st.tabs(["Payoff and scenarios", "Risk grid", "Greeks vs spot", "Legs",
                        "Pricing lab", "Methodology"])
        with tabs[0]:
            payoff_tab(strategy, market)
        with tabs[1]:
            risk_grid_tab(strategy, market)
        with tabs[2]:
            greeks_tab(strategy, market)
        with tabs[3]:
            legs_tab(strategy, market)
        with tabs[4]:
            pricing_lab(market)
        with tabs[5]:
            methodology()

    st.markdown('<div class="dp-footer">Built by Gaspard Boissier. Source code and tests on '
                '<a href="https://github.com/gaspardboissier/derivatives-pricer">GitHub</a>.</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
