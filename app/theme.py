# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Visual identity of the app: colours, CSS, chart styling, small HTML components.

Keeping all of this in one file means the pricing code never deals with
appearance, and the look of the whole app can be changed in one place.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

# --- Block 1: design tokens --------------------------------------------------
INK = "#13203A"        # main text
MUTED = "#5E6A80"      # secondary text
RULE = "#DDE2EA"       # borders and dividers
GRID = "#EDF0F5"       # chart grid lines
CANVAS = "#F4F6F9"     # tinted panels
COBALT = "#2747D6"     # brand accent; "at expiry" series
AMBER = "#C27100"      # "scenario / intermediate horizon" series
VIOLET = "#8A3FC4"     # "today" series
GAIN = "#0F8F72"       # profit (always shown with a + sign)
LOSS = "#C8423B"       # loss (always shown with a - sign)
GAIN_FILL = "rgba(15,143,114,0.12)"
LOSS_FILL = "rgba(200,66,59,0.10)"
FONT = "IBM Plex Sans, -apple-system, Segoe UI, sans-serif"


# --- Block 2: global CSS -----------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
h1, h1 *, h2, h2 *, h3, h3 * {{ font-family: "Source Serif 4", Georgia, serif !important; }}
/* let the strategy pills wrap onto several lines instead of scrolling sideways */
[data-testid="stButtonGroup"] > div {{ flex-wrap: wrap !important; overflow-x: visible !important; row-gap: 0.4rem; }}
.block-container {{ max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem; }}
h1 {{ letter-spacing: -0.015em; }}
[data-testid="stMarkdownContainer"] p {{ line-height: 1.55; }}
.num {{ font-variant-numeric: tabular-nums; }}

/* page header */
.dp-sub {{ color: {MUTED}; font-size: 1.02rem; margin: -0.4rem 0 1.4rem 0; max-width: 70ch; }}
.dp-sub b {{ color: {INK}; font-weight: 500; }}

/* section headings inside the page */
.dp-h {{ font-family: "Source Serif 4", Georgia, serif; font-size: 1.35rem; font-weight: 600;
        color: {INK}; margin: 1.6rem 0 0.4rem 0; }}
.dp-note {{ color: {MUTED}; font-size: 0.86rem; margin-top: -0.2rem; }}

/* the ticket: the one emphasised block of the page */
.dp-ticket {{ border: 1px solid {RULE}; border-left: 4px solid {COBALT}; border-radius: 6px;
             padding: 1rem 1.2rem 0.9rem 1.2rem; background: #fff; }}
.dp-ticket .label {{ color: {MUTED}; font-size: 0.85rem; }}
.dp-ticket .premium {{ font-size: 2.3rem; font-weight: 600; line-height: 1.15; color: {INK};
                      font-variant-numeric: tabular-nums; }}
.dp-ticket .side {{ font-size: 0.9rem; font-weight: 500; }}
.dp-ticket .rows {{ margin-top: 0.8rem; font-size: 0.92rem; }}
.dp-ticket .row {{ display: flex; justify-content: space-between; gap: 1rem; padding: 0.34rem 0;
                  border-top: 1px solid {GRID}; font-variant-numeric: tabular-nums; }}
.dp-ticket .row span:last-child {{ font-weight: 500; text-align: right; }}
.dp-ticket td:last-child {{ text-align: right; font-weight: 500; }}

/* Greeks strip: one row of readings separated by thin rules */
.dp-greeks {{ display: grid; grid-template-columns: repeat(5, 1fr); border-top: 1px solid {RULE};
             border-bottom: 1px solid {RULE}; margin: 1.2rem 0 0.6rem 0; }}
.dp-greeks > div {{ padding: 0.75rem 0.9rem; border-left: 1px solid {RULE}; }}
.dp-greeks > div:first-child {{ border-left: none; padding-left: 0; }}
.dp-greeks .g-name {{ color: {MUTED}; font-size: 0.85rem; }}
.dp-greeks .g-val {{ font-size: 1.4rem; font-weight: 600; color: {INK}; font-variant-numeric: tabular-nums; }}
.dp-greeks .g-hint {{ color: {MUTED}; font-size: 0.78rem; line-height: 1.35; margin-top: 0.15rem; }}
@media (max-width: 760px) {{
  .dp-greeks {{ grid-template-columns: repeat(2, 1fr) !important; }}
  .dp-greeks > div {{ border-left: none; padding-left: 0; border-top: 1px solid {GRID}; }}
}}

/* scenario readout next to the payoff chart */
.dp-readout {{ border-top: 1px solid {RULE}; margin-top: 0.8rem; padding-top: 0.7rem; }}
.dp-readout .big {{ font-size: 1.7rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.dp-readout .small {{ color: {MUTED}; font-size: 0.85rem; }}

/* tabs: quiet underline style */
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ padding-left: 0; padding-right: 0; font-weight: 500; }}

.dp-footer {{ color: {MUTED}; font-size: 0.82rem; margin-top: 2.5rem; padding-top: 0.8rem;
             border-top: 1px solid {RULE}; }}
.dp-footer a {{ color: {COBALT}; text-decoration: none; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --- Block 3: small formatting helpers ---------------------------------------
def esc(text: str) -> str:
    """Escape text before putting it inside HTML (safety)."""
    return html.escape(str(text))


def signed(x: float, decimals: int = 2) -> str:
    """'+1.23' / '−1.23' with a real minus sign."""
    s = f"{x:+,.{decimals}f}"
    return s.replace("-", "−")


def pnl_span(x: float, decimals: int = 2) -> str:
    """A P&L number coloured by sign (the sign itself is always visible too)."""
    color = GAIN if x > 0 else LOSS if x < 0 else INK
    return f'<span class="num" style="color:{color}">{signed(x, decimals)}</span>'


# --- Block 4: HTML components ------------------------------------------------
def section(title: str, note: str | None = None) -> None:
    out = f'<div class="dp-h">{esc(title)}</div>'
    if note:
        out += f'<div class="dp-note">{esc(note)}</div>'
    st.markdown(out, unsafe_allow_html=True)


def ticket(premium: float, decimals: int, rows: list[tuple[str, str]]) -> None:
    """The order-ticket summary: net premium, debit/credit, key figures."""
    side = ("Debit: you pay the premium" if premium > 0 else
            "Credit: you receive the premium" if premium < 0 else "Zero cost")
    side_color = INK if premium >= 0 else GAIN
    body = "".join(f'<div class="row"><span>{esc(k)}</span><span>{v}</span></div>' for k, v in rows)
    st.markdown(f"""
<div class="dp-ticket">
  <div class="label">Net premium</div>
  <div class="premium">{abs(premium):,.{decimals}f}</div>
  <div class="side" style="color:{side_color}">{side}</div>
  <div class="rows">{body}</div>
</div>""", unsafe_allow_html=True)


def greeks_strip(cells: list[tuple[str, str, str]]) -> None:
    """cells = [(name, value, plain-language hint), ...]"""
    inner = "".join(
        f'<div><div class="g-name">{esc(n)}</div><div class="g-val">{v}</div>'
        f'<div class="g-hint">{esc(h)}</div></div>' for n, v, h in cells)
    cols = f"repeat({len(cells)}, 1fr)"
    st.markdown(f'<div class="dp-greeks" style="grid-template-columns:{cols}">{inner}</div>',
                unsafe_allow_html=True)


# --- Block 5: one chart style for every figure -------------------------------
def style_figure(fig: go.Figure, height: int = 440, x_title: str = "", y_title: str = "",
                 legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="none", height=height, font=dict(family=FONT, size=13, color=INK),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=RULE, font=dict(family=FONT, color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                    font=dict(size=12, color=MUTED), bgcolor="rgba(0,0,0,0)"),
    )
    axis = dict(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=RULE, ticks="",
                tickfont=dict(color=MUTED, size=12), title_font=dict(color=MUTED, size=12))
    fig.update_xaxes(title_text=x_title, **axis)
    fig.update_yaxes(title_text=y_title, **axis)
    return fig


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
