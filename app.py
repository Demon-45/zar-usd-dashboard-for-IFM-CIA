"""
ZAR/USD International Parity Dashboard
IFM CIA 1A - AI Assisted Financial Modelling
Currency pair: South African Rand per US Dollar (FRED: EXSFUS)
Home country = South Africa (ZA), Foreign country = United States (US)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ------------------------------------------------------------------ setup
ORANGE = "#e84908"
TEAL = "#3fb6c6"
GREY = "#8a93a6"
GREEN = "#2fbf71"
RED = "#e5484d"
BG = "#0b0d12"
CARD = "#161a23"

st.set_page_config(page_title="ZAR/USD Parity Dashboard", page_icon="R", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{background:{BG}; color:#e6e8ee;}}
    [data-testid='stSidebar'] {{background:{CARD};}}
    [data-testid='stHeader'] {{background:rgba(0,0,0,0);}}
    .block-container {{padding-top: 1.6rem;}}
    .kpi {{background:{CARD}; border:1px solid #232938; border-radius:12px; padding:14px 16px;}}
    .kpi .lbl {{color:{GREY}; font-size:0.78rem; text-transform:uppercase; letter-spacing:.06em;}}
    .kpi .val {{color:#f2f3f7; font-size:1.55rem; font-weight:700; margin-top:2px;}}
    .kpi .sub {{color:{GREY}; font-size:0.78rem;}}
    .badge {{display:inline-block; padding:10px 18px; border-radius:999px; font-weight:800;
             font-size:1.05rem; letter-spacing:.04em;}}
    .note {{color:{GREY}; font-size:0.85rem;}}
    h1, h2, h3 {{color:#f2f3f7;}}
    </style>
    """,
    unsafe_allow_html=True,
)

HERE = Path(__file__).parent


def find_file(name):
    for p in [HERE / "data" / name, HERE / name] + sorted(HERE.rglob(name)):
        if p.exists():
            return p
    st.error(f"Data file {name} not found. Upload it to the repository (root folder or a 'data' folder).")
    st.stop()


DATA = find_file("fred_zar_usd_monthly.csv")
ANNUAL = find_file("annual_ppp_pwt.csv")


@st.cache_data
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"]).set_index("date").sort_index()
    df.columns = ["S", "CPI_US", "CPI_ZA", "i_ZA", "i_US"]
    return df


@st.cache_data
def load_annual(monthly_S: pd.Series) -> pd.DataFrame:
    a = pd.read_csv(ANNUAL).set_index("year")
    a.columns = ["PL_ZA", "PL_US", "XR_PWT"]
    a["rel_price"] = a["PL_ZA"] / a["PL_US"]
    a["S_abs_ppp"] = a["XR_PWT"] * a["rel_price"]
    a["S_actual"] = monthly_S.groupby(monthly_S.index.year).mean().reindex(a.index)
    a["abs_misalign"] = (a["S_actual"] / a["S_abs_ppp"] - 1) * 100
    return a


def build(df: pd.DataFrame, base: pd.Timestamp) -> pd.DataFrame:
    d = df.copy()
    # Inflation, year on year (%)
    d["pi_ZA"] = d["CPI_ZA"].pct_change(12) * 100
    d["pi_US"] = d["CPI_US"].pct_change(12) * 100
    d["infl_diff"] = d["pi_ZA"] - d["pi_US"]
    # Relative PPP implied spot rate
    S0, Pz0, Pu0 = d.loc[base, ["S", "CPI_ZA", "CPI_US"]]
    d["S_ppp"] = S0 * (d["CPI_ZA"] / Pz0) / (d["CPI_US"] / Pu0)
    d["misalign"] = (d["S"] / d["S_ppp"] - 1) * 100  # + = ZAR undervalued
    # Interest rate parity
    d["i_diff"] = d["i_ZA"] - d["i_US"]
    d["dS_yoy"] = d["S"].pct_change(12) * 100  # + = ZAR depreciated vs USD
    d["dS_fwd12"] = (d["S"].shift(-12) / d["S"] - 1) * 100  # realised next 12m
    d["uip_exp"] = ((1 + d["i_ZA"] / 100) / (1 + d["i_US"] / 100) - 1) * 100
    d["uip_error"] = d["dS_fwd12"] - d["uip_exp"]
    # CIP-implied 3-month forward and annualised forward premium
    d["F_3m"] = d["S"] * (1 + d["i_ZA"] / 400) / (1 + d["i_US"] / 400)
    d["fwd_prem"] = (d["F_3m"] / d["S"] - 1) * 400
    # Uncovered carry: borrow USD, invest in ZAR T-bills, roll monthly
    d["carry_m"] = (d["S"] / d["S"].shift(-1)) * (1 + d["i_ZA"] / 1200) - (1 + d["i_US"] / 1200)
    d["carry_12m"] = (d["S"] / d["S"].shift(-12)) * (1 + d["i_ZA"] / 100) - (1 + d["i_US"] / 100)
    # International Fisher Effect
    d["real_ZA"] = d["i_ZA"] - d["pi_ZA"]
    d["real_US"] = d["i_US"] - d["pi_US"]
    d["real_diff"] = d["real_ZA"] - d["real_US"]
    d["ife_gap"] = d["i_diff"] - d["infl_diff"]
    return d


raw = load_raw()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f"<h3 style='color:{ORANGE};margin-bottom:0'>ZAR / USD</h3>", unsafe_allow_html=True)
    st.caption("South African Rand per US Dollar, monthly, FRED")
    months = raw.index[12:]  # first 12 months reserved for YoY base
    start, end = st.select_slider(
        "Analysis window",
        options=list(months),
        value=(pd.Timestamp("2000-01-01"), months[-1]),
        format_func=lambda x: x.strftime("%b %Y"),
    )
    base = st.selectbox(
        "PPP base period (S assumed at equilibrium)",
        options=[pd.Timestamp(f"{y}-01-01") for y in range(2000, 2025)],
        index=0,
        format_func=lambda x: x.strftime("%b %Y"),
    )
    band = st.slider("Fair-value band for badge (+/- %)", 0.0, 15.0, 5.0, 0.5)
    st.markdown("---")
    st.markdown(
        "<span class='note'>Monthly series: EXSFUS, ZAFCPIALLMINMEI, CPIAUCSL, INTGSTZAM193N, TB3MS. "
        "Annual Penn World Table (PWT) series: PLGDPOZAA670NRUG, PLGDPOUSA670NRUG, XRNCUSZAA618NRUG. "
        "Monthly sample ends Jan 2025, the last month of South African CPI on FRED.</span>",
        unsafe_allow_html=True,
    )

full = build(raw, base)
d = full.loc[start:end]
ann = load_annual(raw["S"])


def layout(fig, h=430, y2=False):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=h,
        margin=dict(l=10, r=10, t=50, b=10),
        title=dict(y=0.97, x=0.01, font=dict(size=15)),
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        font=dict(color="#d7dbe4"),
    )
    fig.update_xaxes(gridcolor="#1f2430", zeroline=False)
    fig.update_yaxes(gridcolor="#1f2430", zerolinecolor="#39404f")
    return fig


def kpi(col, label, value, sub=""):
    col.markdown(
        f"<div class='kpi'><div class='lbl'>{label}</div><div class='val'>{value}</div>"
        f"<div class='sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )



def section(title, sub=""):
    st.markdown(f"<h3 style='margin:1.2rem 0 0.2rem 0'>{title}</h3>"
                + (f"<span class='note'>{sub}</span>" if sub else ""), unsafe_allow_html=True)


def ols(x, y):
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    b, a = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    return a, b, r2


HEAT = [[0, TEAL], [0.5, "#161a23"], [1, ORANGE]]

# ------------------------------------------------------------------ header
st.markdown(
    f"<h1 style='margin-bottom:0'>South African Rand vs US Dollar "
    f"<span style='color:{ORANGE}'>Parity Dashboard</span></h1>",
    unsafe_allow_html=True,
)
st.markdown(
    f"<span class='note'>Purchasing Power Parity (PPP), Interest Rate Parity (IRP), the carry trade and the "
    f"International Fisher Effect (IFE) | {start:%b %Y} to {end:%b %Y} | quote: South African Rand (ZAR) per "
    f"1 US Dollar (USD), so a rise means the rand weakens</span>",
    unsafe_allow_html=True,
)
st.write("")

tab1, tab2, tab3, tab4 = st.tabs([
    "Purchasing Power Parity (PPP) & Misalignment",
    "Interest Rate Parity (IRP) & Carry Trade",
    "International Fisher Effect (IFE)",
    "Data",
])

# ================================================================== TAB 1
with tab1:
    last = d.dropna(subset=["misalign"]).iloc[-1]
    m = last["misalign"]
    if m > band:
        status, colr = "ZAR UNDERVALUED", GREEN
        expl = "The rand trades weaker than relative PPP implies (actual S above PPP S)."
    elif m < -band:
        status, colr = "ZAR OVERVALUED", RED
        expl = "The rand trades stronger than relative PPP implies (actual S below PPP S)."
    else:
        status, colr = ("NEAR FAIR VALUE, LEANING UNDERVALUED" if m >= 0 else "NEAR FAIR VALUE, LEANING OVERVALUED"), ORANGE
        expl = f"Misalignment is inside the +/-{band:.1f}% fair-value band."

    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    c1.markdown(
        f"<div class='kpi'><div class='lbl'>Status as of {last.name:%b %Y}</div>"
        f"<div style='margin-top:8px'><span class='badge' style='background:{colr}22;color:{colr};"
        f"border:1.5px solid {colr}'>{status}</span></div><div class='sub' style='margin-top:8px'>{expl}</div></div>",
        unsafe_allow_html=True,
    )
    kpi(c2, "Actual spot", f"{last['S']:.2f}", "ZAR per USD")
    kpi(c3, "Relative PPP implied spot", f"{last['S_ppp']:.2f}", f"base {base:%b %Y}")
    kpi(c4, "Misalignment", f"{m:+.1f}%", "(S / S_PPP) - 1")

    # --- gauge + base-year sensitivity
    g1, g2 = st.columns([1, 1.6])
    with g1:
        lo = min(-40, np.floor(d["misalign"].min() / 10) * 10)
        hi = max(100, np.ceil(d["misalign"].max() / 10) * 10)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=m, domain=dict(x=[0.08, 0.92], y=[0, 1]),
            number=dict(suffix="%", valueformat="+.1f", font=dict(color=ORANGE, size=40)),
            gauge=dict(
                axis=dict(range=[lo, hi], ticksuffix="%", tickcolor=GREY),
                bar=dict(color=ORANGE, thickness=0.28),
                bgcolor=CARD, borderwidth=0,
                steps=[dict(range=[lo, -band], color="rgba(229,72,77,0.35)"),
                       dict(range=[-band, band], color="rgba(138,147,166,0.35)"),
                       dict(range=[band, hi], color="rgba(47,191,113,0.30)")],
                threshold=dict(line=dict(color="#ffffff", width=3), thickness=0.8, value=d["misalign"].mean()),
            ),
        ))
        gauge.update_layout(title="How extreme is today's misalignment?")
        st.plotly_chart(layout(gauge, 340), width="stretch")
        st.markdown("<span class='note'>Red = overvalued, grey = fair-value band, green = undervalued. "
                    f"White marker = window average ({d['misalign'].mean():+.1f}%).</span>", unsafe_allow_html=True)
    with g2:
        T = last.name
        bases = [pd.Timestamp(f"{y}-01-01") for y in range(2000, 2025)]
        sens = []
        for b0 in bases:
            sp = raw.loc[b0, "S"] * (raw.loc[T, "CPI_ZA"] / raw.loc[b0, "CPI_ZA"]) / (raw.loc[T, "CPI_US"] / raw.loc[b0, "CPI_US"])
            sens.append((raw.loc[T, "S"] / sp - 1) * 100)
        sens = pd.Series(sens, index=[b.year for b in bases])
        bs = go.Figure(go.Bar(x=sens.index.astype(str), y=sens.values,
                              marker_color=[ORANGE if y == base.year else "#5a6273" for y in sens.index],
                              hovertemplate="Base Jan %{x}: %{y:+.1f}%<extra></extra>"))
        bs.add_hline(y=0, line_color=GREY)
        bs.update_layout(title=f"Latest misalignment ({T:%b %Y}) by choice of PPP base year", hovermode="closest")
        bs.update_yaxes(title="%")
        st.plotly_chart(layout(bs, 340), width="stretch")
        st.markdown(f"<span class='note'>The verdict depends on the base year: it ranges from {sens.min():+.0f}% "
                    f"(base {sens.idxmin()}) to {sens.max():+.0f}% (base {sens.idxmax()}). Relative PPP only measures "
                    "change since a year assumed to be in equilibrium.</span>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["S"], name="Actual spot (ZAR/USD)", line=dict(color=ORANGE, width=2.6)))
    fig.add_trace(go.Scatter(x=d.index, y=d["S_ppp"], name="Relative PPP implied spot", line=dict(color=TEAL, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=d.index, y=d["S_ppp"] * (1 + band / 100), line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d.index, y=d["S_ppp"] * (1 - band / 100), fill="tonexty", fillcolor="rgba(63,182,198,0.10)",
                             line=dict(width=0), name=f"Fair-value band (+/-{band:.0f}%)", hoverinfo="skip"))
    fig.update_layout(title="Actual Spot Rate vs Relative PPP Implied Spot Rate")
    fig.update_yaxes(title="ZAR per USD")
    st.plotly_chart(layout(fig, 450), width="stretch")

    fig2 = go.Figure(go.Bar(x=d.index, y=d["misalign"],
                            marker_color=np.where(d["misalign"] >= 0, ORANGE, TEAL), name="Misalignment"))
    fig2.add_hrect(y0=-band, y1=band, fillcolor="rgba(255,255,255,0.05)", line_width=0)
    fig2.update_layout(title="Relative PPP misalignment (%): above zero = ZAR undervalued, below zero = ZAR overvalued")
    fig2.update_yaxes(title="%")
    st.plotly_chart(layout(fig2, 320), width="stretch")

    share_under = (d["misalign"] > band).mean() * 100
    st.markdown(
        f"**Reading (relative PPP).** Over the window the rand sat in the undervalued zone in {share_under:.0f}% of months. "
        f"Average misalignment was {d['misalign'].mean():+.1f}%, with a maximum of {d['misalign'].max():+.1f}% "
        f"({d['misalign'].idxmax():%b %Y}) and a minimum of {d['misalign'].min():+.1f}% ({d['misalign'].idxmin():%b %Y}). "
        "Persistent deviations suggest that relative PPP only acts as a long-run anchor, because capital flows, "
        "commodity prices and risk sentiment move the rand far faster than price levels."
    )

    # --- absolute PPP (annual, Penn World Table)
    section("Absolute PPP (annual, Penn World Table price levels)",
            "Absolute PPP rate = market exchange rate x (South African price level / US price level). "
            "It compares price levels directly, so it needs no base year.")
    a = ann.loc[max(start.year, ann.index.min()):min(end.year, ann.index.max())]
    la = a.iloc[-1]
    k1, k2, k3 = st.columns(3)
    kpi(k1, f"Absolute PPP rate ({la.name})", f"{la['S_abs_ppp']:.2f}", "ZAR per USD")
    kpi(k2, f"Actual average spot ({la.name})", f"{la['S_actual']:.2f}", "ZAR per USD")
    kpi(k3, "Absolute misalignment", f"{la['abs_misalign']:+.0f}%", f"SA price level = {la['rel_price']*100:.0f}% of US")
    a1, a2 = st.columns(2)
    with a1:
        fa = go.Figure()
        fa.add_trace(go.Scatter(x=a.index, y=a["S_actual"], name="Actual average spot", mode="lines+markers",
                                line=dict(color=ORANGE, width=2.6)))
        fa.add_trace(go.Scatter(x=a.index, y=a["S_abs_ppp"], name="Absolute PPP rate", mode="lines+markers",
                                line=dict(color=TEAL, width=2.2, dash="dash")))
        fa.update_layout(title="Absolute PPP Rate vs Actual Spot (annual)")
        fa.update_yaxes(title="ZAR per USD")
        st.plotly_chart(layout(fa, 380), width="stretch")
    with a2:
        fb = go.Figure(go.Bar(x=a.index, y=a["abs_misalign"], marker_color=ORANGE,
                              text=a["abs_misalign"].round(0).astype(int).astype(str) + "%", textposition="outside",
                              textfont=dict(size=9)))
        fb.update_layout(title="Absolute Misalignment (%), annual")
        fb.update_yaxes(title="%")
        st.plotly_chart(layout(fb, 380), width="stretch")
    st.markdown(
        f"**Reading (absolute PPP).** On price levels the rand has been undervalued in every year, by "
        f"{a['abs_misalign'].mean():.0f}% on average. This is a structural gap rather than a temporary one. The "
        "Balassa-Samuelson effect explains much of it: in lower-income countries, non-traded services such as rent, "
        "haircuts and local transport are cheap, so the overall price level sits below the US level even when "
        "traded goods follow the law of one price."
    )

# ================================================================== TAB 2
with tab2:
    dd = d.dropna(subset=["dS_yoy"])
    carry = d["carry_m"].dropna()
    idx = 100 * (1 + carry).cumprod()
    c12 = d["carry_12m"].dropna()
    ann_ret = ((1 + carry).prod() ** (12 / len(carry)) - 1) * 100 if len(carry) else np.nan
    vol = carry.std() * np.sqrt(12) * 100
    sharpe = ann_ret / vol if vol else np.nan
    hit = (carry > 0).mean() * 100
    u = d.dropna(subset=["dS_fwd12"])
    ua, ub, ur2 = ols(u["i_diff"], u["dS_fwd12"]) if len(u) > 12 else (np.nan,) * 3

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Yield differential", f"{d['i_diff'].iloc[-1]:+.2f} pp", "ZA T-bill minus US T-bill")
    kpi(c2, "Spot change (12m)", f"{dd['dS_yoy'].iloc[-1]:+.1f}%", "+ = ZAR depreciation")
    kpi(c3, "Carry index (start = 100)", f"{idx.iloc[-1]:.0f}", f"{idx.index[0]:%b %Y} to {idx.index[-1]:%b %Y}")
    kpi(c4, "Carry return p.a.", f"{ann_ret:+.1f}%", f"vol {vol:.1f}% | Sharpe {sharpe:.2f}")
    kpi(c5, "Uncovered IRP (UIP) slope", f"{ub:.2f}", "UIP holds if slope = 1")
    st.write("")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=dd.index, y=dd["dS_yoy"], name="Annual spot change, % (+ = ZAR depreciation)",
                         marker_color=np.where(dd["dS_yoy"] >= 0, "rgba(232,73,8,0.75)", "rgba(63,182,198,0.75)")),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=dd.index, y=dd["i_diff"], name="Yield differential (i_ZA - i_US), pp",
                             line=dict(color="#f5f5f5", width=2.4)), secondary_y=True)
    fig.update_layout(title="Yield Differential vs Annual Spot Rate Appreciation / Depreciation")
    fig.update_yaxes(title_text="Spot change (%)", secondary_y=False)
    fig.update_yaxes(title_text="Yield differential (pp)", secondary_y=True, showgrid=False)
    st.plotly_chart(layout(fig, 450), width="stretch")

    section("Uncovered Interest Rate Parity (UIP) test")
    colA, colB = st.columns(2)
    with colA:
        f4 = go.Figure()
        f4.add_trace(go.Scatter(x=u.index, y=u["uip_exp"], name="UIP expected ZAR depreciation (next 12m)",
                                line=dict(color=TEAL, width=2)))
        f4.add_trace(go.Scatter(x=u.index, y=u["dS_fwd12"], name="Realised ZAR depreciation (next 12m)",
                                line=dict(color=ORANGE, width=2)))
        f4.update_layout(title="Expected vs Realised ZAR Depreciation")
        f4.update_yaxes(title="%")
        st.plotly_chart(layout(f4, 400), width="stretch")
    with colB:
        xs = np.linspace(u["i_diff"].min(), u["i_diff"].max(), 50)
        us = go.Figure()
        us.add_trace(go.Scatter(x=u["i_diff"], y=u["dS_fwd12"], mode="markers", name="Monthly observation",
                                marker=dict(color=ORANGE, size=6, opacity=0.6), text=u.index.strftime("%b %Y"),
                                hovertemplate="%{text}<br>Yield diff %{x:.2f} pp<br>Next-12m change %{y:.1f}%<extra></extra>"))
        us.add_trace(go.Scatter(x=xs, y=ua + ub * xs, name=f"Fitted: slope {ub:.2f}, R-squared {ur2:.2f}",
                                line=dict(color=TEAL, width=2.4)))
        us.add_trace(go.Scatter(x=xs, y=xs, name="UIP theory (slope 1)", line=dict(color=GREY, dash="dot")))
        us.update_layout(title="UIP Scatter: Yield Differential vs Next-12m Depreciation", hovermode="closest")
        us.update_xaxes(title="Yield differential (pp)")
        us.update_yaxes(title="Realised ZAR depreciation, next 12m (%)")
        st.plotly_chart(layout(us, 400), width="stretch")

    section("Uncovered carry trade tracker", "Strategy: borrow USD at the US T-bill rate, invest in ZAR T-bills, roll every month.")
    dd_series = (idx / idx.cummax() - 1) * 100
    colA, colB = st.columns(2)
    with colA:
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=idx.index, y=idx, name="Uncovered carry index", line=dict(color=ORANGE, width=2.6),
                                fill="tozeroy", fillcolor="rgba(232,73,8,0.12)"))
        f3.add_hline(y=100, line_dash="dot", line_color=GREY)
        f3.update_layout(title="Uncovered Carry Trade Profitability Index (start = 100)")
        st.plotly_chart(layout(f3, 360), width="stretch")
    with colB:
        fd = go.Figure(go.Scatter(x=dd_series.index, y=dd_series, fill="tozeroy", fillcolor="rgba(229,72,77,0.25)",
                                  line=dict(color=RED, width=1.8), name="Drawdown"))
        fd.update_layout(title=f"Drawdown of the Carry Index (max {dd_series.min():.1f}% in {dd_series.idxmin():%b %Y})")
        fd.update_yaxes(title="% below previous peak")
        st.plotly_chart(layout(fd, 360), width="stretch")

    colA, colB = st.columns([1.35, 1])
    with colA:
        hm = (carry * 100).to_frame("r")
        hm["Year"], hm["Month"] = hm.index.year, hm.index.strftime("%b")
        piv = hm.pivot(index="Year", columns="Month", values="r")
        piv = piv[[c for c in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] if c in piv.columns]]
        lim = np.nanpercentile(np.abs(piv.values), 97)
        fh = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index.astype(str), colorscale=HEAT,
                                  zmin=-lim, zmax=lim, zmid=0, colorbar=dict(title="%", thickness=10),
                                  hovertemplate="%{x} %{y}: %{z:.2f}%<extra></extra>"))
        fh.update_layout(title="Carry Return Heatmap (monthly, %): orange = gain, teal = loss", hovermode="closest")
        fh.update_yaxes(autorange="reversed")
        st.plotly_chart(layout(fh, 560), width="stretch")
    with colB:
        skew = carry.skew()
        fhst = go.Figure(go.Histogram(x=carry * 100, nbinsx=45, marker_color=ORANGE, opacity=0.85, name="Months"))
        fhst.add_vline(x=0, line_color=GREY, line_dash="dot")
        fhst.add_vline(x=carry.mean() * 100, line_color="#ffffff", annotation_text="mean", annotation_font_color="#ffffff")
        fhst.update_layout(title=f"Distribution of Monthly Carry Returns (skew {skew:.2f})", hovermode="closest", bargap=0.05)
        fhst.update_xaxes(title="Monthly return (%)")
        fhst.update_yaxes(title="Number of months")
        st.plotly_chart(layout(fhst, 560), width="stretch")

    f5 = go.Figure()
    f5.add_trace(go.Scatter(x=d.index, y=d["fwd_prem"], name="CIP forward premium, % p.a.", line=dict(color=ORANGE, width=2)))
    f5.add_trace(go.Scatter(x=d.index, y=d["i_diff"], name="Yield differential, pp", line=dict(color=TEAL, width=1.6, dash="dot")))
    f5.update_layout(title="Covered Interest Rate Parity (CIP): implied 3m forward premium tracks the yield differential")
    st.plotly_chart(layout(f5, 300), width="stretch")

    worst = carry.idxmin()
    st.markdown(
        f"**Reading.** The average yield pick-up was {d['i_diff'].mean():.2f} pp a year, while the rand depreciated "
        f"{dd['dS_yoy'].mean():.1f}% a year on average, so UIP roughly holds over the full period. Month to month it "
        f"fails: the UIP slope is {ub:.2f} instead of 1, which is the forward premium puzzle. The carry trade won in "
        f"{hit:.0f}% of months, but its returns are negatively skewed ({skew:.2f}): small steady gains are wiped out by "
        f"rare crashes, the worst being {carry.min()*100:.1f}% in {worst:%b %Y}, and the deepest drawdown was "
        f"{dd_series.min():.1f}%. Covered parity is shown through the theoretical forward, because FRED does not "
        "publish ZAR forward quotes."
    )

# ================================================================== TAB 3
with tab3:
    f = d.dropna(subset=["infl_diff", "i_diff"])
    a0, b, r2 = ols(f["infl_diff"], f["i_diff"])
    holds = abs(b - 1) <= 0.3 and r2 >= 0.3
    verdict = "IFE BROADLY HOLDS" if holds else "IFE ONLY PARTIALLY HOLDS"
    vcol = GREEN if holds else ORANGE

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    c1.markdown(
        f"<div class='kpi'><div class='lbl'>Diagnostic</div><div style='margin-top:8px'><span class='badge' "
        f"style='background:{vcol}22;color:{vcol};border:1.5px solid {vcol}'>{verdict}</span></div>"
        f"<div class='sub' style='margin-top:8px'>Rule: slope within 1 +/- 0.3 and R-squared of at least 0.30</div></div>",
        unsafe_allow_html=True,
    )
    kpi(c2, "Slope (beta)", f"{b:.2f}", "interest diff on inflation diff")
    kpi(c3, "R-squared", f"{r2:.2f}", f"correlation {np.sqrt(r2):.2f}")
    kpi(c4, "Real rate differential", f"{d['real_diff'].iloc[-1]:+.2f} pp", "latest, ZA minus US")
    st.write("")

    colA, colB = st.columns([1, 1.25])
    with colA:
        xs = np.linspace(f["infl_diff"].min(), f["infl_diff"].max(), 50)
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=f["infl_diff"], y=f["i_diff"], mode="markers", name="Monthly observation",
                                marker=dict(color=f.index.year, colorscale=[[0, TEAL], [0.5, "#f2c14e"], [1, ORANGE]], size=7,
                                            opacity=0.85, colorbar=dict(title="Year", thickness=10)),
                                text=f.index.strftime("%b %Y"),
                                hovertemplate="%{text}<br>Inflation diff %{x:.2f}<br>Interest diff %{y:.2f}<extra></extra>"))
        sc.add_trace(go.Scatter(x=xs, y=a0 + b * xs, name=f"Fitted: y = {a0:.2f} + {b:.2f}x", line=dict(color=TEAL, width=2.4)))
        sc.add_trace(go.Scatter(x=xs, y=xs, name="IFE line (slope 1)", line=dict(color=GREY, dash="dot")))
        sc.update_layout(title="Inflation Differential vs Interest Rate Differential", hovermode="closest")
        sc.update_xaxes(title="Inflation differential, pp (pi_ZA - pi_US)")
        sc.update_yaxes(title="Interest differential, pp (i_ZA - i_US)")
        st.plotly_chart(layout(sc, 470), width="stretch")
    with colB:
        dl = make_subplots(specs=[[{"secondary_y": True}]])
        dl.add_trace(go.Scatter(x=f.index, y=f["i_diff"], name="Interest rate differential", line=dict(color=ORANGE, width=2.4)), secondary_y=False)
        dl.add_trace(go.Scatter(x=f.index, y=f["infl_diff"], name="Inflation differential", line=dict(color=TEAL, width=2)), secondary_y=True)
        dl.update_layout(title="Dual-Axis View Over Time")
        dl.update_yaxes(title_text="Interest diff (pp)", secondary_y=False)
        dl.update_yaxes(title_text="Inflation diff (pp)", secondary_y=True, showgrid=False)
        st.plotly_chart(layout(dl, 470), width="stretch")

    # rolling 5-year slope
    W = 60
    roll = pd.Series(index=f.index, dtype=float)
    for i in range(W, len(f) + 1):
        w = f.iloc[i - W:i]
        roll.iloc[i - 1] = np.polyfit(w["infl_diff"], w["i_diff"], 1)[0]
    roll = roll.dropna()
    colA, colB = st.columns(2)
    with colA:
        fr = go.Figure()
        fr.add_trace(go.Scatter(x=roll.index, y=roll, name="Rolling 5-year IFE slope", line=dict(color=ORANGE, width=2.4)))
        fr.add_hline(y=1, line_dash="dot", line_color="#ffffff", annotation_text="IFE theory = 1", annotation_font_color="#ffffff")
        fr.add_hline(y=0, line_color=GREY)
        fr.update_layout(title="Rolling 5-Year IFE Slope (60-month window)")
        fr.update_yaxes(title="Slope")
        st.plotly_chart(layout(fr, 380), width="stretch")
    with colB:
        fg = go.Figure(go.Scatter(x=f.index, y=f["ife_gap"], fill="tozeroy", fillcolor="rgba(232,73,8,0.25)",
                                  line=dict(color=ORANGE, width=1.8), name="IFE gap"))
        fg.add_hline(y=0, line_color=GREY)
        fg.update_layout(title="IFE Gap: Interest Differential minus Inflation Differential (pp)")
        fg.update_yaxes(title="pp")
        st.plotly_chart(layout(fg, 380), width="stretch")

    colA, colB = st.columns(2)
    with colA:
        f4l = go.Figure()
        f4l.add_trace(go.Scatter(x=f.index, y=f["i_ZA"], name="South Africa T-bill rate", line=dict(color=ORANGE, width=2.4)))
        f4l.add_trace(go.Scatter(x=f.index, y=f["pi_ZA"], name="South Africa inflation", line=dict(color=ORANGE, width=1.6, dash="dot")))
        f4l.add_trace(go.Scatter(x=f.index, y=f["i_US"], name="US T-bill rate", line=dict(color=TEAL, width=2.4)))
        f4l.add_trace(go.Scatter(x=f.index, y=f["pi_US"], name="US inflation", line=dict(color=TEAL, width=1.6, dash="dot")))
        f4l.update_layout(title="Domestic Fisher Check: Nominal Rate vs Inflation in Each Country (%)")
        st.plotly_chart(layout(f4l, 400), width="stretch")
    with colB:
        rd = go.Figure(go.Bar(x=f.index, y=f["real_diff"], marker_color=np.where(f["real_diff"] >= 0, ORANGE, TEAL)))
        rd.update_layout(title="Real Interest Rate Differential (ZA real rate minus US real rate), pp")
        st.plotly_chart(layout(rd, 400), width="stretch")

    st.markdown(
        f"**Reading.** A slope of {b:.2f} against a theoretical value of 1, with R-squared of {r2:.2f}, shows that "
        "nominal rate gaps only partly track inflation gaps. The rolling 5-year slope moved between "
        f"{roll.min():.2f} and {roll.max():.2f}, so the link is unstable over time. The IFE gap averaged "
        f"{f['ife_gap'].mean():+.2f} pp and the real rate differential averaged {f['real_diff'].mean():+.2f} pp, which "
        "means South African T-bills usually paid a real premium. This reflects the South African Reserve Bank's (SARB) "
        "inflation-targeting stance (3 to 6% band) and a country risk premium, while US rates were held near zero "
        "after 2008 and 2020 regardless of inflation."
    )

# ================================================================== TAB 4
with tab4:
    st.markdown("**Compiled monthly dataset (frequency matched, no missing values in the analysis window)**")
    show = full.loc[start:end, ["S", "CPI_ZA", "CPI_US", "i_ZA", "i_US", "pi_ZA", "pi_US", "S_ppp", "misalign",
                                "i_diff", "dS_yoy", "carry_m", "real_diff"]].round(4)
    st.dataframe(show, width="stretch", height=380)
    st.download_button("Download monthly dataset (CSV)", show.to_csv().encode(), "zar_usd_parity_dataset.csv", "text/csv")
    st.markdown("**Annual absolute PPP table (Penn World Table, PWT 11.0, via FRED)**")
    at = ann[["PL_ZA", "PL_US", "XR_PWT", "rel_price", "S_abs_ppp", "S_actual", "abs_misalign"]].round(4)
    at.columns = ["Price level ZA", "Price level US", "PWT exchange rate", "Relative price level",
                  "Absolute PPP rate", "Actual average spot", "Absolute misalignment (%)"]
    st.dataframe(at, width="stretch", height=300)
    st.download_button("Download annual PPP table (CSV)", at.to_csv().encode(), "zar_usd_annual_ppp.csv", "text/csv")
    st.markdown(
        """
| Variable | FRED series | Description | Unit / frequency |
|---|---|---|---|
| S | EXSFUS | South African Rand to US Dollar spot rate, average of daily rates | ZAR per USD, monthly |
| CPI_ZA | ZAFCPIALLMINMEI | South Africa Consumer Price Index (CPI), all items (OECD) | Index 2015 = 100, monthly |
| CPI_US | CPIAUCSL | US CPI for all urban consumers, seasonally adjusted | Index 1982-84 = 100, monthly |
| i_ZA | INTGSTZAM193N | South Africa Treasury bill rate (IMF) | % p.a., monthly |
| i_US | TB3MS | US 3-month Treasury bill, secondary market | % p.a., monthly |
| PL_ZA | PLGDPOZAA670NRUG | Price level of output-side GDP, South Africa (PWT) | US 2021 = 1, annual |
| PL_US | PLGDPOUSA670NRUG | Price level of output-side GDP, United States (PWT) | US 2021 = 1, annual |
| XR_PWT | XRNCUSZAA618NRUG | Exchange rate, market and estimated (PWT) | ZAR per USD, annual |
"""
    )
