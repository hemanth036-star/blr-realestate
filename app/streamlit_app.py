"""Bangalore Real Estate Price Analyzer - Streamlit app.

Run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.clean import CLEAN, RAW, clean  # noqa: E402
from src.model import METRICS, fit_final, predict  # noqa: E402

# ---------- palette ----------
BLUE, ORANGE, GRAY, RED = "#257de0", "#f47230", "#9c9c9c", "#ec4647"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

st.set_page_config(page_title="Bangalore Real Estate Analyzer", page_icon="🏠", layout="wide")


def style(fig, height=380):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=TEXT, size=13), title_font=dict(size=15),
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
        legend=dict(orientation="h", y=1.08, x=0), bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color=TEXT2)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#cccccc", tickfont_color=TEXT2)
    return fig


def inr(lakhs: float) -> str:
    """45.2 -> '₹45.2 L', 152 -> '₹1.52 Cr'"""
    return f"₹{lakhs / 100:.2f} Cr" if lakhs >= 100 else f"₹{lakhs:.1f} L"


@st.cache_data
def load_data() -> pd.DataFrame:
    if CLEAN.exists():
        return pd.read_csv(CLEAN)
    return clean(pd.read_csv(RAW), verbose=False)


@st.cache_resource
def load_model(_df: pd.DataFrame):
    return fit_final(_df)


@st.cache_data
def scored(_df: pd.DataFrame) -> pd.DataFrame:
    """Every listing with its model-estimated fair price."""
    p = predict(load_model(_df), _df)
    out = _df.join(p)
    out["gap"] = out["price"] / out["pred"] - 1          # +ve = priced above model
    return out


df = load_data()
model = load_model(df)
city_pps = df["price_per_sqft"].median()

st.title("🏠 Bangalore Real Estate Price Analyzer")
st.caption(f"{len(df):,} cleaned listings · {df.location.nunique() - 1} localities · "
           "prices in ₹ lakhs (1 Cr = 100 L)")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Market overview", "Locality explorer", "💰 Price predictor", "🔎 Bargain finder",
     "Model performance"])

# ======================= 1. MARKET OVERVIEW =======================
with tab1:
    k = st.columns(4)
    k[0].metric("Listings analysed", f"{len(df):,}")
    k[1].metric("Median price", inr(df.price.median()))
    k[2].metric("Median ₹ / sqft", f"₹{city_pps:,.0f}")
    k[3].metric("Ready to move", f"{df.ready_to_move.mean():.0%}")

    a, b = st.columns(2)
    clip = df[df.price <= df.price.quantile(0.98)]
    fig = go.Figure(go.Histogram(x=clip.price, nbinsx=60, marker_color=BLUE,
                                 hovertemplate="₹%{x} L<br>%{y} listings<extra></extra>"))
    fig.update_layout(title="Price distribution (bottom 98%)",
                      xaxis_title="Price (₹ lakhs)", yaxis_title="Listings")
    a.plotly_chart(style(fig), width="stretch")

    bhk = (df[df.bhk <= 5].groupby("bhk")
           .agg(price=("price", "median"), pps=("price_per_sqft", "median"), n=("price", "size"))
           .reset_index())
    fig = go.Figure(go.Bar(x=bhk.bhk.astype(str) + " BHK", y=bhk.price, marker_color=BLUE,
                           text=[inr(v) for v in bhk.price], textposition="outside",
                           cliponaxis=False, customdata=bhk[["n", "pps"]],
                           hovertemplate="%{x}<br>Median %{text}<br>₹%{customdata[1]:,.0f}/sqft"
                                         "<br>%{customdata[0]} listings<extra></extra>"))
    fig.update_layout(title="Median price by size", yaxis_title="₹ lakhs")
    b.plotly_chart(style(fig), width="stretch")

    a, b = st.columns(2)
    at = df.groupby("area_type").agg(pps=("price_per_sqft", "median"), n=("price", "size")) \
           .sort_values("pps").reset_index()
    fig = go.Figure(go.Bar(x=at.pps, y=at.area_type, orientation="h", marker_color=BLUE,
                           text=[f"₹{v:,.0f}" for v in at.pps], textposition="outside",
                           cliponaxis=False, customdata=at.n,
                           hovertemplate="%{y}<br>₹%{x:,.0f}/sqft · %{customdata} listings<extra></extra>"))
    fig.update_layout(title="Median ₹/sqft by area type")
    fig.update_xaxes(range=[0, at.pps.max() * 1.18])
    a.plotly_chart(style(fig, 320), width="stretch")

    rt = df.groupby("ready_to_move")["price_per_sqft"].median()
    lbl = ["Under construction", "Ready to move"]
    fig = go.Figure(go.Bar(x=lbl, y=[rt.get(0), rt.get(1)], marker_color=[GRAY, BLUE],
                           text=[f"₹{rt.get(0):,.0f}", f"₹{rt.get(1):,.0f}"],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: ₹%{y:,.0f}/sqft<extra></extra>"))
    fig.update_layout(title="Median ₹/sqft: ready vs under construction")
    b.plotly_chart(style(fig, 320), width="stretch")

# ======================= 2. LOCALITY EXPLORER =======================
with tab2:
    min_n = st.slider("Minimum listings per locality", 10, 100, 20, 5,
                      help="Hide localities with too few listings to be reliable")
    loc = (df[df.location != "Other"].groupby("location")
           .agg(pps=("price_per_sqft", "median"), price=("price", "median"),
                n=("price", "size")).query("n >= @min_n"))
    a, b = st.columns(2)
    for col, data, title, color in [
        (a, loc.nlargest(15, "pps").sort_values("pps"), "Most expensive localities", BLUE),
        (b, loc.nsmallest(15, "pps").sort_values("pps", ascending=False),
         "Most affordable localities", ORANGE)]:
        fig = go.Figure(go.Bar(x=data.pps, y=data.index, orientation="h", marker_color=color,
                               text=[f"₹{v:,.0f}" for v in data.pps], textposition="outside",
                               cliponaxis=False, customdata=data[["n"]],
                               hovertemplate="%{y}<br>₹%{x:,.0f}/sqft<br>%{customdata[0]} listings"
                                             "<extra></extra>"))
        fig.add_vline(x=city_pps, line_dash="dot", line_color=GRAY)
        fig.update_layout(title=f"{title} (median ₹/sqft · dotted = city median)")
        fig.update_xaxes(range=[0, data.pps.max() * 1.18])
        col.plotly_chart(style(fig, 520), width="stretch")

    st.divider()
    pick = st.selectbox("Look up a locality", sorted(loc.index),
                        index=sorted(loc.index).index("Whitefield") if "Whitefield" in loc.index else 0)
    d = df[df.location == pick]
    k = st.columns(4)
    k[0].metric("Listings", len(d))
    k[1].metric("Median price", inr(d.price.median()))
    k[2].metric("Median ₹/sqft", f"₹{d.price_per_sqft.median():,.0f}",
                f"{d.price_per_sqft.median() / city_pps - 1:+.0%} vs city", delta_color="off")
    k[3].metric("Ready to move", f"{d.ready_to_move.mean():.0%}")
    mix = d[d.bhk <= 5].groupby("bhk").agg(price=("price", "median"), n=("price", "size")).reset_index()
    fig = go.Figure(go.Bar(x=mix.bhk.astype(str) + " BHK", y=mix.price, marker_color=BLUE,
                           text=[inr(v) for v in mix.price], textposition="outside",
                           cliponaxis=False, customdata=mix.n,
                           hovertemplate="%{x}: median %{text}<br>%{customdata} listings<extra></extra>"))
    fig.update_layout(title=f"{pick}: median price by size", yaxis_title="₹ lakhs")
    st.plotly_chart(style(fig, 320), width="stretch")

# ======================= 3. PRICE PREDICTOR =======================
with tab3:
    st.markdown("Estimate a fair price for a property, and check whether an asking price is reasonable.")
    locs = sorted(l for l in df.location.unique() if l != "Other") + ["Other"]
    c = st.columns(3)
    p_loc = c[0].selectbox("Locality", locs, index=locs.index("Whitefield") if "Whitefield" in locs else 0)
    p_sqft = c[1].number_input("Area (sqft)", 300, 15000, 1200, 50)
    p_bhk = c[2].selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5, 6], index=1)
    c = st.columns(4)
    p_bath = c[0].selectbox("Bathrooms", [1, 2, 3, 4, 5, 6], index=1)
    p_balc = c[1].selectbox("Balconies", [0, 1, 2, 3], index=1)
    p_area = c[2].selectbox("Area type", sorted(df.area_type.unique()),
                            index=sorted(df.area_type.unique()).index("Super built-up Area"))
    p_ready = c[3].radio("Status", ["Ready to move", "Under construction"]) == "Ready to move"
    asking = st.number_input("Asking price in ₹ lakhs (optional, for the deal check)", 0.0, 5000.0,
                             0.0, 1.0)

    if p_sqft / p_bhk < 300:
        st.warning("Less than 300 sqft per bedroom is unusual; the estimate may be unreliable.")
    row = pd.DataFrame([{"location": p_loc, "area_type": p_area, "total_sqft": p_sqft,
                         "bhk": p_bhk, "bath": p_bath, "balcony": p_balc,
                         "ready_to_move": int(p_ready)}])
    r = predict(model, row).iloc[0]

    st.divider()
    k = st.columns(3)
    k[0].metric("Estimated fair price", inr(r.pred))
    k[1].metric("Likely range (80%)", f"{inr(r.low)} – {inr(r.high)}")
    k[2].metric("Implied ₹/sqft", f"₹{r.pred * 1e5 / p_sqft:,.0f}")

    if asking > 0:
        gap = asking / r.pred - 1
        if asking < r.low:
            st.success(f"✅ **Good deal**: the asking price is {abs(gap):.0%} below the estimate, "
                       "below the usual range for similar homes.")
        elif asking > r.high:
            st.error(f"⚠️ **Overpriced**: the asking price is {gap:.0%} above the estimate, "
                     "above the usual range. Worth negotiating.")
        else:
            st.info(f"⚖️ **Fair price**: the asking price is within the usual range ({gap:+.0%} vs estimate).")

    # gauge-style comparison
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[r.low, r.high], y=[0, 0], mode="lines",
                             line=dict(color="#b6d5f8", width=14), name="Likely range",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[r.pred], y=[0], mode="markers", name="Estimate",
                             marker=dict(color=BLUE, size=16, line=dict(width=2, color="white")),
                             hovertemplate="Estimate ₹%{x:.1f} L<extra></extra>"))
    if asking > 0:
        fig.add_trace(go.Scatter(x=[asking], y=[0], mode="markers", name="Asking price",
                                 marker=dict(color=ORANGE, size=16, symbol="diamond",
                                             line=dict(width=2, color="white")),
                                 hovertemplate="Asking ₹%{x:.1f} L<extra></extra>"))
    lo_x = min(r.low, asking if asking > 0 else r.low)
    hi_x = max(r.high, asking if asking > 0 else r.high)
    pad = (hi_x - lo_x) * 0.12
    fig.update_yaxes(visible=False)
    fig.update_xaxes(range=[lo_x - pad, hi_x + pad])
    fig.update_layout(title="Where the price sits", xaxis_title="₹ lakhs")
    st.plotly_chart(style(fig, 200), width="stretch")

    sim = df[(df.location == p_loc) & (df.bhk == p_bhk)
             & df.total_sqft.between(p_sqft * 0.8, p_sqft * 1.2)]
    st.markdown(f"**Comparable listings** in {p_loc}: {p_bhk} BHK, {int(p_sqft * .8)}–{int(p_sqft * 1.2)} sqft "
                f"({len(sim)} found)")
    if len(sim):
        sim = sim.assign(diff=(sim.total_sqft - p_sqft).abs()).sort_values("diff")
        st.caption(f"Median of comparables: {inr(sim.price.median())} · "
                   f"₹{sim.price_per_sqft.median():,.0f}/sqft")
        st.dataframe(sim[["location", "bhk", "bath", "total_sqft", "area_type", "price",
                          "price_per_sqft"]].head(20),
                     hide_index=True, width="stretch",
                     column_config={"location": "Locality", "bhk": "BHK", "bath": "Baths",
                                    "area_type": "Area type",
                                    "price": st.column_config.NumberColumn("Price (₹ L)", format="%.1f"),
                                    "price_per_sqft": st.column_config.NumberColumn("₹/sqft", format="%.0f"),
                                    "total_sqft": st.column_config.NumberColumn("Sqft", format="%.0f")})

# ======================= 4. BARGAIN FINDER =======================
with tab4:
    st.markdown("Listings whose asking price is well **below** the model's fair-price estimate. "
                "These are potential bargains, or listings with something the data doesn't capture "
                "(condition, floor, legal issues), so they're worth a closer look.")
    s = scored(df)
    c = st.columns(3)
    f_loc = c[0].multiselect("Localities", sorted(df.location.unique()), placeholder="All")
    f_bhk = c[1].multiselect("BHK", sorted(df.bhk.unique()), placeholder="All")
    f_gap = c[2].slider("Minimum discount vs estimate", 10, 50, 25, 5, format="%d%%")
    b = s[s.gap <= -f_gap / 100]
    if f_loc:
        b = b[b.location.isin(f_loc)]
    if f_bhk:
        b = b[b.bhk.isin(f_bhk)]
    k = st.columns(3)
    k[0].metric("Potential bargains", len(b))
    k[1].metric("Median discount", f"{-b.gap.median():.0%}" if len(b) else "–")
    k[2].metric("Share of all listings", f"{len(b) / len(s):.1%}")
    st.dataframe(
        b.sort_values("gap")[["location", "bhk", "total_sqft", "area_type", "price", "pred", "gap"]],
        hide_index=True, width="stretch",
        column_config={"location": "Locality", "bhk": "BHK", "area_type": "Area type",
                       "price": st.column_config.NumberColumn("Asking (₹ L)", format="%.1f"),
                       "pred": st.column_config.NumberColumn("Fair estimate (₹ L)", format="%.1f"),
                       "gap": st.column_config.NumberColumn("vs estimate", format="percent"),
                       "total_sqft": st.column_config.NumberColumn("Sqft", format="%.0f")})
    st.download_button("Download as CSV", b.to_csv(index=False), "bargains.csv", "text/csv")

# ======================= 5. MODEL PERFORMANCE =======================
with tab5:
    if METRICS.exists():
        m = json.loads(METRICS.read_text())
        res = pd.DataFrame(m["results"])
        st.markdown(f"Four models compared with **5-fold cross-validation** on {m['n_listings']:,} "
                    f"listings. The app uses **{model['name']}**.")
        st.dataframe(res, hide_index=True, width="stretch", column_config={
            "R2": st.column_config.NumberColumn("R²", format="%.3f"),
            "MAE_lakhs": st.column_config.NumberColumn("Mean abs. error (₹ L)", format="%.1f"),
            "MAPE": st.column_config.NumberColumn("Mean % error", format="percent"),
            "within_10pct": st.column_config.NumberColumn("Within ±10%", format="percent")})
    st.info("**Why does Linear Regression win?** Using log(price) and log(sqft) turns the model into "
            "*price ≈ locality premium × size^β*. That matches how property is actually priced, so the "
            "simple model generalises better than tree models, which can't extrapolate beyond the "
            "sizes they have seen.")

    s = scored(df)
    samp = s.sample(min(3000, len(s)), random_state=1)
    lim = float(np.quantile(s.price, 0.99))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[10, lim], y=[10, lim], mode="lines", name="Perfect prediction",
                             line=dict(color=GRAY, width=2, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=samp.price, y=samp.pred, mode="markers", name="Listings",
                             marker=dict(color=BLUE, size=8, opacity=0.45,
                                         line=dict(width=1, color="white")),
                             customdata=samp[["location", "bhk"]],
                             hovertemplate="%{customdata[0]} · %{customdata[1]} BHK"
                                           "<br>Actual ₹%{x:.1f} L<br>Predicted ₹%{y:.1f} L<extra></extra>"))
    fig.update_layout(title="Actual vs predicted price (in-sample, 3,000 listings)",
                      xaxis_title="Actual (₹ lakhs)", yaxis_title="Predicted (₹ lakhs)")
    fig.update_xaxes(range=[0, lim]); fig.update_yaxes(range=[0, lim])
    style(fig, 500)
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0))
    st.plotly_chart(fig, width="stretch")

st.caption("Data: Bengaluru House Price dataset (public listings data, Kaggle). Listing prices from "
           "around 2017–18, so use for analysis and learning, not for current valuations.")
