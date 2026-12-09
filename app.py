"""Profitability decision-support app (Streamlit).

Run locally:  .venv/bin/python -m streamlit run app.py

Uploaded data stays in this browser session's server memory only: it is never
written to disk, cached across sessions, logged or sent to other services.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics as A
from analytics import fmt_inr, pct

st.set_page_config(page_title="Profitability Decision Support", page_icon="📈", layout="wide")

COLORS = {"base": "#64748b", "scen": "#2563eb", "pos": "#16a34a", "neg": "#dc2626", "warn": "#d97706"}
DIM_LABELS = {**A.DIMENSIONS, "disc_band": "Discount band", "hour": "Order hour", "late_label": "Delivery status"}
DATA_KEY = "_data"          # session-only store for the parsed upload
WIDGET_PREFIX = "w:"        # widget keys are namespaced by upload id so a new file resets them


def lakh(x):
    return x / 1e5


def show(fig, key=None):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch", key=key)


def money_cols(cols):
    return {c: st.column_config.NumberColumn(c, format="₹%.2f L") for c in cols}


def pct_cols(cols):
    return {c: st.column_config.NumberColumn(c, format="%.1f%%") for c in cols}


# --------------------------------------------------------------------------
# Session-scoped data handling
# --------------------------------------------------------------------------
def clear_session_data():
    for k in list(st.session_state.keys()):
        if k in (DATA_KEY, "_current_scenario", "_plan_loaded") or str(k).startswith((WIDGET_PREFIX, "gs_")):
            del st.session_state[k]


def load_upload(uploaded, merge_aliases: bool):
    """Parse the upload once per (file, option); keep it only in this session's state."""
    if uploaded is None:
        clear_session_data()
        return None
    sig = (uploaded.file_id, merge_aliases)
    cur = st.session_state.get(DATA_KEY)
    if cur is not None and cur["sig"] == sig:
        return cur
    if cur is None or cur["sig"][0] != uploaded.file_id:
        clear_session_data()  # a different file: drop previous data, filters and results
    try:
        raw = A.read_csv_bytes(uploaded.getvalue())
        df, rep = A.clean(raw, merge_city_aliases=merge_aliases)
        st.session_state[DATA_KEY] = {"sig": sig, "name": uploaded.name, "df": df, "rep": rep, "error": None,
                                      "rate_table": A.band_return_rates(df)}
    except A.DataError as e:
        st.session_state[DATA_KEY] = {"sig": sig, "name": uploaded.name, "df": None, "rep": None, "error": str(e)}
    except Exception as e:  # unexpected parsing problem: report type only, never the content
        st.session_state[DATA_KEY] = {"sig": sig, "name": uploaded.name, "df": None, "rep": None,
                                      "error": f"The file could not be processed ({type(e).__name__}). "
                                               "Please check it is a valid CSV with the expected columns."}
    return st.session_state[DATA_KEY]


def load_plan(p, dmax_now):
    """Button callback: copy a goal-seek plan into the What-if sliders (runs before widgets are drawn)."""
    st.session_state[wkey("cap")] = float(min(p.get("disc_cap", 100.0), dmax_now))
    for k, wk, step in [("return_reduction", "rr", 1), ("late_fix", "lf", 5), ("delivery_saving", "dsv", 1),
                        ("salvage", "salv", 5)]:
        st.session_state[wkey(wk)] = int(min(np.ceil(p.get(k, 0.0) / step) * step,
                                             {"rr": 60, "lf": 100, "dsv": 40, "salv": 80}[wk]))
    st.session_state["_plan_loaded"] = True


def wkey(name):
    fid = st.session_state[DATA_KEY]["sig"][0]
    return f"{WIDGET_PREFIX}{fid}:{name}"


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("📁 Data")
    st.caption("⚠️ **Public classroom app.** Do not upload confidential or personal data. "
               "Your file is processed in memory for your session only and is not stored.")
    uploaded = st.file_uploader("Upload an orders CSV", type=["csv"], key="uploader",
                                help="Any file name is fine. Required columns are listed on the start page.")
    merge = st.toggle("Merge city name variants (e.g. Bangalore → Bengaluru)", value=True, key="merge_alias")

state = load_upload(uploaded, merge)

st.title("📈 Profitability Decision Support")
if st.session_state.pop("_plan_loaded", False):
    st.toast("Goal-seek plan loaded into the What-if tab (rounded up to slider steps).")

if state is None:
    st.info("**To begin, upload an orders CSV file using the panel on the left** (click *Browse files*). "
            "Any file name is accepted, provided the file has the columns below.")
    st.warning("This is a public classroom application. Please do not upload confidential or personal data. "
               "Uploaded data stays in server memory for your session only and is cleared when you remove the file.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Required columns")
        st.dataframe(pd.DataFrame([(v[0], v[1]) for v in A.REQUIRED.values()], columns=["Column", "Meaning"]),
                     hide_index=True)
    with c2:
        st.subheader("Optional columns (enable more analysis)")
        st.dataframe(pd.DataFrame([(v[0], v[1]) for v in A.OPTIONAL.values()], columns=["Column", "Meaning"]),
                     hide_index=True)
    st.caption("Column names are matched ignoring upper/lower case, spaces and underscores. Amounts are in INR.")
    st.stop()

if state["error"]:
    st.error(f"**'{state['name']}' could not be used.** {state['error']}")
    st.info("Upload a corrected file to continue. The required columns are listed on the start page "
            "(remove the file to see it).")
    st.stop()

df_all: pd.DataFrame = state["df"]
rep = state["rep"]

# ---- filters
with st.sidebar:
    st.header("🔎 Filters")
    dmin, dmax = df_all["date"].min().date(), df_all["date"].max().date()
    dr = st.date_input("Order date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key=wkey("dates"))
    sel = {}
    for dim, label in A.DIMENSIONS.items():
        opts = sorted(df_all[dim].unique())
        sel[dim] = st.multiselect(label, opts, default=opts, key=wkey(f"f_{dim}"),
                                  help="Remove items to exclude them. Clear all = nothing selected.")
    if st.button("Reset filters", width="stretch"):
        for k in list(st.session_state.keys()):
            if str(k).startswith(wkey("f_")) or k == wkey("dates"):
                del st.session_state[k]
        st.rerun()

if isinstance(dr, (tuple, list)) and len(dr) == 2:
    d_from, d_to = pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
else:  # user is mid-way through picking a range
    d_from = d_to = pd.Timestamp(dr[0] if isinstance(dr, (tuple, list)) else dr)
mask = df_all["date"].between(d_from, d_to)
for dim, vals in sel.items():
    mask &= df_all[dim].isin(vals)
df = df_all[mask]
filtered = len(df) < len(df_all)

st.caption(f"File: **{state['name']}** · {rep['rows_out']:,} usable orders "
           f"({rep['date_min']:%d %b %Y} – {rep['date_max']:%d %b %Y}) · "
           f"Showing **{len(df):,}** orders{' (filtered)' if filtered else ''}.")

if len(df) == 0:
    st.warning("**No orders match the current filters.** Widen the date range or add back categories, "
               "campaigns, channels, cities or products in the sidebar (or click *Reset filters*).")
    st.stop()

K = A.kpis(df)
K_all = A.kpis(df_all)
has_dlv, has_rt = A.has_delivery(df), A.has_rating(df)

tabs = st.tabs(["📊 Overview", "🔍 Profit drivers", "🚚 Returns, delivery & customers", "💡 Management Insights",
                "🧪 What-if scenarios", "🎯 Goal seek", "✅ Action priorities", "📘 Definitions & data quality"])

# ==========================================================================
# 1. Overview
# ==========================================================================
with tabs[0]:
    st.subheader("Actual historical performance")
    if filtered:
        st.caption("Small grey figures under each value compare this filtered segment with all orders in the file.")

    def delta(key, kind):
        if not filtered or np.isnan(K[key]) or np.isnan(K_all[key]):
            return None
        d = K[key] - K_all[key]
        return f"{d * 100:+.1f} pts vs all" if kind == "pct" else (f"{d:+.2f} vs all" if kind == "num" else None)

    r1 = st.columns(4)
    r1[0].metric("Gross sales", fmt_inr(K["gross"]), help="Units × list price, before discounts.")
    r1[1].metric("Net sales (revenue)", fmt_inr(K["net"]), help="Sales after discounts, before returns.")
    r1[2].metric("Contribution profit", fmt_inr(K["cp"]),
                 help="Net sales − refunds − product cost − delivery − return handling.")
    r1[3].metric("Profit margin", pct(K["margin"]), delta(("margin"), "pct"),
                 help="Contribution profit ÷ Net sales.")
    r2 = st.columns(4)
    r2[0].metric("Orders", f"{K['orders']:,}", help="Number of orders in the current selection.")
    r2[1].metric("Average discount", pct(K["discount_rate"]), delta("discount_rate", "pct"), delta_color="inverse",
                 help="Total discounts ÷ Gross sales.")
    r2[2].metric("Return rate", pct(K["return_rate"]), delta("return_rate", "pct"), delta_color="inverse",
                 help="Returned orders ÷ All orders.")
    r2[3].metric("Loss-making orders", pct(K["loss_order_share"]), delta("loss_order_share", "pct"),
                 delta_color="inverse", help="Share of orders with negative contribution profit.")
    r3 = st.columns(4)
    r3[0].metric("On-time delivery", pct(K["on_time_rate"]) if has_dlv else "n/a", delta("on_time_rate", "pct"),
                 help="Orders delivered within the promised hours.")
    r3[1].metric("Avg customer rating", f"{K['avg_rating']:.2f} / 5" if has_rt else "n/a", delta("avg_rating", "num"),
                 help="Average of rated orders only.")
    r3[2].metric("Average order value", fmt_inr(K["aov"]), help="Net sales ÷ Orders.")
    r3[3].metric("Profit per order", fmt_inr(K["cp_per_order"]), help="Contribution profit ÷ Orders.")

    c1, c2 = st.columns([1.1, 1])
    with c1:
        b = A.profit_bridge(K)
        fig = go.Figure(go.Waterfall(x=b["step"], y=lakh(b["value"]), measure=b["measure"],
                                     text=[fmt_inr(v) for v in b["value"]], textposition="outside",
                                     decreasing={"marker": {"color": COLORS["neg"]}},
                                     increasing={"marker": {"color": COLORS["pos"]}},
                                     totals={"marker": {"color": COLORS["scen"]}}))
        fig.update_layout(title="From gross sales to contribution profit (₹ lakh)", yaxis_title="₹ lakh",
                          showlegend=False)
        show(fig)
    with c2:
        span = (df["date"].max() - df["date"].min()).days
        freq, flabel = ("D", "Daily") if span <= 31 else (("W-MON", "Weekly") if span <= 370 else ("MS", "Monthly"))
        tr = (df.set_index("date").resample(freq, label="left", closed="left")[["net", "cp"]].sum()
              .reset_index())
        tr["margin"] = np.where(tr["net"] > 0, tr["cp"] / tr["net"] * 100, np.nan)
        fig = go.Figure()
        fig.add_bar(x=tr["date"], y=lakh(tr["net"]), name="Net sales (₹ L)", marker_color="#93c5fd")
        fig.add_bar(x=tr["date"], y=lakh(tr["cp"]), name="Contribution profit (₹ L)", marker_color=COLORS["scen"])
        fig.add_scatter(x=tr["date"], y=tr["margin"], name="Margin %", yaxis="y2", mode="lines+markers",
                        line=dict(color=COLORS["warn"]))
        fig.update_layout(title=f"{flabel} sales, profit and margin", barmode="overlay",
                          yaxis=dict(title="₹ lakh"), yaxis2=dict(title="Margin %", overlaying="y", side="right"))
        show(fig)
    st.caption("All figures on this tab are **actual historical results** for the selected orders. "
               "Very short periods at the edges of the date range may be partial.")

# ==========================================================================
# 2. Profit drivers
# ==========================================================================
with tabs[1]:
    st.subheader("Where is profit made and lost?")
    dfx = df.copy()
    if has_dlv:
        dfx["late_label"] = np.where(dfx["late"].isna(), "Unknown", np.where(dfx["late"] == 1, "Late", "On time"))
    dims = ["category", "product", "campaign", "channel", "city", "disc_band"] + \
           (["late_label"] if has_dlv else []) + (["hour"] if "hour" in dfx and dfx["hour"].notna().any() else [])
    c1, c2 = st.columns([1, 2])
    dim = c1.selectbox("Break down by", dims, format_func=lambda d: DIM_LABELS.get(d, d), key=wkey("drv_dim"))
    metric = c2.radio("Rank by", ["Profit margin", "Contribution profit", "Return rate"], horizontal=True,
                      key=wkey("drv_metric"))
    t = A.segment_table(dfx, dim)
    col = {"Profit margin": "margin", "Contribution profit": "cp", "Return rate": "return_rate"}[metric]
    t = t.sort_values(dim if dim in ("disc_band", "hour") else col)
    t["label"] = t[dim].astype(str)
    yv = t[col] * 100 if col != "cp" else lakh(t[col])
    fig = go.Figure(go.Bar(x=yv, y=t["label"], orientation="h",
                           marker_color=np.where(t["cp"] < 0, COLORS["neg"], COLORS["scen"]),
                           text=[f"{v:.1f}%" if col != "cp" else fmt_inr(c) for v, c in zip(yv, t[col])],
                           textposition="auto",
                           customdata=np.stack([t["orders"], t["avg_discount"], t["return_rate"] * 100], axis=1),
                           hovertemplate="%{y}<br>Orders %{customdata[0]:,}<br>Avg discount %{customdata[1]:.1f}%"
                                         "<br>Return rate %{customdata[2]:.1f}%<extra></extra>"))
    fig.update_layout(title=f"{metric} by {DIM_LABELS.get(dim, dim).lower()} (red = loss-making)",
                      xaxis_title="%" if col != "cp" else "₹ lakh", height=max(350, 28 * len(t) + 120))
    if col == "margin":
        fig.add_vline(x=K["margin"] * 100, line_dash="dash", line_color=COLORS["base"],
                      annotation_text=f"Overall {pct(K['margin'])}")
    show(fig)
    with st.expander("Show the table behind this chart"):
        disp = t[[dim, "orders", "gross", "discount", "net", "refunds", "cogs", "delivery", "rh", "cp", "margin",
                  "avg_discount", "return_rate"] + [c for c in ("late_rate", "avg_rating") if c in t]].copy()
        for c in ["gross", "discount", "net", "refunds", "cogs", "delivery", "rh", "cp"]:
            disp[c] = lakh(disp[c])
        for c in ["margin", "return_rate", "late_rate"]:
            if c in disp:
                disp[c] = disp[c] * 100
        disp = disp.rename(columns={dim: DIM_LABELS.get(dim, dim), "rh": "return handling", "cogs": "product cost",
                                    "cp": "contribution profit", "avg_discount": "avg discount %"})
        st.dataframe(disp, hide_index=True,
                     column_config={**money_cols(["gross", "discount", "net", "refunds", "product cost", "delivery",
                                                  "return handling", "contribution profit"]),
                                    **pct_cols(["margin", "return_rate", "late_rate", "avg discount %"]),
                                    "avg_rating": st.column_config.NumberColumn("avg rating", format="%.2f")})

    c1, c2 = st.columns(2)
    with c1:
        bt = A.segment_table(df, "disc_band").sort_values("disc_band")
        fig = go.Figure()
        fig.add_bar(x=bt["disc_band"], y=bt["margin"] * 100, name="Margin %",
                    marker_color=np.where(bt["margin"] < 0, COLORS["neg"], COLORS["scen"]))
        fig.add_scatter(x=bt["disc_band"], y=bt["return_rate"] * 100, name="Return rate %", yaxis="y2",
                        mode="lines+markers", line=dict(color=COLORS["warn"]))
        fig.update_layout(title="Discount depth vs margin and returns", xaxis_title="Discount band",
                          yaxis_title="Margin %", yaxis2=dict(title="Return rate %", overlaying="y", side="right"))
        show(fig)
    with c2:
        pv = A.segment_table(df, ["category", "campaign"])
        hm = pv.pivot(index="category", columns="campaign", values="margin") * 100
        cnt = pv.pivot(index="category", columns="campaign", values="orders")
        fig = px.imshow(hm, text_auto=".1f", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                        aspect="auto", labels=dict(color="Margin %"))
        fig.update_traces(customdata=cnt.to_numpy(), hovertemplate="%{y} · %{x}<br>Margin %{z:.1f}%<br>Orders %{customdata}<extra></extra>")
        fig.update_layout(title="Margin % by category and campaign")
        show(fig)
    pt = A.segment_table(df, ["product", "category"])
    fig = px.scatter(pt, x=pt["return_rate"] * 100, y=pt["margin"] * 100, size=pt["net"].clip(lower=0),
                     color="category", hover_name="product", size_max=40,
                     labels={"x": "Return rate %", "y": "Profit margin %"})
    fig.add_hline(y=K["margin"] * 100, line_dash="dash", line_color=COLORS["base"], annotation_text="Overall margin")
    fig.update_layout(title="Products: return rate vs margin (bubble size = net sales)",
                      xaxis_title="Return rate %", yaxis_title="Profit margin %")
    show(fig)
    st.caption("These are historical associations. A segment's low margin can reflect several overlapping factors "
               "(e.g. discount depth and category mix) and does not by itself prove what caused it.")

# ==========================================================================
# 3. Returns, delivery, customers
# ==========================================================================
with tabs[2]:
    rc = A.return_cost_breakdown(df)
    c = st.columns(4)
    c[0].metric("Returned orders", f"{rc['returned_orders']:,}", help="Count of returned orders.")
    c[1].metric("Profit on returned orders", fmt_inr(rc["cp_returned"]),
                help="Contribution profit of returned orders (revenue refunded, product written off, "
                     "delivery and handling paid).")
    c[2].metric("Product cost written off", fmt_inr(rc["lost_product_cost"]))
    c[3].metric("Return-handling cost", fmt_inr(rc["handling"]))
    c1, c2 = st.columns(2)
    with c1:
        if "return_reason" in df and rc["returned_orders"]:
            rr = (df[df["returned"]].groupby("return_reason").agg(returns=("cp", "size"), loss=("cp", "sum"))
                  .sort_values("loss", ascending=False).reset_index())
            fig = px.bar(rr, x=lakh(-rr["loss"]), y="return_reason", orientation="h", text=rr["returns"],
                         labels={"x": "Profit lost (₹ lakh)", "return_reason": "Reason"})
            fig.update_traces(marker_color=COLORS["neg"], texttemplate="%{text} returns")
            fig.update_layout(title="Profit lost on returned orders, by reason", xaxis_title="₹ lakh")
            show(fig)
        else:
            st.info("No return reasons available in this selection.")
    with c2:
        cr = A.segment_table(df, ["category", "disc_band"]).sort_values(["category", "disc_band"])
        cr["return_pct"] = cr["return_rate"] * 100
        fig = px.line(cr, x="disc_band", y="return_pct", color="category", markers=True,
                      labels={"return_pct": "Return rate %", "disc_band": "Discount band"})
        fig.update_layout(title="Return rate by discount band and category", yaxis_title="Return rate %")
        show(fig)
    if has_dlv:
        st.subheader("Delivery performance")
        dd = df.dropna(subset=["delay_h"]).copy()
        edges = [-np.inf, -5, 0, 5, 10, np.inf]
        labels = ["> 5 h early", "On time / ≤ 5 h early", "≤ 5 h late", "5–10 h late", "> 10 h late"]
        dd["delay_band"] = pd.cut(dd["delay_h"], edges, labels=labels, right=True).astype(str)
        dt = A.segment_table(dd, "delay_band")
        dt["delay_band"] = pd.Categorical(dt["delay_band"], labels, ordered=True)
        dt = dt.sort_values("delay_band")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            if "avg_rating" in dt:
                fig.add_bar(x=dt["delay_band"].astype(str), y=dt["avg_rating"], name="Avg rating",
                            marker_color=COLORS["scen"], text=dt["avg_rating"].round(2), textposition="outside")
            fig.add_scatter(x=dt["delay_band"].astype(str), y=dt["return_rate"] * 100, name="Return rate %",
                            yaxis="y2", mode="lines+markers", line=dict(color=COLORS["warn"]))
            fig.update_layout(title="Delivery timeliness vs rating and returns", yaxis=dict(title="Avg rating", range=[0, 5.5]),
                              yaxis2=dict(title="Return rate %", overlaying="y", side="right"))
            show(fig)
        with c2:
            ot = A.segment_table(df, "city").sort_values("late_rate")
            fig = px.bar(ot, x=ot["late_rate"] * 100, y="city", orientation="h",
                         labels={"x": "Late deliveries %", "city": "City"}, text=(ot["late_rate"] * 100).round(1))
            fig.update_traces(marker_color=COLORS["warn"])
            fig.update_layout(title="Late-delivery rate by city", xaxis_title="% of orders delivered late")
            show(fig)
        if "distance" in df and df["distance"].notna().any():
            ds = df.dropna(subset=["distance"]).copy()
            ds["dist_band"] = pd.qcut(ds["distance"], q=min(5, ds["distance"].nunique()), duplicates="drop").astype(str)
            dst = A.segment_table(ds, "dist_band")
            dst["_o"] = dst["dist_band"].str.extract(r"\(?(-?[\d.]+)").astype(float)
            dst = dst.sort_values("_o")
            fig = go.Figure()
            fig.add_bar(x=dst["dist_band"], y=dst["delivery"] / dst["orders"], name="Delivery cost per order (₹)",
                        marker_color=COLORS["base"])
            fig.add_scatter(x=dst["dist_band"], y=dst["late_rate"] * 100, name="Late %", yaxis="y2",
                            mode="lines+markers", line=dict(color=COLORS["warn"]))
            fig.update_layout(title="Delivery distance vs cost and lateness", xaxis_title="Distance band (km)",
                              yaxis_title="₹ per order", yaxis2=dict(title="Late %", overlaying="y", side="right"))
            show(fig)
    else:
        st.info("Delivery timing columns (Promised/Actual delivery hours) are not available, so delivery "
                "performance cannot be analysed.")
    if has_rt:
        st.caption(f"Ratings are available for {pct(K['rated_share'], 0)} of orders; averages exclude unrated orders.")

# ==========================================================================
# 4. Management insights
# ==========================================================================
with tabs[3]:
    st.subheader("Management Insights")
    st.caption("Generated automatically from the selected data. Findings describe historical associations, "
               "not proven causes.")
    icon = {"alert": "🔴", "warn": "🟠", "info": "🔵", "good": "🟢"}
    for ins in A.insights(df):
        with st.container(border=True):
            st.markdown(f"**{icon[ins['kind']]} {ins['title']}**  \n{ins['text']}")
    st.subheader("Where to intervene: biggest profit shortfalls")
    st.caption(f"Segments ranked by how much more profit they would have made at the overall margin "
               f"({pct(K['margin'])}) — i.e. Net sales × overall margin − actual profit. Segments with fewer than "
               f"{A.MIN_SEGMENT} orders are excluded.")
    hs_dims = st.radio("Segment by", ["Category × Campaign", "Product × Campaign", "Category × Channel",
                                      "Product × Discount band"], horizontal=True, key=wkey("hs"))
    dmap = {"Category × Campaign": ("category", "campaign"), "Product × Campaign": ("product", "campaign"),
            "Category × Channel": ("category", "channel"), "Product × Discount band": ("product", "disc_band")}
    hs = A.hotspots(df, dmap[hs_dims])
    if hs.empty:
        st.info("Not enough orders per segment in this selection.")
    else:
        d1, d2 = dmap[hs_dims]
        disp = hs[[d1, d2, "orders", "net", "cp", "margin", "avg_discount", "return_rate", "shortfall_vs_avg"]].copy()
        for c in ["net", "cp", "shortfall_vs_avg"]:
            disp[c] = lakh(disp[c])
        disp["margin"] *= 100
        disp["return_rate"] *= 100
        disp = disp.rename(columns={d1: DIM_LABELS.get(d1, d1), d2: DIM_LABELS.get(d2, d2), "net": "net sales",
                                    "cp": "contribution profit", "avg_discount": "avg discount %",
                                    "return_rate": "return rate", "shortfall_vs_avg": "shortfall vs avg margin"})
        st.dataframe(disp, hide_index=True,
                     column_config={**money_cols(["net sales", "contribution profit", "shortfall vs avg margin"]),
                                    **pct_cols(["margin", "avg discount %", "return rate"])})

# ==========================================================================
# 5. What-if
# ==========================================================================
eng = A.Engine(df, rate_table=state["rate_table"])
base_res = eng.evaluate(A.Scenario(elasticity=0))


def dv(name, default):
    """Pass a default only if the widget has no stored value (avoids Streamlit's double-default warning)."""
    return {} if wkey(name) in st.session_state else {"value": default}


def scenario_controls():
    st.markdown("##### Decision levers")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1 · Discount policy**")
        dmax_now = float(np.ceil(df["disc_pct"].max()))
        cap = st.slider("Maximum discount allowed (%)", min_value=0.0, max_value=max(dmax_now, 1.0), step=1.0,
                        **dv("cap", max(dmax_now, 1.0)), key=wkey("cap"), help="Orders discounted above the cap get the cap instead. "
                                               "Set to the maximum to leave discounts unchanged.")
        camps = sorted(df["campaign"].unique())
        cats = sorted(df["category"].unique())
        cap_camps = st.multiselect("Apply cap to campaigns", camps, default=camps, key=wkey("cap_camps"))
        cap_cats = st.multiselect("Apply cap to categories", cats, default=cats, key=wkey("cap_cats"))
    with c2:
        st.markdown("**2 · Returns**")
        rr = st.slider("Returns avoided (%)", min_value=0, max_value=60, step=1, **dv("rr", 0), key=wkey("rr"),
                       help="Share of returns prevented, e.g. by better size guides, product content or quality checks.")
        rr_cats = st.multiselect("…in categories", cats, default=cats, key=wkey("rr_cats"))
        salv = st.slider("Product cost recovered on returned items (%)", min_value=0, max_value=80, step=5,
                         **dv("salv", 0), key=wkey("salv"),
                         help="Historical data assumes returned stock is fully written off. Resale/refurbishment "
                              "could recover part of it.")
    with c3:
        st.markdown("**3 · Delivery**")
        lf = st.slider("Late deliveries made on time (%)", min_value=0, max_value=100, step=5, **dv("lf", 0),
                       key=wkey("lf"), disabled=not has_dlv,
                       help="Also avoids the same share of returns whose reason mentions late delivery.")
        dsv = st.slider("Delivery cost reduction (%)", min_value=0, max_value=40, step=1, **dv("dsv", 0),
                        key=wkey("dsv"))
        prog = st.number_input("Cost of implementing these changes (₹ lakh, for the period)", 0.0, 1e6, 0.0, 1.0,
                               key=wkey("prog"), help="One-off cost deducted from scenario profit.")
    with st.expander("⚙️ Assumptions (change these to test sensitivity)", expanded=True):
        a1, a2 = st.columns(2)
        el = a1.slider("Orders lost per 1 point of discount removed (%)", 0.0, 5.0, 1.5, 0.1, key=wkey("el"),
                       help="Assumed customer response. 1.5 means cutting an order's discount by 10 points "
                            "loses 15% of such orders. Not estimated from the data — please test different values.")
        link = a2.toggle("Return rates follow the historical pattern of the new discount band", value=False,
                         key=wkey("link"),
                         help="If on, an order moved to a lower discount band takes on that band's historical "
                              "return rate within its category. This treats a historical association as if it were "
                              "causal — use as an optimistic case.")
    return A.Scenario(disc_cap=cap if cap < dmax_now else 100.0,
                      disc_campaigns=None if set(cap_camps) == set(camps) else cap_camps,
                      disc_categories=None if set(cap_cats) == set(cats) else cap_cats,
                      elasticity=el, return_link=link, return_reduction=rr,
                      return_categories=None if set(rr_cats) == set(cats) else rr_cats,
                      late_fix=lf if has_dlv else 0, delivery_saving=dsv, salvage=salv,
                      programme_cost=prog * 1e5)


def compare_table(b, s):
    rows = [("Orders (expected)", b["orders"], s["orders"], "n"), ("Gross sales", b["gross"], s["gross"], "m"),
            ("Discounts", b["discount"], s["discount"], "m"), ("Net sales", b["net"], s["net"], "m"),
            ("Refunds on returns", b["refunds"], s["refunds"], "m"), ("Product cost", b["cogs"], s["cogs"], "m"),
            ("Recovered on returns", b["salvage"], s["salvage"], "m"), ("Delivery cost", b["delivery"], s["delivery"], "m"),
            ("Return handling", b["rh"], s["rh"], "m"), ("Programme cost", b["programme_cost"], s["programme_cost"], "m"),
            ("Contribution profit", b["cp"], s["cp"], "m"), ("Profit margin", b["margin"], s["margin"], "p"),
            ("Return rate", b["return_rate"], s["return_rate"], "p"),
            ("Average discount", b["discount_rate"], s["discount_rate"], "p")]
    if has_dlv:
        rows.append(("On-time delivery", b["on_time_rate"], s["on_time_rate"], "p"))
    if has_rt:
        rows.append(("Avg rating (indicative)", b["avg_rating"], s["avg_rating"], "r"))
    out = []
    for name, x, y, kind in rows:
        if kind == "m":
            out.append((name, fmt_inr(x), fmt_inr(y), fmt_inr(y - x) if abs(y - x) > 0.5 else "–"))
        elif kind == "p":
            out.append((name, pct(x), pct(y), f"{(y - x) * 100:+.1f} pts" if abs(y - x) > 5e-5 else "–"))
        elif kind == "r":
            out.append((name, f"{x:.2f}", f"{y:.2f}", f"{y - x:+.2f}" if abs(y - x) > 0.005 else "–"))
        else:
            out.append((name, f"{x:,.0f}", f"{y:,.0f}", f"{y - x:+,.0f}" if abs(y - x) > 0.5 else "–"))
    return pd.DataFrame(out, columns=["Measure", "Actual (historical)", "Scenario (estimate)", "Change"])


with tabs[4]:
    st.subheader("What-if scenarios")
    st.info("**Actual** = historical results for the selected orders. **Scenario** = a hypothetical estimate under the "
            "assumptions shown. Estimates are not guaranteed outcomes and historical associations are not proof of "
            "cause. Levers are applied together to each order, so overlaps are counted once (for example, a return "
            "avoided is only valued at the order's new price and only if the order is still placed).")
    sc = scenario_controls()
    st.session_state["_current_scenario"] = sc
    res = eng.evaluate(sc)
    if sc.is_baseline():
        st.caption("No levers changed: the scenario reproduces the actual results.")
    m = st.columns(4)
    m[0].metric("Contribution profit", fmt_inr(res["cp"]), f"{fmt_inr(res['cp'] - base_res['cp'])} vs actual")
    m[1].metric("Profit margin", pct(res["margin"]), f"{(res['margin'] - base_res['margin']) * 100:+.1f} pts")
    m[2].metric("Net sales", fmt_inr(res["net"]), f"{fmt_inr(res['net'] - base_res['net'])}")
    m[3].metric("Return rate", pct(res["return_rate"]), f"{(res['return_rate'] - base_res['return_rate']) * 100:+.1f} pts",
                delta_color="inverse")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(compare_table(base_res, res), hide_index=True, height=560)
    with c2:
        att = eng.attribution(sc)
        att = att[att["impact"].abs() > 0.5]
        if len(att):
            fig = go.Figure(go.Waterfall(
                x=["Actual"] + list(att["lever"]) + ["Scenario"],
                y=[lakh(base_res["cp"])] + list(lakh(att["impact"])) + [lakh(res["cp"])],
                measure=["absolute"] + ["relative"] * len(att) + ["total"],
                text=[fmt_inr(base_res["cp"])] + [fmt_inr(v) for v in att["impact"]] + [fmt_inr(res["cp"])],
                textposition="outside", decreasing={"marker": {"color": COLORS["neg"]}},
                increasing={"marker": {"color": COLORS["pos"]}}, totals={"marker": {"color": COLORS["scen"]}}))
            fig.update_layout(title="Profit change by lever (₹ lakh)", yaxis_title="₹ lakh", showlegend=False)
            show(fig)
            st.caption("Levers are added one at a time in the order shown; each bar is the extra profit given the "
                       "levers before it. The bars add up exactly to the total change, so nothing is double-counted.")
        else:
            st.info("Move a lever to see its estimated effect on profit.")

    st.markdown("##### Sensitivity: how much does the answer depend on one input?")
    s1, s2 = st.columns([1, 3])
    var = s1.selectbox("Vary", ["Orders lost per point of discount removed", "Maximum discount allowed",
                                "Returns avoided", "Delivery cost reduction", "Late deliveries made on time",
                                "Product cost recovered on returns"], key=wkey("sens"))
    dmax_now = float(np.ceil(df["disc_pct"].max()))
    grids = {"Orders lost per point of discount removed": ("elasticity", np.linspace(0, 5, 26), "% per point"),
             "Maximum discount allowed": ("disc_cap", np.arange(0, dmax_now + 1, 1.0), "%"),
             "Returns avoided": ("return_reduction", np.arange(0, 61, 2.0), "%"),
             "Delivery cost reduction": ("delivery_saving", np.arange(0, 41, 2.0), "%"),
             "Late deliveries made on time": ("late_fix", np.arange(0, 101, 5.0), "%"),
             "Product cost recovered on returns": ("salvage", np.arange(0, 81, 5.0), "%")}
    attr, grid, unit = grids[var]
    vals = [eng.evaluate(sc.copy(**{attr: 100.0 if (attr == "disc_cap" and v >= dmax_now) else float(v)}))
            for v in grid]
    sens = pd.DataFrame({"x": grid, "cp": [lakh(v["cp"]) for v in vals], "margin": [v["margin"] * 100 for v in vals]})
    fig = go.Figure()
    fig.add_scatter(x=sens["x"], y=sens["cp"], name="Scenario profit (₹ L)", mode="lines+markers",
                    line=dict(color=COLORS["scen"]))
    fig.add_scatter(x=sens["x"], y=sens["margin"], name="Margin %", yaxis="y2", mode="lines",
                    line=dict(color=COLORS["warn"], dash="dot"))
    fig.add_hline(y=lakh(base_res["cp"]), line_dash="dash", line_color=COLORS["base"], annotation_text="Actual profit")
    cur = getattr(sc, attr) if not (attr == "disc_cap" and sc.disc_cap >= 100) else dmax_now
    fig.add_vline(x=cur, line_color=COLORS["pos"], annotation_text="Current setting")
    fig.update_layout(title=f"Scenario profit as '{var}' varies (other inputs as set above)",
                      xaxis_title=f"{var} ({unit})", yaxis_title="₹ lakh",
                      yaxis2=dict(title="Margin %", overlaying="y", side="right"))
    with s2:
        show(fig)

# ==========================================================================
# 6. Goal seek
# ==========================================================================
with tabs[5]:
    st.subheader("Goal seek: what would it take to reach a target?")
    sc_cur = st.session_state.get("_current_scenario", A.Scenario())
    st.caption(f"Starting point: actual results for the selected orders — profit {fmt_inr(base_res['cp'])}, "
               f"margin {pct(base_res['margin'])}. The assumptions (orders lost per point of discount removed: "
               f"{sc_cur.elasticity:.1f}%, return link {'on' if sc_cur.return_link else 'off'}), lever scopes and "
               "programme cost are taken from the What-if tab.")
    g1, g2 = st.columns(2)
    ttype = g1.radio("Target", ["Profit margin (%)", "Contribution profit (₹ lakh)"], key=wkey("gs_type"))
    if ttype.startswith("Profit margin"):
        tval = g2.number_input("Target margin (%)", min_value=-100.0, max_value=99.0,
                               value=float(min(95.0, np.ceil(base_res["margin"] * 100 + 5))), step=0.5,
                               key=wkey("gs_m"))
        target_type, target = "margin", tval / 100
    else:
        tval = g2.number_input("Target contribution profit (₹ lakh)", min_value=-1e7, max_value=1e7,
                               value=float(np.clip(np.ceil(lakh(abs(base_res["cp"])) * 0.25 + lakh(base_res["cp"])), -1e7, 1e7)),
                               step=1.0, key=wkey("gs_p"))
        target_type, target = "profit", tval * 1e5
    st.markdown("**Levers the search may use, and their limits (the most you consider feasible):**")
    lv_cols = st.columns(5)
    dmax_now = float(np.ceil(df["disc_pct"].max()))
    use, limits = [], {}
    with lv_cols[0]:
        if st.checkbox("Discount cap", True, key=wkey("gs_u_cap")):
            use.append("disc_cap")
        limits["disc_cap"] = st.number_input("Lowest cap allowed (%)", 0.0, dmax_now, min(20.0, dmax_now), 1.0,
                                             key=wkey("gs_l_cap"))
    spec = [("return_reduction", "Return reduction", "Max returns avoided (%)", 30.0, 100.0),
            ("late_fix", "Late deliveries fixed", "Max late orders fixed (%)", 50.0, 100.0),
            ("delivery_saving", "Delivery cost saving", "Max delivery saving (%)", 10.0, 100.0),
            ("salvage", "Recovery on returns", "Max cost recovered (%)", 30.0, 100.0)]
    for i, (k, lab, lim_lab, dflt, mx) in enumerate(spec, start=1):
        with lv_cols[i]:
            disabled = k == "late_fix" and not has_dlv
            if st.checkbox(lab, not disabled, key=wkey(f"gs_u_{k}"), disabled=disabled):
                use.append(k)
            limits[k] = st.number_input(lim_lab, 0.0, mx, dflt, 1.0, key=wkey(f"gs_l_{k}"), disabled=disabled)
    gsc = sc_cur.copy(disc_cap=100.0, return_reduction=0.0, late_fix=0.0, delivery_saving=0.0, salvage=0.0)
    sig = (target_type, round(target, 6), tuple(use), tuple(sorted(limits.items())), repr(gsc), len(df),
           float(df["net"].sum()))
    run = st.button("🔍 Find a plan", type="primary", disabled=not use)
    if not use:
        st.warning("Select at least one lever for the search.")
    if run and use:
        with st.spinner("Searching combinations…"):
            st.session_state["gs_result"] = (sig, A.goal_seek(eng, gsc, target_type, target, use, limits), gsc)
    stored = st.session_state.get("gs_result")
    if stored and stored[0] != sig:
        st.info("Inputs have changed since the last search. Click **Find a plan** to update.")
    elif stored:
        _, gr, gsc = stored
        tv = (lambda r: pct(r["margin"])) if target_type == "margin" else (lambda r: fmt_inr(r["cp"]))
        if gr.status == "already_met":
            st.success(f"**Target already met.** {gr.message}")
        elif gr.status == "found":
            p = gr.plan
            st.success(f"**A feasible plan was found.** Estimated {('margin ' + tv(gr.plan_result)) if target_type == 'margin' else ('profit ' + tv(gr.plan_result))} "
                       f"vs target {pct(target) if target_type == 'margin' else fmt_inr(target)}.")
            parts = []
            if "disc_cap" in use:
                parts.append(f"cap discounts at **{p['disc_cap']:.0f}%**" if p["disc_cap"] < min(100, dmax_now)
                             else "keep current discounts")
            for k, lab, *_ in spec:
                if k in use:
                    parts.append(f"{lab.lower()}: **{p[k]:.1f}%**")
            st.markdown("**Most balanced plan** (lowest maximum effort across levers): " + "; ".join(parts) + ".")
            pr = gr.plan_result
            c = st.columns(4)
            c[0].metric("Contribution profit", fmt_inr(pr["cp"]), fmt_inr(pr["cp"] - base_res["cp"]))
            c[1].metric("Profit margin", pct(pr["margin"]), f"{(pr['margin'] - base_res['margin']) * 100:+.1f} pts")
            c[2].metric("Expected orders", f"{pr['orders']:,.0f}", f"{pr['orders'] - base_res['orders']:+,.0f}")
            c[3].metric("Net sales", fmt_inr(pr["net"]), fmt_inr(pr["net"] - base_res["net"]))
            with st.expander("Alternative plans that also meet the target"):
                alt = gr.alternatives.copy()
                show_cols = ["disc_cap"] + [k for k, *_ in spec if k in use] + ["cp", "margin", "orders", "intensity"]
                alt = alt[[c for c in show_cols if c in alt]]
                alt["cp"] = lakh(alt["cp"])
                alt["margin"] *= 100
                alt["intensity"] *= 100
                alt["disc_cap"] = np.where(alt["disc_cap"] >= min(100, dmax_now), np.nan, alt["disc_cap"])
                st.dataframe(alt.rename(columns={**{k: lab + " %" for k, lab, *_ in spec}, "disc_cap": "discount cap %",
                                                 "cp": "profit", "intensity": "max effort % of limit"}),
                             hide_index=True,
                             column_config={"profit": st.column_config.NumberColumn(format="₹%.2f L"),
                                            "margin": st.column_config.NumberColumn(format="%.1f%%"),
                                            "orders": st.column_config.NumberColumn(format="%.0f"),
                                            **pct_cols(["discount cap %", "max effort % of limit"] +
                                                       [lab + " %" for k, lab, *_ in spec])})
                st.caption("Blank discount cap = no cap. 'Max effort' is the largest lever setting as a share of its limit.")
            st.button("Load this plan into the What-if tab", on_click=load_plan, args=(p, dmax_now))
        elif gr.status == "proven_unattainable":
            st.error(f"**Target not achievable within these limits.** {gr.message}")
            best = gr.best_found
            st.markdown(f"Best result found: **{pct(best) if target_type == 'margin' else fmt_inr(best)}**. "
                        "Consider a lower target, wider limits or additional levers.")
        else:
            st.warning(f"**No plan found by the search.** {gr.message}")
            best = gr.best_found
            st.markdown(f"Best result found: **{pct(best) if target_type == 'margin' else fmt_inr(best)}**.")
    with st.expander("How the goal seek works"):
        st.markdown(
            "- The search tests discount caps in 1-point steps from today's highest discount down to your lowest "
            "allowed cap. For each cap it increases all other selected levers together, from zero towards their "
            "limits, and keeps the smallest increase that meets the target.\n"
            "- Among the plans that work, it recommends the **most balanced** one: the plan whose most-used lever is "
            "furthest from its limit.\n"
            "- **'Not achievable'** is only shown when it is proven. Even an optimistic bound falls short: one where "
            "every order gets its own best discount and every lever is at its limit.\n"
            "- **'No plan found'** means the search's uniform plans fell short, but the optimistic bound does not rule "
            "the target out. More targeted actions might work.\n"
            "- All results are estimates from the assumptions on the What-if tab, not guaranteed outcomes.")

# ==========================================================================
# 7. Action priorities
# ==========================================================================
with tabs[6]:
    st.subheader("Prioritising interventions")
    sc_cur = st.session_state.get("_current_scenario", A.Scenario())
    st.caption("Each lever is evaluated **on its own** at the setting chosen on the What-if tab, then all together. "
               "The difference between the sum of single-lever effects and the combined effect shows how much the "
               "levers overlap.")
    neutral = sc_cur.copy(disc_cap=100.0, return_reduction=0.0, late_fix=0.0, delivery_saving=0.0, salvage=0.0,
                          programme_cost=0.0)
    singles = [("Discount cap", dict(disc_cap=sc_cur.disc_cap), f"Cap {sc_cur.disc_cap:.0f}%" if sc_cur.disc_cap < 100 else "Not set",
                "Customer response to lower discounts is assumed, not measured. Test on one campaign or category first."),
               ("Fewer returns", dict(return_reduction=sc_cur.return_reduction), f"{sc_cur.return_reduction:.0f}% avoided",
                "Depends on fixing root causes (size/fit, product information, quality)."),
               ("On-time delivery", dict(late_fix=sc_cur.late_fix), f"{sc_cur.late_fix:.0f}% of late fixed",
                "Direct profit effect only via late-delivery returns; rating effect is indicative."),
               ("Delivery cost saving", dict(delivery_saving=sc_cur.delivery_saving), f"{sc_cur.delivery_saving:.0f}% cheaper",
                "Needs carrier renegotiation or route changes without hurting timeliness."),
               ("Recovery on returns", dict(salvage=sc_cur.salvage), f"{sc_cur.salvage:.0f}% of cost recovered",
                "Requires a resale/refurbish channel; historical data assumes zero recovery.")]
    rows = []
    for name, kw, setting, risk in singles:
        r = eng.evaluate(neutral.copy(**kw))
        rows.append({"Intervention": name, "Setting": setting, "uplift": r["cp"] - base_res["cp"],
                     "margin_change": (r["margin"] - base_res["margin"]) * 100,
                     "orders_change": r["orders"] - base_res["orders"], "Key risk / dependency": risk})
    pr = pd.DataFrame(rows).sort_values("uplift", ascending=False).reset_index(drop=True)
    comb = eng.evaluate(sc_cur.copy(programme_cost=0.0))
    if (pr["uplift"].abs() < 0.5).all():
        st.info("Set lever values on the **What-if scenarios** tab to compare interventions here.")
    else:
        fig = px.bar(pr, x=lakh(pr["uplift"]), y="Intervention", orientation="h",
                     text=[fmt_inr(v) for v in pr["uplift"]], labels={"x": "Estimated profit change (₹ lakh)"})
        fig.update_traces(marker_color=np.where(pr["uplift"] < 0, COLORS["neg"], COLORS["pos"]))
        fig.update_layout(title="Estimated profit change from each intervention alone", yaxis=dict(autorange="reversed"))
        show(fig)
        disp = pr.copy()
        disp["uplift"] = lakh(disp["uplift"])
        st.dataframe(disp.rename(columns={"uplift": "Est. profit change", "margin_change": "Margin change (pts)",
                                          "orders_change": "Expected order change"}), hide_index=True,
                     column_config={"Est. profit change": st.column_config.NumberColumn(format="₹%.2f L"),
                                    "Margin change (pts)": st.column_config.NumberColumn(format="%+.1f"),
                                    "Expected order change": st.column_config.NumberColumn(format="%+.0f")})
        s_sum, s_comb = pr["uplift"].sum(), comb["cp"] - base_res["cp"]
        c = st.columns(3)
        c[0].metric("Sum of single-lever effects", fmt_inr(s_sum))
        c[1].metric("Combined effect (all levers together)", fmt_inr(s_comb))
        c[2].metric("Overlap between levers", fmt_inr(s_sum - s_comb),
                    help="Positive = levers partly address the same profit (e.g. a return avoided on an order that "
                         "the discount cap would have lost anyway). The combined figure is the one to plan with.")
        if sc_cur.programme_cost:
            st.caption(f"Combined effect excludes the programme cost of {fmt_inr(sc_cur.programme_cost)} entered on the What-if tab.")
    st.markdown("##### Suggested priorities from the data")
    st.caption("Suggestions are ranked by the size of the profit problem in the selected data, not by certainty of "
               "the fix. Validate with small controlled tests before rolling out.")
    sugg = []
    bt = A.segment_table(df, "disc_band")
    deep = bt[bt["margin"] < 0]
    if len(deep):
        sugg.append((-deep["cp"].sum(), f"**Limit deep discounts.** Orders in the {', '.join(deep['disc_band'])} discount "
                     f"band(s) lost {fmt_inr(-deep['cp'].sum())}. Pilot a discount cap on the worst campaign/category "
                     "cells (see the *Where to intervene* table) and measure lost volume."))
    rcb = A.return_cost_breakdown(df)
    if rcb["returned_orders"]:
        cat_r = A.segment_table(df[df["returned"]], "category").sort_values("cp")
        worst = cat_r.iloc[0]
        sugg.append((-rcb["cp_returned"], f"**Reduce returns.** Returned orders cost {fmt_inr(-rcb['cp_returned'])}; "
                     f"'{worst['category']}' accounts for {fmt_inr(-worst['cp'])} of that. Target the main return reasons "
                     "and consider recovering value from returned stock."))
    camp_t = A.segment_table(df, "campaign", A.MIN_SEGMENT)
    neg_c = camp_t[camp_t["cp"] < 0]
    for _, r in neg_c.iterrows():
        sugg.append((-r["cp"], f"**Redesign campaign '{r['campaign']}'.** It lost {fmt_inr(-r['cp'])} at an average "
                     f"discount of {r['avg_discount']:.1f}% and a return rate of {pct(r['return_rate'])}."))
    if has_dlv:
        late_ret = df[(df["late"] == 1) & df["returned"]]
        if "return_reason" in df:
            late_ret = late_ret[late_ret["return_reason"].astype("string").str.contains(A.LATE_REASON_RE, na=False)]
        sugg.append((-late_ret["cp"].sum(), f"**Improve delivery reliability.** {pct(1 - K['on_time_rate'])} of orders "
                     f"were late; late-delivery returns cost {fmt_inr(-late_ret['cp'].sum())} and late orders are rated "
                     "lower — protecting repeat business."))
    for i, (_, txt) in enumerate(sorted(sugg, key=lambda x: -x[0]), start=1):
        st.markdown(f"{i}. {txt}")

# ==========================================================================
# 8. Definitions & data quality
# ==========================================================================
with tabs[7]:
    st.subheader("Financial measures")
    st.markdown(
        "| Measure | Calculation |\n|---|---|\n"
        "| Gross sales | Units × List price (as supplied in the file) |\n"
        "| Discounts | Gross sales − Net sales |\n"
        "| **Net sales (revenue)** | Sales after discounts, **before** returns |\n"
        "| Refunds on returns | Net sales of returned orders |\n"
        "| Retained revenue | Net sales − Refunds |\n"
        "| Product cost | Units × Unit cost, for **all** orders. Returned items are treated as written off, matching the supplied data |\n"
        "| Delivery cost | As supplied, for all orders (returned orders were still delivered) |\n"
        "| Return handling | As supplied (normally only on returned orders) |\n"
        "| **Contribution profit** | Retained revenue − Product cost − Delivery cost − Return handling |\n"
        "| **Profit margin** | Contribution profit ÷ **Net sales** |\n"
        "| Return rate | Returned orders ÷ Orders |\n"
        "| On-time delivery | Orders with Actual ≤ Promised delivery hours ÷ Orders with both values |\n"
        "| Average rating | Mean of rated orders only (unrated orders excluded) |\n")
    st.caption("Discounts are already netted off in Net sales and refunds only remove revenue, so no item is "
               "counted twice. Fixed overheads such as marketing, salaries and platform fees are not in the data, "
               "so contribution profit is before those costs.")
    b = A.profit_bridge(K_all)
    chk = K_all["gross"] - K_all["discount"] - K_all["refunds"] - K_all["cogs"] - K_all["delivery"] - K_all["rh"]
    st.markdown(f"**Reconciliation (all usable orders):** Gross {fmt_inr(K_all['gross'])} − Discounts {fmt_inr(K_all['discount'])} "
                f"− Refunds {fmt_inr(K_all['refunds'])} − Product cost {fmt_inr(K_all['cogs'])} − Delivery {fmt_inr(K_all['delivery'])} "
                f"− Return handling {fmt_inr(K_all['rh'])} = **{fmt_inr(chk)}**, which equals contribution profit "
                f"{fmt_inr(K_all['cp'])} (difference ₹{abs(chk - K_all['cp']):,.2f}).")
    if "reconciliation" in rep:
        rc_ = rep["reconciliation"]
        ok = rc_["rows_matching"] == rc_["rows_checked"]
        (st.success if ok else st.warning)(
            f"The file's own Contribution_Profit_INR column matches this formula on {rc_['rows_matching']:,} of "
            f"{rc_['rows_checked']:,} orders (largest difference ₹{rc_['max_abs_diff']:,.2f}). "
            + ("" if ok else "Where they differ, the app uses its own recalculated figure for consistency."))
    st.subheader("Scenario model assumptions")
    st.markdown(
        "- Each order is re-valued individually and the results are added up. The levers act together on the same "
        "order, so their effects are counted once.\n"
        "- **Discount cap:** an order above the cap is re-priced at the cap. The same order then has a chance of "
        "being lost, equal to *orders lost per point* × *points removed*. A lost order earns no revenue and "
        "incurs no costs.\n"
        "- **Returns avoided:** the chosen share of returns in the selected categories does not happen. Those "
        "orders keep their revenue and avoid handling costs. Their product cost is still paid.\n"
        "- **Late deliveries made on time:** the same share of returns whose reason mentions late delivery is "
        "avoided. The rating effect uses the average rating gap between on-time and late orders. It is an "
        "association, so treat it as indicative.\n"
        "- **Product cost recovered:** a share of the product cost of returned items is recovered.\n"
        "- **Return-rate link (optional):** an order moved to a lower discount band takes on that band's "
        "historical return rate within its category. This is optimistic because it treats an association as a "
        "cause.\n"
        "- Volumes, prices, product costs and the product mix are otherwise unchanged. Fixed costs are not modelled.")
    st.subheader("Data quality report")
    c = st.columns(3)
    c[0].metric("Rows in file", f"{rep['rows_in']:,}")
    c[1].metric("Usable rows", f"{rep['rows_out']:,}")
    c[2].metric("Rows excluded", f"{rep['rows_in'] - rep['rows_out']:,}")
    if rep["dropped"]:
        st.markdown("**Excluded rows:** " + "; ".join(f"{k}: {v:,}" for k, v in rep["dropped"].items()))
    for f in rep["fixes"]:
        st.markdown(f"- 🔧 {f}")
    for i in rep["issues"]:
        st.markdown(f"- ℹ️ {i}")
    if rep["optional_missing"]:
        st.markdown("- Optional columns not found (related analysis hidden): " + ", ".join(rep["optional_missing"]))
    if not (rep["dropped"] or rep["fixes"] or rep["issues"]):
        st.markdown("- No data-quality issues detected.")
    st.caption("The original file is never modified. Cleaning happens in memory for this session only.")
