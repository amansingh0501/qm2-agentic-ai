"""Analytics engine for the profitability decision-support app.

Everything here is pure pandas/NumPy: no Streamlit, no disk I/O, no network.
All results are computed from the DataFrame passed in, so nothing about a
particular dataset (cities, products, campaigns, dates, row counts) is
hard-coded.

Financial logic (per order)
---------------------------
Gross sales        = Units x List price                (as supplied)
Discount           = Gross sales - Net sales
Net sales          = revenue invoiced after discount, before returns
Refund             = Net sales if the order was returned, else 0
Retained revenue   = Net sales - Refund
Product cost       = Units x Unit cost  (fully lost on a return: no restocking
                     value is assumed in the historical data)
Contribution profit = Retained revenue - Product cost - Delivery cost
                      - Return-handling cost
Profit margin      = Contribution profit / Net sales
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------
# internal name -> (expected CSV column, description)
REQUIRED = {
    "date": ("Order_Date", "Order date"),
    "city": ("City", "City"),
    "category": ("Category", "Product category"),
    "product": ("Product", "Product name"),
    "channel": ("Sales_Channel", "Sales channel"),
    "campaign": ("Campaign", "Marketing campaign ('No Campaign' if none)"),
    "units": ("Units", "Units in the order"),
    "gross": ("Gross_Sales_INR", "Units x list price, INR"),
    "net": ("Net_Sales_INR", "Sales after discount, INR"),
    "unit_cost": ("Unit_Cost_INR", "Product cost per unit, INR"),
    "delivery_cost": ("Delivery_Cost_INR", "Delivery cost of the order, INR"),
    "rh_cost": ("Return_Handling_Cost_INR", "Cost of processing a return, INR"),
    "returned": ("Returned", "Yes/No"),
}
OPTIONAL = {
    "order_id": ("Order_ID", "Order identifier"),
    "hour": ("Order_Hour", "Hour of day (0-23)"),
    "list_price": ("List_Price_INR", "List price per unit, INR"),
    "disc_pct": ("Discount_Pct", "Discount, % of gross"),
    "distance": ("Delivery_Distance_km", "Delivery distance, km"),
    "promised_h": ("Promised_Delivery_Hours", "Promised delivery time, hours"),
    "actual_h": ("Actual_Delivery_Hours", "Actual delivery time, hours"),
    "return_reason": ("Return_Reason", "Reason for return"),
    "rating": ("Customer_Rating", "Customer rating 1-5"),
    "cp_supplied": ("Contribution_Profit_INR", "Contribution profit, INR"),
}
DIMENSIONS = {
    "category": "Category",
    "product": "Product",
    "campaign": "Campaign",
    "channel": "Sales channel",
    "city": "City",
}
# Common alternative spellings of Indian city names. Applied only to values
# that are actually present; can be switched off in the app.
CITY_ALIASES = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "calcutta": "Kolkata", "madras": "Chennai",
    "gurgaon": "Gurugram", "poona": "Pune", "baroda": "Vadodara",
    "trivandrum": "Thiruvananthapuram", "mysore": "Mysuru",
}
YES = {"yes", "y", "true", "t", "1", "returned"}
NO = {"no", "n", "false", "f", "0", "not returned", ""}
DISCOUNT_BANDS = [0, 10, 20, 30, 40, 50, 101]
MAX_UPLOAD_MB = 50
MIN_SEGMENT = 30  # minimum orders for a segment to be used in insights


class DataError(Exception):
    """Raised when an uploaded file cannot be used; message is user-facing."""


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# --------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse uploaded bytes into a raw DataFrame (in memory only)."""
    if data is None or len(data) == 0:
        raise DataError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise DataError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    if b"\x00" in data[:4096]:
        raise DataError("This does not look like a text CSV file (binary content found). "
                        "Please upload a comma-separated .csv file.")
    last_err, first_err = None, "unknown format"
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError as e:  # try next encoding
            last_err = e
    else:  # pragma: no cover - latin-1 always decodes
        raise DataError(f"Could not read the file's text encoding ({last_err}).")
    df = None
    for sep in (",", ";", "\t"):  # comma first; semicolon/tab exports are also accepted
        try:
            cand = pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)
        except pd.errors.EmptyDataError:
            raise DataError("The file has no data.")
        except (pd.errors.ParserError, csv_error()) as e:
            if sep == ",":
                first_err = str(e).splitlines()[0]
            continue
        if cand.shape[1] >= 2:
            df = cand
            break
        df = cand if df is None else df
    if df is None:
        raise DataError(f"The file could not be parsed as CSV: {first_err}")
    if df.shape[1] < 2:
        raise DataError("Only one column was found. Please upload a comma-separated CSV file.")
    if len(df) == 0:
        raise DataError("The file has column headers but no data rows.")
    return df


def csv_error():
    import csv
    return csv.Error


def map_columns(raw: pd.DataFrame) -> tuple[dict, list[str]]:
    """Match CSV headers to the schema (case/space/underscore-insensitive)."""
    lookup = {}
    for col in raw.columns:
        lookup.setdefault(_norm(col), col)
    mapping, missing = {}, []
    for key, (expected, desc) in {**REQUIRED, **OPTIONAL}.items():
        col = lookup.get(_norm(expected))
        if col is not None:
            mapping[key] = col
        elif key in REQUIRED:
            missing.append(f"{expected} ({desc})")
    return mapping, missing


def _to_bool_returned(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip().str.lower().fillna("")
    out = pd.Series(np.nan, index=s.index, dtype="float")
    out[t.isin(YES)] = 1.0
    out[t.isin(NO)] = 0.0
    return out


def clean(raw: pd.DataFrame, merge_city_aliases: bool = True) -> tuple[pd.DataFrame, dict]:
    """Validate and clean an uploaded dataset.

    Returns the cleaned frame (internal column names) and a data-quality report.
    Raises DataError with a user-facing message if the file is unusable.
    """
    mapping, missing = map_columns(raw)
    if missing:
        raise DataError("The file is missing required column(s): " + "; ".join(missing)
                        + ". Column names are matched ignoring case, spaces and underscores.")
    rep = {"rows_in": int(len(raw)), "issues": [], "dropped": {}, "fixes": [],
           "optional_missing": [OPTIONAL[k][0] for k in OPTIONAL if k not in mapping]}
    df = pd.DataFrame({k: raw[c] for k, c in mapping.items()})

    # --- text dimensions
    for k in ["city", "category", "product", "channel", "campaign"]:
        s = df[k].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        s = s.replace("", pd.NA)
        n_na = int(s.isna().sum())
        if n_na:
            rep["fixes"].append(f"{n_na:,} blank '{mapping[k]}' values labelled 'Unknown'.")
        df[k] = s.fillna("Unknown")
        # unify case variants of the same label (e.g. 'app' vs 'App')
        canon = df[k].groupby(df[k].str.lower()).agg(lambda x: x.value_counts().index[0])
        before = df[k].nunique()
        df[k] = df[k].str.lower().map(canon)
        if df[k].nunique() < before:
            rep["fixes"].append(f"'{mapping[k]}': merged labels differing only in letter case.")
    if merge_city_aliases:
        low = df["city"].str.lower()
        present = sorted({c for c in low.unique() if c in CITY_ALIASES and CITY_ALIASES[c] != c.title()})
        if present:
            counts = {c: int((low == c).sum()) for c in present}
            df["city"] = np.where(low.isin(present), low.map(CITY_ALIASES), df["city"])
            rep["fixes"].append("City name variants merged: " + ", ".join(
                f"'{c.title()}' → '{CITY_ALIASES[c]}' ({n:,} orders)" for c, n in counts.items()))

    # --- dates
    d = pd.to_datetime(df["date"], errors="coerce", format="mixed", dayfirst=False)
    df["date"] = d.dt.normalize()

    # --- numerics
    num_keys = ["units", "gross", "net", "unit_cost", "delivery_cost", "rh_cost",
                "hour", "list_price", "disc_pct", "distance", "promised_h", "actual_h",
                "rating", "cp_supplied"]
    for k in num_keys:
        if k in df:
            df[k] = pd.to_numeric(df[k].astype("string").str.replace(",", "").str.strip(),
                                  errors="coerce")
    df["returned"] = _to_bool_returned(df["returned"])

    # --- drop unusable rows (essential fields missing or invalid)
    essential = ["date", "units", "gross", "net", "unit_cost", "delivery_cost", "returned"]
    bad = pd.Series(False, index=df.index)
    for k in essential:
        m = df[k].isna() & ~bad
        if m.any():
            rep["dropped"][f"missing/invalid {mapping[k]}"] = int(m.sum())
        bad |= df[k].isna()
    # return handling cost blank on a non-returned order means zero
    m = df["rh_cost"].isna() & (df["returned"] == 0)
    if m.any():
        rep["fixes"].append(f"{int(m.sum()):,} blank return-handling costs on non-returned orders set to 0.")
        df.loc[m, "rh_cost"] = 0.0
    m = df["rh_cost"].isna() & ~bad
    if m.any():
        rep["dropped"][f"missing {mapping['rh_cost']} on returned orders"] = int(m.sum())
    bad |= df["rh_cost"].isna()
    neg = (df[["units", "gross", "net", "unit_cost", "delivery_cost", "rh_cost"]] < 0).any(axis=1) & ~bad
    if neg.any():
        rep["dropped"]["negative quantity/amount"] = int(neg.sum())
    bad |= neg
    zero_units = (df["units"] <= 0) & ~bad
    if zero_units.any():
        rep["dropped"]["zero units"] = int(zero_units.sum())
    bad |= zero_units
    over = (df["net"] > df["gross"] * 1.001 + 1) & ~bad
    if over.any():
        rep["dropped"]["net sales above gross sales"] = int(over.sum())
    bad |= over
    df = df[~bad].copy()

    # --- duplicates
    dup_rows = df.duplicated()
    if dup_rows.any():
        rep["dropped"]["exact duplicate rows"] = int(dup_rows.sum())
        df = df[~dup_rows]
    if "order_id" in df:
        dup_id = df["order_id"].duplicated(keep="first")
        if dup_id.any():
            rep["dropped"]["repeated Order_ID (first kept)"] = int(dup_id.sum())
            df = df[~dup_id]
    if len(df) == 0:
        raise DataError("No usable rows remain after validation. Check that numeric columns contain "
                        "numbers, dates are valid and 'Returned' contains Yes/No values.")

    df["returned"] = df["returned"].astype(bool)
    # --- discount %: authoritative amount is Gross - Net
    implied = np.where(df["gross"] > 0, (1 - df["net"] / df["gross"]) * 100, 0.0)
    if "disc_pct" in df:
        dp = df["disc_pct"]
        if dp.notna().any() and dp.max() <= 1.0 and implied.max() > 1.5:
            dp = dp * 100
            rep["fixes"].append("Discount_Pct looked like fractions (0-1); converted to percent.")
        mism = (dp - implied).abs() > 1.0
        if mism.any():
            rep["issues"].append(f"{int(mism.sum()):,} orders where Discount_Pct differs from "
                                 "(Gross − Net)/Gross by more than 1 point; the sales amounts were used.")
    df["disc_pct"] = np.clip(implied, 0, 100)

    # --- optional fields
    if "rating" in df:
        out = (df["rating"] < 1) | (df["rating"] > 5)
        if out.any():
            rep["fixes"].append(f"{int(out.sum()):,} ratings outside 1–5 treated as missing.")
            df.loc[out, "rating"] = np.nan
        nr = int(df["rating"].isna().sum())
        if nr:
            rep["issues"].append(f"{nr:,} orders ({nr / len(df):.0%}) have no customer rating; "
                                 "averages use rated orders only.")
    if "return_reason" in df:
        rr = df["return_reason"].astype("string").str.strip().replace("", pd.NA)
        df["return_reason"] = rr.where(df["returned"], pd.NA)
        df.loc[df["returned"] & df["return_reason"].isna(), "return_reason"] = "Not stated"
    if "list_price" in df:
        mism = (df["gross"] - df["units"] * df["list_price"]).abs() > 1
        if mism.any():
            rep["issues"].append(f"{int(mism.sum()):,} orders where Gross sales ≠ Units × List price; "
                                 "Gross sales was used as supplied.")
    if "promised_h" in df and "actual_h" in df:
        for k in ("promised_h", "actual_h"):
            neg = df[k] < 0
            if neg.any():
                df.loc[neg, k] = np.nan
                rep["fixes"].append(f"{int(neg.sum()):,} negative {mapping[k]} values treated as missing.")
    rh_nonret = (df["rh_cost"] > 0) & ~df["returned"]
    if rh_nonret.any():
        rep["issues"].append(f"{int(rh_nonret.sum()):,} non-returned orders carry a return-handling "
                             "cost; it is kept as a cost.")

    df = add_derived(df)

    # --- reconcile to the supplied profit column, if any
    if "cp_supplied" in df:
        diff = (df["cp"] - df["cp_supplied"]).abs()
        ok = diff <= 0.05
        rep["reconciliation"] = {
            "rows_checked": int(df["cp_supplied"].notna().sum()),
            "rows_matching": int((ok & df["cp_supplied"].notna()).sum()),
            "max_abs_diff": float(diff.max()) if diff.notna().any() else 0.0,
            "total_supplied": float(df["cp_supplied"].sum()),
            "total_recomputed": float(df["cp"].sum()),
        }
    rep["rows_out"] = int(len(df))
    rep["date_min"], rep["date_max"] = df["date"].min(), df["date"].max()
    return df.reset_index(drop=True), rep


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    r = df["returned"].to_numpy()
    df["discount_amt"] = df["gross"] - df["net"]
    df["cogs"] = df["units"] * df["unit_cost"]
    df["refund"] = np.where(r, df["net"], 0.0)
    df["retained_rev"] = df["net"] - df["refund"]
    df["cp"] = df["retained_rev"] - df["cogs"] - df["delivery_cost"] - df["rh_cost"]
    df["disc_band"] = band_labels(df["disc_pct"])
    if "promised_h" in df and "actual_h" in df:
        df["delay_h"] = df["actual_h"] - df["promised_h"]
        df["late"] = np.where(df["delay_h"].isna(), np.nan, (df["delay_h"] > 0).astype(float))
    return df


def band_labels(pct: pd.Series) -> pd.Series:
    edges = DISCOUNT_BANDS
    labels = [f"{edges[i]}–{min(edges[i + 1], 100)}%" for i in range(len(edges) - 1)]
    return pd.cut(pct, edges, right=False, labels=labels).astype("string")


def band_index(pct: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(DISCOUNT_BANDS, pct, side="right") - 1, 0, len(DISCOUNT_BANDS) - 2)


# --------------------------------------------------------------------------
# Descriptive metrics
# --------------------------------------------------------------------------
def has_delivery(df) -> bool:
    return "late" in df and df["late"].notna().any()


def has_rating(df) -> bool:
    return "rating" in df and df["rating"].notna().any()


def kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    s = lambda c: float(df[c].sum()) if n else 0.0
    k = {"orders": n, "units": s("units"), "gross": s("gross"), "discount": s("discount_amt"),
         "net": s("net"), "refunds": s("refund"), "retained": s("retained_rev"), "cogs": s("cogs"),
         "delivery": s("delivery_cost"), "rh": s("rh_cost"), "cp": s("cp")}
    k["margin"] = k["cp"] / k["net"] if k["net"] else np.nan
    k["discount_rate"] = k["discount"] / k["gross"] if k["gross"] else np.nan
    k["return_rate"] = float(df["returned"].mean()) if n else np.nan
    k["return_value_rate"] = k["refunds"] / k["net"] if k["net"] else np.nan
    k["aov"] = k["net"] / n if n else np.nan
    k["cp_per_order"] = k["cp"] / n if n else np.nan
    k["loss_order_share"] = float((df["cp"] < 0).mean()) if n else np.nan
    k["on_time_rate"] = float(1 - df["late"].mean()) if has_delivery(df) else np.nan
    k["avg_delay_h"] = float(df.loc[df["late"] == 1, "delay_h"].mean()) if has_delivery(df) else np.nan
    k["avg_rating"] = float(df["rating"].mean()) if has_rating(df) else np.nan
    k["rated_share"] = float(df["rating"].notna().mean()) if "rating" in df and n else np.nan
    return k


def segment_table(df: pd.DataFrame, by, min_orders: int = 1) -> pd.DataFrame:
    by = [by] if isinstance(by, str) else list(by)
    g = df.groupby(by, observed=True, dropna=False)
    t = g.agg(orders=("cp", "size"), gross=("gross", "sum"), discount=("discount_amt", "sum"),
              net=("net", "sum"), refunds=("refund", "sum"), cogs=("cogs", "sum"),
              delivery=("delivery_cost", "sum"), rh=("rh_cost", "sum"), cp=("cp", "sum"),
              return_rate=("returned", "mean"), avg_discount=("disc_pct", "mean"))
    if has_delivery(df):
        t["late_rate"] = g["late"].mean()
    if has_rating(df):
        t["avg_rating"] = g["rating"].mean()
    t["margin"] = t["cp"] / t["net"].where(t["net"] != 0)
    tot_net = df["net"].sum()
    t["share_net"] = t["net"] / tot_net if tot_net else np.nan
    t["cp_per_order"] = t["cp"] / t["orders"]
    t = t[t["orders"] >= min_orders]
    return t.reset_index()


def profit_bridge(k: dict) -> pd.DataFrame:
    """Gross sales to contribution profit; every step reconciles."""
    rows = [("Gross sales", k["gross"], "absolute"), ("Discounts", -k["discount"], "relative"),
            ("Net sales", k["net"], "total"), ("Refunds on returns", -k["refunds"], "relative"),
            ("Product cost", -k["cogs"], "relative"), ("Delivery cost", -k["delivery"], "relative"),
            ("Return handling", -k["rh"], "relative"), ("Contribution profit", k["cp"], "total")]
    return pd.DataFrame(rows, columns=["step", "value", "measure"])


def return_cost_breakdown(df: pd.DataFrame) -> dict:
    r = df[df["returned"]]
    nr = df[~df["returned"]]
    return {"returned_orders": len(r), "cp_returned": float(r["cp"].sum()),
            "cp_kept": float(nr["cp"].sum()), "lost_product_cost": float(r["cogs"].sum()),
            "lost_delivery": float(r["delivery_cost"].sum()), "handling": float(r["rh_cost"].sum()),
            "refunded": float(r["net"].sum())}


# --------------------------------------------------------------------------
# Management insights (computed, never hard-coded)
# --------------------------------------------------------------------------
def fmt_inr(x: float, dp: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    sign = "−" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:,.{dp}f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:,.{dp}f} L"
    return f"{sign}₹{a:,.0f}"


def pct(x: float, dp: int = 1) -> str:
    return "–" if x is None or np.isnan(x) else f"{x * 100:.{dp}f}%"


def insights(df: pd.DataFrame) -> list[dict]:
    """Return a ranked list of findings: {title, text, kind}. kind in {'alert','warn','info','good'}."""
    out = []
    if len(df) == 0:
        return out
    k = kpis(df)
    mn = max(MIN_SEGMENT, int(0.005 * len(df)))
    per100 = lambda v: v / k["gross"] * 100 if k["gross"] else np.nan
    out.append({"kind": "info", "title": "Where each ₹100 of gross sales goes",
                "text": (f"Of every ₹100 of gross sales: ₹{per100(k['discount']):.1f} is given away in discounts, "
                         f"₹{per100(k['refunds']):.1f} is refunded on returns, ₹{per100(k['cogs']):.1f} is product cost, "
                         f"₹{per100(k['delivery'] + k['rh']):.1f} is delivery and return handling, leaving "
                         f"₹{per100(k['cp']):.1f} of contribution profit (margin {pct(k['margin'])} of net sales).")})

    # Discount depth
    b = segment_table(df, "disc_band", mn).sort_values("disc_band")
    if len(b) >= 2:
        neg = b[b["cp"] < 0]
        best, worst = b.loc[b["margin"].idxmax()], b.loc[b["margin"].idxmin()]
        txt = (f"Margin falls from {pct(best['margin'])} for orders discounted {best['disc_band']} to "
               f"{pct(worst['margin'])} for orders discounted {worst['disc_band']}.")
        if len(neg):
            txt += (f" Orders in the {', '.join(neg['disc_band'])} band(s) — {neg['orders'].sum() / len(df):.0%} of orders — "
                    f"lost {fmt_inr(-neg['cp'].sum())} in total.")
        if best["margin"] - worst["margin"] > 0.05:
            out.append({"kind": "alert" if len(neg) else "warn", "title": "Discount depth is strongly associated with low profit",
                        "text": txt})

    # Campaigns
    c = segment_table(df, "campaign", mn)
    if len(c) >= 2:
        w, bst = c.loc[c["margin"].idxmin()], c.loc[c["margin"].idxmax()]
        if bst["margin"] - w["margin"] > 0.05:
            out.append({"kind": "alert" if w["cp"] < 0 else "warn",
                        "title": f"Campaign '{w['campaign']}' is the weakest for profit",
                        "text": (f"'{w['campaign']}' delivered {pct(w['share_net'], 0)} of net sales at a {pct(w['margin'])} margin "
                                 f"(average discount {w['avg_discount']:.1f}%, return rate {pct(w['return_rate'])}), versus "
                                 f"{pct(bst['margin'])} for '{bst['campaign']}' (average discount {bst['avg_discount']:.1f}%). "
                                 f"Its contribution profit was {fmt_inr(w['cp'])}.")})

    # Returns
    rc = return_cost_breakdown(df)
    if rc["returned_orders"]:
        gross_profit_kept = rc["cp_kept"]
        txt = (f"{pct(k['return_rate'])} of orders were returned. Returned orders produced {fmt_inr(rc['cp_returned'])} of "
               f"contribution profit (product written off {fmt_inr(rc['lost_product_cost'])}, plus delivery and handling), "
               f"erasing {pct(-rc['cp_returned'] / gross_profit_kept, 0) if gross_profit_kept > 0 else 'more than all'} "
               f"of the profit earned on kept orders.")
        if "return_reason" in df:
            rr = df[df["returned"]].groupby("return_reason")["cp"].agg(["size", "sum"]).sort_values("sum")
            if len(rr):
                txt += f" Largest loss by reason: '{rr.index[0]}' ({int(rr['size'].iloc[0]):,} returns, {fmt_inr(rr['sum'].iloc[0])})."
        out.append({"kind": "alert" if -rc["cp_returned"] > 0.25 * max(k["cp"], 1) else "warn",
                    "title": "Returns are a major profit leak", "text": txt})
        cat = segment_table(df, "category", mn)
        if len(cat) >= 2:
            hi = cat.loc[cat["return_rate"].idxmax()]
            rest = df[df["category"] != hi["category"]]["returned"].mean()
            if hi["return_rate"] > 1.4 * rest:
                out.append({"kind": "warn", "title": f"'{hi['category']}' has an unusually high return rate",
                            "text": f"{pct(hi['return_rate'])} of '{hi['category']}' orders were returned versus "
                                    f"{pct(rest)} for other categories; its margin was {pct(hi['margin'])}."})

    # Interaction: deep discount x returns within category
    ct = segment_table(df, ["category", "disc_band"], mn)
    best_gap = None
    for cname, g in ct.groupby("category"):
        if len(g) >= 2:
            g = g.sort_values("disc_band")
            lo, hi = g.iloc[0], g.iloc[-1]
            if lo["return_rate"] > 0 and hi["return_rate"] / lo["return_rate"] >= 1.5:
                gap = hi["return_rate"] - lo["return_rate"]
                if best_gap is None or gap > best_gap[0]:
                    best_gap = (gap, cname, lo, hi)
    if best_gap:
        _, cname, lo, hi = best_gap
        out.append({"kind": "alert", "title": f"Deep discounts and returns compound in '{cname}'",
                    "text": (f"In '{cname}', the return rate rises from {pct(lo['return_rate'])} at {lo['disc_band']} discount "
                             f"to {pct(hi['return_rate'])} at {hi['disc_band']} (margin {pct(hi['margin'])}). Heavy discounts here "
                             "appear to attract purchases that are later sent back — an association, not proof of cause.")})

    # Products
    p = segment_table(df, "product", mn)
    if len(p) >= 3:
        p = p.sort_values("margin")
        low = p.head(3)
        top = p.tail(3).iloc[::-1]
        out.append({"kind": "warn" if (low["cp"] < 0).any() else "info", "title": "Product profitability varies widely",
                    "text": ("Lowest margins: " + ", ".join(f"{r['product']} ({pct(r['margin'])})" for _, r in low.iterrows())
                             + ". Highest: " + ", ".join(f"{r['product']} ({pct(r['margin'])})" for _, r in top.iterrows())
                             + f". The bottom three account for {pct(low['net'].sum() / k['net'], 0)} of net sales.")})

    # Delivery & satisfaction
    if has_delivery(df):
        late = df[df["late"] == 1]
        ontime = df[df["late"] == 0]
        txt = f"{pct(k['on_time_rate'])} of orders arrived on or before the promised time."
        kind = "info"
        if has_rating(df) and late["rating"].notna().sum() >= mn and ontime["rating"].notna().sum() >= mn:
            gap = ontime["rating"].mean() - late["rating"].mean()
            txt += f" Late orders were rated {late['rating'].mean():.2f} versus {ontime['rating'].mean():.2f} for on-time orders."
            if gap > 0.2:
                kind = "warn"
        if len(late) >= mn and len(ontime) >= mn:
            txt += (f" Return rate: {pct(late['returned'].mean())} when late vs {pct(ontime['returned'].mean())} when on time; "
                    f"margin {pct(late['cp'].sum() / late['net'].sum())} vs {pct(ontime['cp'].sum() / ontime['net'].sum())}.")
        out.append({"kind": kind, "title": "Delivery performance and customer satisfaction", "text": txt})

    # Channels & cities
    for dim, label in [("channel", "Sales channel"), ("city", "City")]:
        t = segment_table(df, dim, mn)
        if len(t) >= 2:
            w, bst = t.loc[t["margin"].idxmin()], t.loc[t["margin"].idxmax()]
            spread = bst["margin"] - w["margin"]
            out.append({"kind": "warn" if spread > 0.05 else "info",
                        "title": f"{label} differences are {'material' if spread > 0.05 else 'modest'}",
                        "text": f"Margins range from {pct(w['margin'])} ({w[dim]}) to {pct(bst['margin'])} ({bst[dim]})."
                                + ("" if spread > 0.05 else f" {label} is therefore not a primary driver.")})

    out.append({"kind": "info", "title": "Loss-making orders",
                "text": f"{pct(k['loss_order_share'])} of orders had negative contribution profit, totalling "
                        f"{fmt_inr(df.loc[df['cp'] < 0, 'cp'].sum())}."})
    rank = {"alert": 0, "warn": 1, "info": 2, "good": 3}
    return sorted(out, key=lambda x: rank[x["kind"]])


def hotspots(df: pd.DataFrame, dims=("category", "campaign"), min_orders: int = MIN_SEGMENT, top: int = 10) -> pd.DataFrame:
    """Segments ranked by profit shortfall versus the overall margin."""
    t = segment_table(df, list(dims), min_orders)
    if t.empty:
        return t
    m = df["cp"].sum() / df["net"].sum() if df["net"].sum() else 0
    t["shortfall_vs_avg"] = t["net"] * m - t["cp"]
    return t.sort_values("shortfall_vs_avg", ascending=False).head(top)


# --------------------------------------------------------------------------
# What-if scenario engine
# --------------------------------------------------------------------------
@dataclass
class Scenario:
    disc_cap: float = 100.0            # maximum discount % allowed (100 = no cap)
    disc_campaigns: list | None = None  # campaigns the cap applies to (None = all)
    disc_categories: list | None = None
    elasticity: float = 1.5            # % of affected orders lost per 1 pp of discount removed
    return_link: bool = False          # move return rates with discount band (historical association)
    return_reduction: float = 0.0      # % of returns avoided
    return_categories: list | None = None
    late_fix: float = 0.0              # % of late orders made on time
    delivery_saving: float = 0.0       # % reduction in delivery cost per order
    salvage: float = 0.0               # % of product cost recovered on returned items
    programme_cost: float = 0.0        # one-off cost of interventions for the period, INR

    def is_baseline(self) -> bool:
        return (self.disc_cap >= 100 and self.return_reduction == 0 and self.late_fix == 0
                and self.delivery_saving == 0 and self.salvage == 0 and self.programme_cost == 0)

    def copy(self, **kw) -> "Scenario":
        d = asdict(self)
        d.update(kw)
        return Scenario(**d)


LATE_REASON_RE = re.compile(r"late|delay", re.I)


def band_return_rates(df: pd.DataFrame) -> tuple[np.ndarray, list]:
    """Historical return rate by (category, discount band); sparse cells fall back to the band overall."""
    nb = len(DISCOUNT_BANDS) - 1
    cats = sorted(df["category"].unique())
    bi = band_index(df["disc_pct"].to_numpy())
    overall = np.array([df["returned"].to_numpy()[bi == b].mean() if (bi == b).sum() >= MIN_SEGMENT else np.nan
                        for b in range(nb)])
    base = df["returned"].mean()
    overall = np.where(np.isnan(overall), base, overall)
    tab = np.tile(overall, (len(cats), 1))
    for i, c in enumerate(cats):
        m = (df["category"] == c).to_numpy()
        for b in range(nb):
            mm = m & (bi == b)
            if mm.sum() >= MIN_SEGMENT:
                tab[i, b] = df["returned"].to_numpy()[mm].mean()
    return tab, cats


class Engine:
    """Vectorised, order-level expected-value model of a scenario.

    For each order i (weights w_i = expected share of the order retained):
        CP'_i = w_i * [ (1 - p'_i) * Net'_i - COGS_i * (1 - s * p'_i) - Del_i * (1 - d) - p'_i * RH_i ]
    With no changes: w=1, Net'=Net, p'=Returned (0/1), s=d=0  =>  CP'_i = CP_i exactly.
    """

    def __init__(self, df: pd.DataFrame, rate_table=None):
        self.df = df
        self.n = len(df)
        self.d0 = df["disc_pct"].to_numpy(float) / 100
        self.net = df["net"].to_numpy(float)
        self.gross = df["gross"].to_numpy(float)
        self.cogs = df["cogs"].to_numpy(float)
        self.dlv = df["delivery_cost"].to_numpy(float)
        self.R = df["returned"].to_numpy(float)
        rh = df["rh_cost"].to_numpy(float)
        # expected handling cost if an order were returned: own cost if returned, else category average
        cat_rh = df[df["returned"]].groupby("category")["rh_cost"].mean()
        avg_rh = df.loc[df["returned"], "rh_cost"].mean() if df["returned"].any() else 0.0
        est = df["category"].map(cat_rh).astype(float).fillna(0 if np.isnan(avg_rh) else avg_rh).to_numpy()
        self.rh = np.where(self.R == 1, rh, est)
        self.rh_nonret = np.where(self.R == 1, 0.0, rh)  # unusual: handling cost on kept orders
        self.cat = df["category"].to_numpy()
        self.camp = df["campaign"].to_numpy()
        self.late_reason = (df["return_reason"].astype("string").fillna("").str.contains(LATE_REASON_RE).to_numpy()
                            if "return_reason" in df else np.zeros(self.n, bool))
        self.late = df["late"].to_numpy(float) if has_delivery(df) else None
        self.rating = df["rating"].to_numpy(float) if has_rating(df) else None
        self.rating_gap = 0.0
        if self.late is not None and self.rating is not None:
            r_on = df.loc[df["late"] == 0, "rating"].mean()
            r_late = df.loc[df["late"] == 1, "rating"].mean()
            if not (np.isnan(r_on) or np.isnan(r_late)):
                self.rating_gap = max(0.0, r_on - r_late)
        self.rate_tab, cats = rate_table if rate_table is not None else band_return_rates(df)
        idx = {c: i for i, c in enumerate(cats)}
        self.cat_idx = np.array([idx.get(c, -1) for c in self.cat])
        self.b0 = band_index(self.d0 * 100)

    # ---- helpers
    def _mask(self, values, arr):
        return np.ones(self.n, bool) if not values else np.isin(arr, list(values))

    def new_discount(self, sc: Scenario, cap=None) -> np.ndarray:
        cap = sc.disc_cap if cap is None else cap
        scope = self._mask(sc.disc_campaigns, self.camp) & self._mask(sc.disc_categories, self.cat)
        return np.where(scope, np.minimum(self.d0, cap / 100), self.d0)

    def _rate(self, b):
        r = np.full(self.n, np.nan)
        ok = self.cat_idx >= 0
        r[ok] = self.rate_tab[self.cat_idx[ok], b[ok]]
        return np.where(np.isnan(r), self.R.mean(), r)

    def components(self, sc: Scenario, cap=None):
        d1 = self.new_discount(sc, cap)
        cut = self.d0 - d1  # fraction points
        w = np.clip(1 - sc.elasticity * cut, 0, 1)  # elasticity: % per pp  ==  fraction per fraction
        denom = 1 - self.d0
        net1 = np.where(denom > 1e-9, self.net * (1 - d1) / np.where(denom > 1e-9, denom, 1), self.gross * (1 - d1))
        p0 = self.R.copy()
        if sc.return_link:
            b1 = band_index(d1 * 100)
            changed = b1 != self.b0
            p0 = np.where(changed, np.clip(self.R + self._rate(b1) - self._rate(self.b0), 0, 1), self.R)
        return d1, w, net1, p0

    def evaluate(self, sc: Scenario, cap=None, detail: bool = False) -> dict:
        d1, w, net1, p0 = self.components(sc, cap)
        rscope = self._mask(sc.return_categories, self.cat)
        r = np.where(rscope, sc.return_reduction / 100, 0.0)
        lf = sc.late_fix / 100
        p = p0 * (1 - r) * (1 - lf * self.late_reason)
        s = sc.salvage / 100
        dl = self.dlv * (1 - sc.delivery_saving / 100)
        cp_i = w * ((1 - p) * net1 - self.cogs * (1 - s * p) - dl - p * self.rh - self.rh_nonret)
        res = {
            "orders": w.sum(), "gross": (w * self.gross).sum(), "net": (w * net1).sum(),
            "refunds": (w * p * net1).sum(), "cogs": (w * self.cogs).sum(),
            "salvage": (w * s * p * self.cogs).sum(), "delivery": (w * dl).sum(),
            "rh": (w * (p * self.rh + self.rh_nonret)).sum(), "programme_cost": sc.programme_cost,
            "returns": (w * p).sum(),
        }
        res["discount"] = res["gross"] - res["net"]
        res["retained"] = res["net"] - res["refunds"]
        res["cp"] = cp_i.sum() - sc.programme_cost
        res["margin"] = res["cp"] / res["net"] if res["net"] else np.nan
        res["return_rate"] = res["returns"] / res["orders"] if res["orders"] else np.nan
        res["discount_rate"] = res["discount"] / res["gross"] if res["gross"] else np.nan
        if self.late is not None:
            lt = np.nan_to_num(self.late) * (1 - lf)
            valid = ~np.isnan(self.late)
            res["on_time_rate"] = 1 - (w * lt)[valid].sum() / w[valid].sum()
        else:
            res["on_time_rate"] = np.nan
        if self.rating is not None:
            rated = ~np.isnan(self.rating)
            adj = self.rating + (np.nan_to_num(self.late) * lf * self.rating_gap if self.late is not None else 0)
            res["avg_rating"] = (w * adj)[rated].sum() / w[rated].sum() if w[rated].sum() else np.nan
        else:
            res["avg_rating"] = np.nan
        if detail:
            res["cp_i"] = cp_i
        return res

    def attribution(self, sc: Scenario) -> pd.DataFrame:
        """Sequential (step-by-step) attribution. Steps add up exactly to the combined change,
        so interactions are counted once; the order of steps affects how they are split."""
        base = Scenario(elasticity=sc.elasticity, return_link=sc.return_link)
        steps = [
            ("Discount cap", dict(disc_cap=sc.disc_cap, disc_campaigns=sc.disc_campaigns, disc_categories=sc.disc_categories)),
            ("Fewer returns", dict(return_reduction=sc.return_reduction, return_categories=sc.return_categories)),
            ("On-time delivery", dict(late_fix=sc.late_fix)),
            ("Delivery cost saving", dict(delivery_saving=sc.delivery_saving)),
            ("Recovery on returns", dict(salvage=sc.salvage)),
            ("Programme cost", dict(programme_cost=sc.programme_cost)),
        ]
        cur = base
        prev = self.evaluate(cur)["cp"]
        rows = []
        for name, kw in steps:
            cur = cur.copy(**kw)
            v = self.evaluate(cur)["cp"]
            rows.append((name, v - prev))
            prev = v
        return pd.DataFrame(rows, columns=["lever", "impact"])


# --------------------------------------------------------------------------
# Goal seek
# --------------------------------------------------------------------------
LEVERS = {
    "disc_cap": "Discount cap",
    "return_reduction": "Return reduction",
    "late_fix": "Late deliveries fixed",
    "delivery_saving": "Delivery cost saving",
    "salvage": "Recovery on returned items",
}


@dataclass
class GoalResult:
    status: str                  # 'already_met' | 'found' | 'proven_unattainable' | 'not_found'
    message: str
    plan: dict | None = None
    plan_result: dict | None = None
    alternatives: pd.DataFrame | None = None
    best_found: float | None = None
    upper_bound: float | None = None
    baseline_value: float | None = None
    extra: dict = field(default_factory=dict)


def _objective(res: dict, target_type: str, target: float) -> float:
    """Value that must be >= 0 for the target to be met."""
    if target_type == "profit":
        return res["cp"] - target
    return res["cp"] - target * res["net"]  # margin >= m  <=>  CP - m*Net >= 0 (Net > 0)


def upper_bound_objective(eng: Engine, sc: Scenario, levers: list, limits: dict,
                          target_type: str, target: float) -> float:
    """Optimistic bound: every order independently gets its best feasible discount (within the cap range)
    and best return outcome, with all other selected levers at their limits.  Because any uniform plan
    is a special case, no plan in the search space can do better than this bound."""
    n = eng.n
    m = target if target_type == "margin" else 0.0
    d0 = eng.d0
    use_cap = "disc_cap" in levers
    d_hi = eng.new_discount(sc)  # caps are searched from the scenario's own cap downwards
    d_lo = eng.new_discount(sc, cap=min(limits.get("disc_cap", 100), sc.disc_cap)) if use_cap else d_hi
    e = sc.elasticity
    s = (max(limits.get("salvage", 0), sc.salvage) if "salvage" in levers else sc.salvage) / 100
    dsv = (max(limits.get("delivery_saving", 0), sc.delivery_saving) if "delivery_saving" in levers else sc.delivery_saving) / 100
    rr = (max(limits.get("return_reduction", 0), sc.return_reduction) if "return_reduction" in levers else sc.return_reduction) / 100
    lf = (max(limits.get("late_fix", 0), sc.late_fix) if "late_fix" in levers else sc.late_fix) / 100
    rscope = eng._mask(sc.return_categories, eng.cat)
    r_i = np.where(rscope, rr, 0.0)
    dl = eng.dlv * (1 - dsv)
    denom = np.where(1 - d0 > 1e-9, 1 - d0, np.nan)
    unit_net = np.where(np.isnan(denom), eng.gross, eng.net / np.nan_to_num(denom, nan=1))  # Net'(d) = unit_net*(1-d)

    # candidate return probabilities p0 by discount band
    nb = len(DISCOUNT_BANDS) - 1
    best = np.full(n, -np.inf)
    for b in range(nb):
        lo_b, hi_b = DISCOUNT_BANDS[b] / 100, DISCOUNT_BANDS[b + 1] / 100
        a = np.maximum(d_lo, lo_b)
        z = np.minimum(d_hi, hi_b - 1e-9)
        valid = a <= z + 1e-12
        if not valid.any():
            continue
        if sc.return_link:
            p0 = np.where(b == eng.b0, eng.R, np.clip(eng.R + eng._rate(np.full(n, b)) - eng._rate(eng.b0), 0, 1))
        else:
            p0 = eng.R
        p_hi = p0
        p_lo = p0 * (1 - r_i) * (1 - lf * eng.late_reason)
        for p in (p_lo, p_hi):
            # objective_i(d) = w(d) * L(d),  w(d) = 1 - e*(d0 - d),  L(d) = (1-p-m)*unit_net*(1-d) - K
            K = eng.cogs * (1 - s * p) + dl + p * eng.rh + eng.rh_nonret
            A = (1 - p - m) * unit_net
            a1, b1 = 1 - e * d0, e          # w = a1 + b1*d
            a2, b2 = A - K, -A              # L = a2 + b2*d
            dz = d0 - 1 / e if e > 0 else -np.inf  # w >= 0 for d >= dz
            lo = np.maximum(a, dz)
            hi = z
            f = lambda d: (a1 + b1 * d) * (a2 + b2 * d)
            cands = [np.where(lo <= hi, f(lo), -np.inf), np.where(lo <= hi, f(hi), -np.inf)]
            qa = b1 * b2
            with np.errstate(divide="ignore", invalid="ignore"):
                dv = np.where(qa != 0, -(a1 * b2 + a2 * b1) / (2 * qa), np.nan)
            inside = (dv >= lo) & (dv <= hi)
            cands.append(np.where(inside, f(np.nan_to_num(dv)), -np.inf))
            cands.append(np.where(a < dz, 0.0, -np.inf))  # order fully lost (w = 0)
            v = np.max(np.vstack(cands), axis=0)
            best = np.where(valid, np.maximum(best, v), best)
    best = np.where(np.isfinite(best), best, 0.0)
    total_cp_like = best.sum() - sc.programme_cost
    return float(total_cp_like - (target if target_type == "profit" else 0.0))


def goal_seek(eng: Engine, sc: Scenario, target_type: str, target: float, levers: list, limits: dict,
              cap_step: float = 1.0, t_steps: int = 41) -> GoalResult:
    """Find the most balanced plan that meets the target (lowest maximum lever intensity).

    Search space: the discount cap on a grid of `cap_step` points between the current maximum
    discount and the floor in `limits['disc_cap']`; all other selected levers scaled together by a
    common intensity t in [0, 1] of their limits (t evaluated on a grid, then refined by bisection).
    Assumptions that are not decision levers (elasticity, scope, return link, programme cost) come
    from `sc`; levers that are not selected stay at the values in `sc`.
    """
    base_res = eng.evaluate(sc)
    base_val = base_res["cp"] if target_type == "profit" else base_res["margin"]
    if _objective(base_res, target_type, target) >= 0:
        return GoalResult("already_met", "The target is already met by the scenario without further changes.",
                          plan={}, plan_result=base_res, baseline_value=base_val)
    mono = [l for l in levers if l != "disc_cap"]
    use_cap = "disc_cap" in levers
    scope = eng._mask(sc.disc_campaigns, eng.camp) & eng._mask(sc.disc_categories, eng.cat)
    dmax = float(np.max(eng.d0[scope]) * 100) if scope.any() else 0.0
    start = min(dmax, sc.disc_cap)
    floor = min(limits.get("disc_cap", start), start)
    if use_cap and start > floor:
        caps = list(np.arange(np.floor(start), floor - 1e-9, -cap_step))
        caps = [start] + [c for c in caps if c < start]
        if caps[-1] > floor:
            caps.append(floor)
    else:
        caps = [sc.disc_cap]
    ts = np.linspace(0, 1, t_steps) if mono else np.array([0.0])

    def sc_at(cap, t):
        kw = {"disc_cap": cap}
        for l in mono:
            kw[l] = getattr(sc, l) + t * max(0.0, limits[l] - getattr(sc, l))
        return sc.copy(**kw)

    rows = []
    best_val, best_plan = -np.inf, None
    for cap in caps:
        prev_t, hit = None, None
        for t in ts:
            res = eng.evaluate(sc_at(cap, t))
            obj = _objective(res, target_type, target)
            if obj > best_val:
                best_val, best_plan = obj, (cap, t)
            if obj >= 0:
                hit = t
                break
            prev_t = t
        if hit is None:
            continue
        if prev_t is not None:  # refine between last failing and first passing t
            lo, hi = prev_t, hit
            for _ in range(25):
                mid = (lo + hi) / 2
                if _objective(eng.evaluate(sc_at(cap, mid)), target_type, target) >= 0:
                    hi = mid
                else:
                    lo = mid
            hit = hi
        res = eng.evaluate(sc_at(cap, hit))
        cap_int = (start - cap) / (start - floor) if use_cap and start > floor else 0.0
        intensities = ([cap_int] if use_cap else []) + [hit] * len(mono)
        row = {"disc_cap": cap, "t": hit, "intensity": float(np.max(intensities)) if intensities else 0.0,
               "avg_intensity": float(np.mean(intensities)) if intensities else 0.0,
               "cp": res["cp"], "margin": res["margin"], "orders": res["orders"], "net": res["net"],
               "return_rate": res["return_rate"]}
        for l in mono:
            row[l] = sc_at(cap, hit).__dict__[l]
        rows.append(row)
    if rows:
        alt = pd.DataFrame(rows).sort_values(["intensity", "avg_intensity", "cp"], ascending=[True, True, False])
        top = alt.iloc[0]
        plan = {"disc_cap": float(top["disc_cap"]), **{l: float(top[l]) for l in mono}}
        plan_sc = sc.copy(**plan)
        return GoalResult("found", "A plan within the intervention limits meets the target.", plan=plan,
                          plan_result=eng.evaluate(plan_sc), alternatives=alt.reset_index(drop=True),
                          baseline_value=base_val, extra={"scenario": plan_sc})
    ub = upper_bound_objective(eng, sc, levers, limits, target_type, target)
    best_res = eng.evaluate(sc_at(*best_plan)) if best_plan else base_res
    best_value = best_res["cp"] if target_type == "profit" else best_res["margin"]
    if ub < 0:
        return GoalResult("proven_unattainable",
                          "Proven unattainable within these limits and assumptions: even an optimistic bound — "
                          "every order given its own best discount and best return outcome, with all selected levers "
                          "at their limits — falls short of the target.",
                          best_found=best_value, upper_bound=ub, baseline_value=base_val,
                          extra={"best_scenario": sc_at(*best_plan) if best_plan else sc})
    return GoalResult("not_found",
                      "The search did not find a plan that meets the target, but it is not proven impossible: an "
                      "optimistic bound (order-by-order best choices) does reach it. Reaching it may need more targeted "
                      "actions than a single uniform discount cap and equal lever intensity, or wider limits.",
                      best_found=best_value, upper_bound=ub, baseline_value=base_val,
                      extra={"best_scenario": sc_at(*best_plan) if best_plan else sc})
