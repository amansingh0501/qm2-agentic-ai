"""Automated tests: analytics engine + Streamlit UI (via streamlit.testing AppTest).

Run:  .venv/bin/python -m unittest discover -s tests -v

All test datasets are generated in memory; nothing is written to disk.
If the local orders.csv exists it is used for a few extra checks, otherwise those are skipped.
"""
import io
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import analytics as A  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(ROOT, "app.py")
LOCAL = os.path.join(ROOT, "orders.csv")


def make_orders(n=3000, seed=1, cities=("Atlantis", "Gotham", "Metro"), cats=None, campaigns=("Gala", "Plain", "Blitz"),
                deep_campaign="Blitz", return_boost=0.35):
    """Synthetic orders in the same schema but with invented names and different economics."""
    rng = np.random.default_rng(seed)
    cats = cats or {"Toys": ["Robot", "Kite"], "Garden": ["Hose", "Rake", "Shovel"]}
    rows = []
    prods = [(c, p) for c, ps in cats.items() for p in ps]
    for i in range(n):
        c, p = prods[rng.integers(len(prods))]
        camp = campaigns[rng.integers(len(campaigns))]
        units = int(rng.integers(1, 4))
        lp = int(rng.integers(500, 3000))
        disc = float(np.clip(rng.normal(45 if camp == deep_campaign else 8, 6), 0, 70)).__round__(1)
        gross = units * lp
        net = round(gross * (1 - disc / 100), 2)
        uc = round(lp * rng.uniform(0.35, 0.6), 2)
        dl = round(rng.uniform(40, 150), 2)
        promised = int(rng.choice([24, 48]))
        actual = round(promised + rng.normal(0, 8), 1)
        pr = 0.06 + (return_boost if disc > 35 and c == list(cats)[0] else 0)
        ret = rng.random() < pr
        rh = round(rng.uniform(60, 200), 2) if ret else 0.0
        rating = round(float(np.clip(rng.normal(4.3 - 0.06 * max(0, actual - promised), 0.5), 1, 5)), 1)
        rows.append({"Order_ID": f"T{i:06d}", "Order_Date": str(pd.Timestamp("2024-03-01") + pd.Timedelta(days=int(rng.integers(0, 60))))[:10],
                     "Order_Hour": int(rng.integers(0, 24)), "City": cities[rng.integers(len(cities))], "Category": c,
                     "Product": p, "Sales_Channel": ["Web", "Store App"][rng.integers(2)], "Campaign": camp,
                     "Units": units, "List_Price_INR": lp, "Discount_Pct": disc, "Gross_Sales_INR": gross,
                     "Net_Sales_INR": net, "Unit_Cost_INR": uc, "Delivery_Cost_INR": dl, "Return_Handling_Cost_INR": rh,
                     "Delivery_Distance_km": round(rng.uniform(1, 20), 1), "Promised_Delivery_Hours": promised,
                     "Actual_Delivery_Hours": actual, "Returned": "Yes" if ret else "No",
                     "Return_Reason": rng.choice(["Late Delivery", "Damaged", "Size"]) if ret else "",
                     "Customer_Rating": rating if rng.random() > 0.2 else np.nan})
    df = pd.DataFrame(rows)
    df["Contribution_Profit_INR"] = (np.where(df.Returned == "Yes", 0, df.Net_Sales_INR) - df.Units * df.Unit_Cost_INR
                                     - df.Delivery_Cost_INR - df.Return_Handling_Cost_INR).round(2)
    return df


def to_bytes(df):
    return df.to_csv(index=False).encode()


def load(df):
    return A.clean(A.read_csv_bytes(to_bytes(df)))


# ==========================================================================
class TestCleaning(unittest.TestCase):
    def test_reconciles_with_supplied_profit(self):
        df, rep = load(make_orders())
        self.assertEqual(rep["reconciliation"]["rows_matching"], rep["reconciliation"]["rows_checked"])
        k = A.kpis(df)
        bridge = k["gross"] - k["discount"] - k["refunds"] - k["cogs"] - k["delivery"] - k["rh"]
        self.assertAlmostEqual(bridge, k["cp"], places=4)
        self.assertAlmostEqual(k["net"] - k["refunds"], k["retained"], places=4)
        self.assertAlmostEqual(k["margin"], k["cp"] / k["net"])

    def test_missing_required_column(self):
        raw = make_orders(200).drop(columns=["Net_Sales_INR", "Campaign"])
        with self.assertRaises(A.DataError) as cm:
            load(raw)
        self.assertIn("Net_Sales_INR", str(cm.exception))
        self.assertIn("Campaign", str(cm.exception))

    def test_invalid_files(self):
        for bad, frag in [(b"", "empty"), (b"\x89PNG\r\n\x1a\n\x00\x00\x00binary", "binary"),
                          (b"a,b,c\n", "no data"), (b"just one column\nx\ny\n", "one column")]:
            with self.assertRaises(A.DataError, msg=frag) as cm:
                A.read_csv_bytes(bad)
            self.assertTrue(len(str(cm.exception)) > 10)

    def test_header_variants_and_dirty_values(self):
        raw = make_orders(300)
        raw.columns = [c.lower().replace("_", " ") for c in raw.columns]  # 'order date', 'net sales inr', ...
        raw.loc[0, "city"] = "  bangalore "
        raw.loc[1, "city"] = "BANGALORE"
        raw.loc[2, "returned"] = "maybe"           # invalid -> dropped
        raw["net sales inr"] = raw["net sales inr"].astype(object)
        raw.loc[3, "net sales inr"] = "abc"        # invalid -> dropped
        raw.loc[4, "units"] = -1                   # negative -> dropped
        raw.loc[5, "customer rating"] = 9          # out of range -> missing
        raw.loc[6, "sales channel"] = "web"        # case variant merged with 'Web'
        raw = pd.concat([raw, raw.iloc[[10]]])     # exact duplicate
        df, rep = load(raw)
        self.assertEqual(rep["rows_out"], 300 - 3)
        self.assertIn("Bengaluru", set(df["city"]))
        self.assertNotIn("web", set(df["channel"]))
        self.assertTrue(df["rating"].dropna().between(1, 5).all())
        self.assertEqual(sum(rep["dropped"].values()), 4)

    def test_no_usable_rows(self):
        raw = make_orders(20)
        raw["Returned"] = "unknown"
        with self.assertRaises(A.DataError):
            load(raw)

    def test_optional_columns_absent(self):
        raw = make_orders(400).drop(columns=["Customer_Rating", "Promised_Delivery_Hours", "Actual_Delivery_Hours",
                                             "Return_Reason", "Contribution_Profit_INR", "Discount_Pct"])
        df, rep = load(raw)
        self.assertFalse(A.has_delivery(df))
        self.assertFalse(A.has_rating(df))
        self.assertTrue(np.isnan(A.kpis(df)["on_time_rate"]))
        res = A.Engine(df).evaluate(A.Scenario(late_fix=50))
        self.assertTrue(np.isfinite(res["cp"]))


class TestScenario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, _ = load(make_orders(4000, seed=7))
        cls.eng = A.Engine(cls.df)
        cls.k = A.kpis(cls.df)

    def test_no_change_reproduces_baseline(self):
        for e in (0.0, 1.5, 4.0):
            for link in (False, True):
                r = self.eng.evaluate(A.Scenario(elasticity=e, return_link=link))
                for a, b in [("cp", "cp"), ("net", "net"), ("refunds", "refunds"), ("cogs", "cogs"),
                             ("delivery", "delivery"), ("rh", "rh"), ("orders", "orders"), ("gross", "gross")]:
                    self.assertAlmostEqual(r[a], self.k[b], delta=1e-6 * max(1, abs(self.k[b])), msg=(a, e, link))
                self.assertAlmostEqual(r["margin"], self.k["margin"], places=9)
                self.assertAlmostEqual(r["return_rate"], self.k["return_rate"], places=9)
                self.assertAlmostEqual(r["on_time_rate"], self.k["on_time_rate"], places=9)
                self.assertAlmostEqual(r["avg_rating"], self.k["avg_rating"], places=9)

    def test_scenario_reconciles_and_attribution_adds_up(self):
        sc = A.Scenario(disc_cap=25, elasticity=2, return_reduction=20, late_fix=40, delivery_saving=8, salvage=15,
                        programme_cost=50000, return_link=True)
        r = self.eng.evaluate(sc)
        recon = r["net"] - r["refunds"] - (r["cogs"] - r["salvage"]) - r["delivery"] - r["rh"] - r["programme_cost"]
        self.assertAlmostEqual(recon, r["cp"], delta=1e-4)
        att = self.eng.attribution(sc)
        self.assertAlmostEqual(att["impact"].sum(), r["cp"] - self.k["cp"], delta=1e-4)

    def test_directional_effects(self):
        base = self.k["cp"]
        self.assertGreater(self.eng.evaluate(A.Scenario(return_reduction=30))["cp"], base)
        self.assertGreater(self.eng.evaluate(A.Scenario(delivery_saving=10))["cp"], base)
        self.assertGreater(self.eng.evaluate(A.Scenario(salvage=30))["cp"], base)
        self.assertAlmostEqual(self.eng.evaluate(A.Scenario(programme_cost=1234))["cp"], base - 1234, places=4)
        capped = self.eng.evaluate(A.Scenario(disc_cap=10, elasticity=0))
        self.assertGreater(capped["net"], self.k["net"])
        self.assertLess(self.eng.evaluate(A.Scenario(disc_cap=10, elasticity=3))["orders"], self.k["orders"])
        # cap scoped to a campaign not present leaves results unchanged
        none = self.eng.evaluate(A.Scenario(disc_cap=0, disc_campaigns=["__none__"]))
        self.assertAlmostEqual(none["cp"], base, places=4)

    def test_no_double_counting_of_return_levers(self):
        # avoiding 100% of returns cannot be worth more than the total loss on returned orders
        full = self.eng.evaluate(A.Scenario(return_reduction=100, late_fix=100))
        rc = A.return_cost_breakdown(self.df)
        gain = full["cp"] - self.k["cp"]
        # each avoided return keeps its revenue and saves its handling cost; product cost is paid either way
        expected = (self.df.loc[self.df.returned, "net"] + self.df.loc[self.df.returned, "rh_cost"]).sum()
        self.assertAlmostEqual(gain, expected, delta=1e-3)
        self.assertGreater(gain, 0)
        self.assertEqual(full["returns"], 0)
        _ = rc

    def test_goal_seek_statuses(self):
        lim = {"disc_cap": 15, "return_reduction": 30, "late_fix": 50, "delivery_saving": 10, "salvage": 30}
        levers = list(lim)
        sc = A.Scenario()
        g = A.goal_seek(self.eng, sc, "margin", self.k["margin"] - 0.05, levers, lim)
        self.assertEqual(g.status, "already_met")
        tgt = self.k["margin"] + 0.03
        g = A.goal_seek(self.eng, sc, "margin", tgt, levers, lim)
        self.assertEqual(g.status, "found")
        self.assertGreaterEqual(g.plan_result["margin"], tgt - 1e-9)
        tgt_p = self.k["cp"] * 1.2
        g = A.goal_seek(self.eng, sc, "profit", tgt_p, ["return_reduction"], lim)
        if g.status == "found":
            self.assertGreaterEqual(g.plan_result["cp"], tgt_p - 1e-6)
            self.assertLessEqual(g.plan["return_reduction"], lim["return_reduction"] + 1e-9)
        g = A.goal_seek(self.eng, sc, "margin", 0.95, levers, lim)
        self.assertEqual(g.status, "proven_unattainable")
        self.assertLess(g.best_found, 0.95)

    def test_upper_bound_dominates_search(self):
        lim = {"disc_cap": 10, "return_reduction": 40, "late_fix": 60, "delivery_saving": 15, "salvage": 40}
        for link in (False, True):
            sc = A.Scenario(elasticity=2.5, return_link=link)
            ub = A.upper_bound_objective(self.eng, sc, list(lim), lim, "profit", 0.0)
            for cap in np.arange(0, 71, 5):
                for t in (0, 0.5, 1):
                    trial = sc.copy(disc_cap=max(cap, lim["disc_cap"]), return_reduction=40 * t, late_fix=60 * t,
                                    delivery_saving=15 * t, salvage=40 * t)
                    self.assertLessEqual(self.eng.evaluate(trial)["cp"], ub + 1e-6)

    def test_not_hard_coded(self):
        """Different invented names and economics produce different, data-specific insights."""
        a, _ = load(make_orders(3000, seed=3, deep_campaign="Blitz"))
        b, _ = load(make_orders(3000, seed=3, cities=("Zion", "Eden"), campaigns=("Alpha", "Beta"), deep_campaign="Alpha",
                                cats={"Books": ["Novel", "Atlas"], "Pets": ["Leash", "Bowl"]}))
        ta = " ".join(i["text"] + i["title"] for i in A.insights(a))
        tb = " ".join(i["text"] + i["title"] for i in A.insights(b))
        self.assertIn("Blitz", ta)
        self.assertIn("Alpha", tb)
        self.assertNotIn("Blitz", tb)
        for word in ("Bengaluru", "MegaFest", "Fashion", "Sneakers"):
            self.assertNotIn(word, ta + tb)
        self.assertNotAlmostEqual(A.kpis(a)["margin"], A.kpis(b)["margin"])


# ==========================================================================
def fresh_app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def upload(at, name, data):
    at.sidebar.file_uploader[0].set_value((name, data, "text/csv"))
    at.run()
    return at


def texts(at):
    out = []
    for kind in ("error", "warning", "info", "success", "markdown", "caption"):
        out += [e.value for e in getattr(at, kind)]
    return "\n".join(str(x) for x in out)


class TestUI(unittest.TestCase):
    def test_no_upload_shows_instructions(self):
        at = fresh_app()
        self.assertFalse(at.exception)
        self.assertIn("upload an orders CSV", texts(at))
        self.assertIn("confidential or personal data", texts(at))

    def test_valid_upload_renders_all_tabs(self):
        at = upload(fresh_app(), "any_name_2024.csv", to_bytes(make_orders(1500)))
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertEqual(len(at.tabs), 8)
        self.assertIn("Management Insights", [t.label.split(" ", 1)[1] for t in at.tabs])
        self.assertTrue(any(m.label == "Contribution profit" for m in at.metric))

    def test_invalid_and_missing_column_uploads(self):
        at = upload(fresh_app(), "photo.csv", b"\x89PNG\r\n\x1a\n\x00\x00binary")
        self.assertFalse(at.exception)
        self.assertIn("could not be used", texts(at))
        at = upload(fresh_app(), "orders_missing.csv", to_bytes(make_orders(100).drop(columns=["Unit_Cost_INR"])))
        self.assertIn("Unit_Cost_INR", texts(at))

    def test_empty_filter_result(self):
        at = upload(fresh_app(), "a.csv", to_bytes(make_orders(800)))
        ms = [m for m in at.sidebar.multiselect if m.label == "Category"][0]
        ms.set_value([]).run()
        self.assertFalse(at.exception)
        self.assertIn("No orders match the current filters", texts(at))

    def test_filter_changes_results(self):
        at = upload(fresh_app(), "a.csv", to_bytes(make_orders(1500)))
        before = [m.value for m in at.metric if m.label == "Contribution profit"][0]
        ms = [m for m in at.sidebar.multiselect if m.label == "Campaign"][0]
        ms.set_value([ms.options[0]]).run()
        after = [m.value for m in at.metric if m.label == "Contribution profit"][0]
        self.assertFalse(at.exception)
        self.assertNotEqual(before, after)

    def test_scenario_and_goal_seek_ui(self):
        at = upload(fresh_app(), "a.csv", to_bytes(make_orders(1500)))
        txt = texts(at)
        self.assertIn("No levers changed: the scenario reproduces the actual results.", txt)
        [s for s in at.slider if s.label == "Returns avoided (%)"][0].set_value(25).run()
        self.assertFalse(at.exception)
        self.assertNotIn("No levers changed", texts(at))
        [b for b in at.button if "Find a plan" in b.label][0].click().run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        t = texts(at)
        self.assertTrue(any(s in t for s in ("feasible plan", "Target already met", "not achievable", "No plan found")))
        loads = [b for b in at.button if "Load this plan" in b.label]
        if loads:
            loads[0].click().run()
            self.assertFalse(at.exception, [e.value for e in at.exception])

    def test_sessions_are_isolated_and_cleared(self):
        a, b = fresh_app(), fresh_app()
        upload(a, "secret_a.csv", to_bytes(make_orders(600)))
        b.run()
        self.assertIn("upload an orders CSV", texts(b))       # other session unaffected
        self.assertNotIn("_data", b.session_state)
        self.assertIn("_data", a.session_state)
        a.sidebar.file_uploader[0].set_value(None)
        a.run()
        self.assertNotIn("_data", a.session_state)              # cleared on removal
        self.assertIn("upload an orders CSV", texts(a))

    def test_replacing_upload_resets_state(self):
        at = upload(fresh_app(), "first.csv", to_bytes(make_orders(700, seed=1)))
        [m for m in at.sidebar.multiselect if m.label == "Campaign"][0].set_value(["Gala"]).run()
        upload(at, "second.csv", to_bytes(make_orders(700, seed=2, campaigns=("Omega", "Sigma"), deep_campaign="Omega")))
        self.assertFalse(at.exception)
        camp = [m for m in at.sidebar.multiselect if m.label == "Campaign"][0]
        self.assertEqual(sorted(camp.value), ["Omega", "Sigma"])
        self.assertIn("second.csv", texts(at))

    @unittest.skipUnless(os.path.exists(LOCAL), "local orders.csv not present")
    def test_local_dataset_end_to_end(self):
        with open(LOCAL, "rb") as f:
            data = f.read()
        at = upload(fresh_app(), "renamed_upload.csv", data)
        self.assertFalse(at.exception, [e.value for e in at.exception])
        df, rep = A.clean(A.read_csv_bytes(data))
        self.assertEqual(rep["reconciliation"]["rows_matching"], rep["rows_out"])


if __name__ == "__main__":
    unittest.main()
