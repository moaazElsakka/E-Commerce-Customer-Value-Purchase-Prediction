"""
Streamlit GUI for the team pipeline model (04_Modeling.ipynb).

Put this file in the project root (next to src/, data/ and models/), then run:
    streamlit run app.py

Needs: models/champion/model.joblib and models/champion/info.json (saved by the notebook).
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Customer Model", page_icon="📊", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data" / "raw"

sns.set_style("whitegrid")

# column groups taken from the modeling notebook
TIER_ORDER = ["bronze", "silver", "gold", "platinum"]
NOMINAL_COLS = ["country_code", "fav_payment", "fav_shipping", "main_device", "main_traffic_source"]
ORDINAL_COLS = ["customer_tier"]
DROP_COLS = ["region"]


# ---------------------------------------------------------------- EDA charts
# Charts follow 01_EDA_VIS.ipynb. Big tables are read once (cached) and sampled for histograms.
TIER_CANON = ["Bronze", "Silver", "Gold", "Platinum"]


def _read(name, **kw):
    path = DATA_DIR / name
    if not path.exists():
        st.error(f"`{path}` not found. Copy the project's `data/` folder next to app.py.")
        st.stop()
    return pd.read_csv(path, **kw)


def _money(s):
    return pd.to_numeric(s.astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False), errors="coerce")


def _monthly(ts, values=None):
    per = ts.dt.to_period("M")
    out = per.value_counts().sort_index() if values is None else values.groupby(per).sum()
    out.index = out.index.to_timestamp()
    return out


def _country_view(s):
    return s.astype(str).str.upper().str.replace(".", "", regex=False).replace("USA", "US")


@st.cache_data(show_spinner="Loading customers ...")
def eda_customers():
    c = _read("customers.csv")
    c["age_num"] = pd.to_numeric(c["age"], errors="coerce")
    c["country_view"] = _country_view(c["country_code"])
    c["tier_view"] = c["customer_tier"].astype(str).str.title()
    c["credit_num"] = _money(c["credit_limit"])
    c["signup"] = pd.to_datetime(c["signup_date"], errors="coerce")
    return c


@st.cache_data(show_spinner="Loading geo_data ...")
def eda_geo():
    return _read("geo_data.csv")


@st.cache_data(show_spinner="Loading marketing_campaigns ...")
def eda_marketing():
    m = _read("marketing_campaigns.csv")
    m["budget_num"] = _money(m["campaign_budget"])
    m["start"] = pd.to_datetime(m["start_date"], errors="coerce")
    m["end"] = pd.to_datetime(m["end_date"], errors="coerce")
    m["duration_days"] = (m["end"] - m["start"]).dt.days
    return m


@st.cache_data(show_spinner="Loading sessions (2M rows, first time takes a while) ...")
def eda_sessions():
    cols = ["session_timestamp", "session_duration", "pages_viewed", "cart_additions",
            "bounce_flag", "traffic_source", "device_type"]
    s = _read("sessions.csv", usecols=cols)
    ts = pd.to_datetime(s["session_timestamp"], errors="coerce")
    out = {
        "rows": len(s),
        "monthly": _monthly(ts),
        "cart": s["cart_additions"].value_counts().sort_index().head(15),
        "bounce": s["bounce_flag"].value_counts(),
        "traffic": s["traffic_source"].value_counts(),
        "device": s["device_type"].value_counts(),
    }
    out["sample"] = s.sample(min(100_000, len(s)), random_state=42)[
        ["session_duration", "pages_viewed"]]
    return out


@st.cache_data(show_spinner="Loading transactions ...")
def eda_transactions():
    cols = ["transaction_timestamp", "order_value", "discount_applied",
            "items_count", "payment_method", "shipping_speed"]
    t = _read("transactions.csv", usecols=cols)
    ts = pd.to_datetime(t["transaction_timestamp"], errors="coerce")
    val = _money(t["order_value"])
    disc = pd.to_numeric(t["discount_applied"].astype(str).str.replace("%", "", regex=False), errors="coerce")
    return {
        "rows": len(t),
        "monthly_orders": _monthly(ts),
        "monthly_money": _monthly(ts, val),
        "items": t["items_count"].value_counts().sort_index().head(20),
        "payment": t["payment_method"].value_counts(),
        "shipping": t["shipping_speed"].value_counts(),
        "order_sample": val.sample(min(100_000, len(val)), random_state=42).dropna(),
        "discount_sample": disc.sample(min(100_000, len(disc)), random_state=42).dropna(),
    }


@st.cache_data(show_spinner="Loading train + customers ...")
def eda_target():
    tr = _read("train.csv")
    c = eda_customers()
    d = tr.merge(c, on="customer_id", how="left")
    noise = [x for x in d.columns if x.startswith("noise_customer_")]
    nums = ["loyalty_score", "email_open_rate", "discount_usage_rate", "avg_review_score"] + noise
    corr = d[nums + ["target"]].corr()["target"].drop("target").sort_values()
    return {
        "counts": tr["target"].value_counts().sort_index(),
        "overall": tr["target"].mean(),
        "by_tier": d.groupby("tier_view")["target"].mean(),
        "by_country": d.groupby("country_view")["target"].mean(),
        "corr": corr,
    }


def _one(title, xl, yl, fn, size=(6, 3.8)):
    fig, ax = plt.subplots(figsize=size)
    fn(ax)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _grid(charts):
    cols = st.columns(2)
    for i, (title, xl, yl, fn) in enumerate(charts):
        with cols[i % 2]:
            _one(title, xl, yl, fn)


def _heatmap(df, title, size=(9, 6)):
    _one(title, "", "", lambda ax: sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                                               vmin=-1, vmax=1, ax=ax), size)


def _hist(series, bins=40):
    return lambda ax: ax.hist(series.dropna(), bins=bins)


def _bar(series):
    return lambda ax: series.plot(kind="bar", ax=ax)


def _line(series):
    def draw(ax):
        ax.plot(series.index, series.values, marker="o")
        ax.set_ylim(bottom=0)
    return draw


def eda_customers_tab():
    c = eda_customers()
    st.caption("From the notebook: review scores centre on ~4 (4,489 values, 2.24%, are above 5); ten country "
               "spellings hide five countries; the four tiers are almost equal (~25% each); only "
               "email_open_rate has missing values (22,746, ~11.4%).")
    order = [t for t in TIER_CANON if t in set(c["tier_view"])]
    charts = [
        ("Average review score", "Review score", "Customers",
         lambda ax: sns.histplot(c["avg_review_score"], bins=30, kde=True, ax=ax)),
        ("Average review score (boxplot)", "Review score", "",
         lambda ax: sns.boxplot(x=c["avg_review_score"], ax=ax)),
        ("Customers per country (spelling unified)", "Country", "Customers",
         lambda ax: sns.countplot(x=c["country_view"], ax=ax)),
        ("Customers per tier", "Tier", "Customers",
         lambda ax: sns.countplot(x=c["tier_view"], order=order or None, ax=ax)),
        ("Loyalty score", "Loyalty score", "Customers", _hist(c["loyalty_score"])),
        ("Email open rate (missing excluded)", "Email open rate", "Customers", _hist(c["email_open_rate"])),
        ("Discount usage rate", "Discount usage rate", "Customers", _hist(c["discount_usage_rate"])),
        ("Credit limit", "Credit limit ($)", "Customers", _hist(c["credit_num"])),
        ("Credit limit (boxplot)", "Credit limit ($)", "",
         lambda ax: sns.boxplot(x=c["credit_num"].dropna(), ax=ax)),
        ("New customers per month", "Signup month", "Signups",
         _line(_monthly(c["signup"]))),
    ]
    _grid(charts)
    noise = [x for x in c.columns if x.startswith("noise_customer_")]
    num = c[["loyalty_score", "email_open_rate", "discount_usage_rate", "avg_review_score"] + noise].copy()
    num["age"] = c["age_num"]
    num["credit_limit"] = c["credit_num"]
    _heatmap(num, "Correlation between numeric customer columns")


def eda_geo_tab():
    g = eda_geo()
    st.caption("From the notebook: 100 regions; region_tier does not follow income (all tiers sit at about the same "
               "average income); urban ratio and internet penetration have a weak negative correlation (-0.33).")
    _grid([
        ("Average income across regions", "Average income", "Regions", _hist(g["average_income"], 15)),
        ("Urban ratio across regions", "Urban ratio", "Regions", _hist(g["urban_ratio"], 15)),
        ("Internet penetration across regions", "Internet penetration", "Regions", _hist(g["internet_penetration"], 15)),
        ("Average income by region tier", "Region tier", "Average income",
         lambda ax: sns.boxplot(x="region_tier", y="average_income", data=g,
                                order=sorted(g["region_tier"].unique()), ax=ax)),
        ("Urban ratio vs internet penetration", "Urban ratio", "Internet penetration",
         lambda ax: ax.scatter(g["urban_ratio"], g["internet_penetration"])),
    ])
    _heatmap(g[["average_income", "urban_ratio", "internet_penetration"]], "Correlation between geo columns", (6, 4.5))


def eda_marketing_tab():
    m = eda_marketing()
    st.caption("From the notebook: 200 campaigns; budgets are spread flat (unusual for real budgets); durations "
               "run from 30 to 119 days.")
    _grid([
        ("Campaigns per type", "Campaign type", "Campaigns",
         lambda ax: sns.countplot(x=m["campaign_type"], order=m["campaign_type"].value_counts().index, ax=ax)),
        ("Campaign budget", "Budget ($)", "Campaigns", _hist(m["budget_num"], 25)),
        ("Campaign duration", "Duration (days)", "Campaigns", _hist(m["duration_days"], 20)),
        ("Budget by campaign type", "Campaign type", "Budget ($)",
         lambda ax: sns.boxplot(x=m["campaign_type"], y=m["budget_num"], ax=ax)),
        ("Campaigns starting in each month", "Month (1 = January)", "Campaigns",
         _bar(m["start"].dt.month.value_counts().sort_index())),
    ])


def eda_sessions_tab():
    s = eda_sessions()
    st.caption(f"From the notebook: 2,000,000 sessions; pages_viewed has 100,000 missing values (exactly 5.0%). "
               f"Histograms below use a random sample of {len(s['sample']):,} sessions; bar charts and monthly "
               f"lines use all {s['rows']:,} rows.")
    smp = s["sample"]
    dur = smp["session_duration"]
    dur = dur[dur < dur.quantile(0.99)]
    small = smp.sample(min(20_000, len(smp)), random_state=1)
    _grid([
        ("Session duration (without the longest 1%)", "Session duration", "Sessions (sample)", _hist(dur, 50)),
        ("Pages viewed per session (missing excluded)", "Pages viewed", "Sessions (sample)",
         _hist(smp["pages_viewed"], 20)),
        ("Cart additions per session", "Cart additions", "Sessions", _bar(s["cart"])),
        ("Sessions by bounce flag", "Bounce flag", "Sessions", _bar(s["bounce"])),
        ("Sessions by traffic source", "Traffic source", "Sessions", _bar(s["traffic"])),
        ("Sessions by device type", "Device type", "Sessions", _bar(s["device"])),
        ("Sessions per month", "Month", "Sessions", _line(s["monthly"])),
        ("Session duration vs pages viewed (20,000 sessions)", "Pages viewed", "Session duration",
         lambda ax: ax.scatter(small["pages_viewed"], small["session_duration"], alpha=0.2)),
    ])


def eda_transactions_tab():
    t = eda_transactions()
    st.caption(f"From the notebook: 500,000 orders. Order-value histograms use a random sample of "
               f"{len(t['order_sample']):,} orders; the other charts use all {t['rows']:,} rows.")
    o = t["order_sample"]
    charts = [
        ("Order value (sampled)", "Order value", "Orders", _hist(o, 60)),
        ("Order value without the largest 1%", "Order value", "Orders", _hist(o[o < o.quantile(0.99)], 60)),
        ("Order value (boxplot)", "Order value", "", lambda ax: sns.boxplot(x=o, ax=ax)),
        ("Items per order", "Items", "Orders", _bar(t["items"])),
        ("Orders by payment method", "Payment method", "Orders", _bar(t["payment"])),
        ("Orders by shipping speed", "Shipping speed", "Orders", _bar(t["shipping"])),
    ]
    if len(t["discount_sample"]):
        charts.append(("Discount applied", "Discount", "Orders", _hist(t["discount_sample"])))
    charts += [
        ("Orders per month", "Month", "Orders", _line(t["monthly_orders"])),
        ("Total order value per month", "Month", "Total order value", _line(t["monthly_money"])),
    ]
    _grid(charts)


def eda_target_tab():
    d = eda_target()
    st.caption("From the notebook: target is imbalanced (79.7% are 0, 20.3% are 1). The red dashed line is the "
               "overall share of target = 1.")

    def share(series):
        def draw(ax):
            series.plot(kind="bar", ax=ax)
            ax.axhline(d["overall"], color="red", linestyle="--")
        return draw

    tiers = [t for t in TIER_CANON if t in d["by_tier"].index] or list(d["by_tier"].index)
    _grid([
        ("Target distribution in train", "Target", "Customers", _bar(d["counts"])),
        ("Share with target = 1 by tier", "Tier", "Share", share(d["by_tier"].reindex(tiers))),
        ("Share with target = 1 by country", "Country", "Share", share(d["by_country"])),
        ("Correlation with target (train)", "Correlation", "Column",
         lambda ax: d["corr"].plot(kind="barh", ax=ax)),
    ])


def render_eda():
    st.title("EDA charts")
    st.caption(f"Reads the CSV files from `{DATA_DIR}`. The first load of each section is slow, "
               "then it is cached.")
    section = st.radio(
        "Section",
        ["Customers", "Geo data", "Marketing", "Sessions", "Transactions", "Target"],
        horizontal=True,
    )
    {
        "Customers": eda_customers_tab,
        "Geo data": eda_geo_tab,
        "Marketing": eda_marketing_tab,
        "Sessions": eda_sessions_tab,
        "Transactions": eda_transactions_tab,
        "Target": eda_target_tab,
    }[section]()



# ---------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    model = joblib.load(MODELS_DIR / "champion" / "model.joblib")
    info = json.load(open(MODELS_DIR / "champion" / "info.json"))
    return model, info


@st.cache_data(show_spinner="Loading features from utils.py ...")
def load_reference_features():
    """Optional: engineered features of the test customers (needs utils.py + data/)."""
    import sys

    sys.path.insert(0, str(PROJECT_DIR / "src"))
    import utils  # noqa: WPS433

    _, test_fe = utils.load_features()
    return test_fe


def risk_label(p, thr):
    if p >= thr:
        return "🔴 High"
    if p >= thr * 0.5:
        return "🟠 Medium"
    return "🟢 Low"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📊 Customer Model")
page = st.sidebar.radio(
    "Page",
    ["Single customer", "Batch (CSV)", "Customer from dataset", "Model info", "EDA charts"],
)

if page == "EDA charts":
    render_eda()
    st.stop()

try:
    model, info = load_model()
except Exception as e:  # noqa: BLE001
    st.error(
        "Could not load the model. Run the last cells of 04_Modeling.ipynb first so that "
        "`models/champion/model.joblib` and `models/champion/info.json` exist.\n\n" f"Details: {e}"
    )
    st.stop()

INPUT_COLS = info["input_columns"]
THRESHOLD = float(info["threshold_best_f1"])

THRESHOLD = st.sidebar.slider(
    "Decision threshold",
    0.0,
    1.0,
    THRESHOLD,
    0.01,
    help="Default = best-F1 threshold found on out-of-fold predictions.",
)
st.sidebar.caption(f"Model: **{info['model']}**  \nTrained on {info['trained_on_rows']:,} rows")


def show_result(p):
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of target = 1", f"{p:.1%}")
    c2.metric("Prediction", "1 (positive)" if p >= THRESHOLD else "0 (negative)")
    c3.metric("Risk level", risk_label(p, THRESHOLD))
    st.progress(float(min(max(p, 0), 1)))


# ---------------------------------------------------------------- pages
if page == "Single customer":
    st.title("Single customer prediction")
    st.caption(
        "Fill what you know. Any field left empty is treated as missing, and the model's "
        "imputers handle it exactly as during training."
    )

    values = {}
    with st.form("single"):
        cols = st.columns(3)
        for i, col in enumerate(INPUT_COLS):
            box = cols[i % 3]
            if col in DROP_COLS:
                values[col] = None
            elif col in ORDINAL_COLS:
                values[col] = box.selectbox(col, [None] + TIER_ORDER, index=0)
            elif col in NOMINAL_COLS:
                txt = box.text_input(col, value="", help="Leave empty for missing")
                values[col] = txt.strip() or None
            else:
                txt = box.text_input(col, value="", help="Number. Leave empty for missing")
                try:
                    values[col] = float(txt) if txt.strip() else np.nan
                except ValueError:
                    box.error("numbers only")
                    values[col] = np.nan
        go = st.form_submit_button("Predict", type="primary")

    if go:
        row = pd.DataFrame([values])[INPUT_COLS]
        for c in INPUT_COLS:
            if c not in NOMINAL_COLS + ORDINAL_COLS + DROP_COLS:
                row[c] = pd.to_numeric(row[c], errors="coerce")
        p = float(model.predict_proba(row)[:, 1][0])
        show_result(p)

elif page == "Batch (CSV)":
    st.title("Batch prediction")
    st.caption(f"Upload a CSV that contains these {len(INPUT_COLS)} feature columns (extra columns are kept).")
    with st.expander("Expected columns"):
        st.code(", ".join(INPUT_COLS))

    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in INPUT_COLS if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            proba = model.predict_proba(df[INPUT_COLS])[:, 1]
            out = df.copy()
            out["probability"] = proba.round(6)
            out["prediction"] = (proba >= THRESHOLD).astype(int)
            out["risk"] = [risk_label(p, THRESHOLD) for p in proba]

            a, b, c = st.columns(3)
            a.metric("Rows", f"{len(out):,}")
            b.metric("Predicted positive", f"{out['prediction'].mean():.1%}")
            c.metric("Mean probability", f"{proba.mean():.1%}")

            st.bar_chart(pd.Series(proba).round(2).value_counts().sort_index())
            st.dataframe(out.sort_values("probability", ascending=False).head(1000), use_container_width=True)
            st.download_button(
                "⬇️ Download predictions",
                out.to_csv(index=False).encode(),
                "predictions.csv",
                "text/csv",
            )

elif page == "Customer from dataset":
    st.title("Look up a customer from the dataset")
    st.caption("Uses the team's `utils.load_features()` (needs utils.py and data/ in the project folder).")
    try:
        ref = load_reference_features()
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not load features from utils.py: {e}")
        st.stop()

    id_col = "customer_id" if "customer_id" in ref.columns else None
    if id_col:
        cid = st.selectbox("customer_id", ref[id_col].tolist())
        row = ref[ref[id_col] == cid]
    else:
        idx = st.number_input("row number", 0, len(ref) - 1, 0)
        row = ref.iloc[[int(idx)]]

    p = float(model.predict_proba(row[INPUT_COLS])[:, 1][0])
    show_result(p)
    with st.expander("Customer features"):
        st.dataframe(row[INPUT_COLS].T, use_container_width=True)

else:  # Model info
    st.title("Model info")
    a, b, c = st.columns(3)
    a.metric("Holdout ROC-AUC", f"{info['holdout_roc_auc']:.3f}")
    b.metric("Holdout PR-AUC", f"{info['holdout_pr_auc']:.3f}")
    c.metric("Holdout F1", f"{info['holdout_f1']:.3f}")
    st.write(
        f"**Model:** {info['model']}  \n"
        f"**CV ROC-AUC:** {info['cv_roc_auc']}  \n"
        f"**CV PR-AUC:** {info['cv_pr_auc']}  \n"
        f"**Saved on:** {info['saved_on']} (scikit-learn {info['sklearn_version']})"
    )
    cv_path = PROJECT_DIR / "reports" / "model_comparison.csv"
    if cv_path.exists():
        st.subheader("Cross-validation comparison")
        st.dataframe(pd.read_csv(cv_path), use_container_width=True)
    with st.expander("Input columns"):
        st.write(INPUT_COLS)
