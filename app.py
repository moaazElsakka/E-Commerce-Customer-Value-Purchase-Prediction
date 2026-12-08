"""
Streamlit GUI for the team pipeline model (04_Modeling.ipynb).

Put this file in the project root (next to utils.py, data/ and models/), then run:
    streamlit run app.py

Needs: models/final_model.joblib and models/model_info.json (saved by the notebook).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Model", page_icon="📊", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"

# column groups taken from the modeling notebook
TIER_ORDER = ["bronze", "silver", "gold", "platinum"]
NOMINAL_COLS = ["country_code", "fav_payment", "fav_shipping", "main_device", "main_traffic_source"]
ORDINAL_COLS = ["customer_tier"]
DROP_COLS = ["region"]


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    info = json.load(open(MODELS_DIR / "model_info.json"))
    return model, info


@st.cache_data(show_spinner="Loading features from utils.py ...")
def load_reference_features():
    """Optional: engineered features of the test customers (needs utils.py + data/)."""
    import sys

    sys.path.insert(0, str(PROJECT_DIR))
    import utils  # noqa: WPS433

    _, test_fe = utils.load_features()
    return test_fe


def risk_label(p, thr):
    if p >= thr:
        return "🔴 High"
    if p >= thr * 0.5:
        return "🟠 Medium"
    return "🟢 Low"


try:
    model, info = load_model()
except Exception as e:  # noqa: BLE001
    st.error(
        "Could not load the model. Run the last cells of 04_Modeling.ipynb first so that "
        "`models/final_model.joblib` and `models/model_info.json` exist.\n\n" f"Details: {e}"
    )
    st.stop()

INPUT_COLS = info["input_columns"]
THRESHOLD = float(info["threshold_best_f1"])

# ---------------------------------------------------------------- sidebar
st.sidebar.title("📊 Customer Model")
page = st.sidebar.radio(
    "Page",
    ["Single customer", "Batch (CSV)", "Customer from dataset", "Model info"],
)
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
    cv_path = MODELS_DIR / "cv_results.csv"
    if cv_path.exists():
        st.subheader("Cross-validation comparison")
        st.dataframe(pd.read_csv(cv_path), use_container_width=True)
    with st.expander("Input columns"):
        st.write(INPUT_COLS)
