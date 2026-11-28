"""Shopzilla CSAT predictor - local / cloud Streamlit app.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.features import clean, engineer, to_model_inputs  # noqa: E402
from src.model import expected_score, make_dataset  # noqa: E402

st.set_page_config(page_title="Shopzilla CSAT Predictor", page_icon="⭐", layout="wide")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(ROOT / "models" / "csat_ann.keras")


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "models" / "metrics.json").read_text())


@st.cache_data
def load_options():
    df = pd.read_csv(ROOT / "data" / "eCommerce_Customer_support_data.csv")
    agents = (
        df.groupby("Agent_name")[["Supervisor", "Manager", "Tenure Bucket", "Agent Shift"]]
        .agg(lambda s: s.mode().iat[0])
        .to_dict(orient="index")
    )
    subcats = df.groupby("category")["Sub-category"].unique().map(sorted).to_dict()
    return dict(
        channels=sorted(df["channel_name"].unique()),
        categories=sorted(df["category"].unique()),
        subcats=subcats,
        products=["Unknown"] + sorted(df["Product_category"].dropna().unique()),
        cities=["Unknown"] + df["Customer_City"].value_counts().index.tolist(),
        agents=agents,
    )


def predict(raw: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    feats = engineer(clean(raw))
    probs = load_model().predict(make_dataset(to_model_inputs(feats)), verbose=0)
    return probs, feats


def fmt_dt(d: datetime) -> str:
    return d.strftime("%d/%m/%Y %H:%M")


model = load_model()
metrics = load_metrics()
opts = load_options()
THRESHOLD = metrics["risk_threshold"]
ann = metrics["ANN (multi-input, embeddings)"]

st.title("⭐ Shopzilla CSAT Predictor")
st.caption(
    "Deep-learning ANN that predicts a customer's satisfaction score (1–5) from a support interaction "
    "and flags customers at risk of being dissatisfied (CSAT ≤ 2)."
)

tab_one, tab_batch, tab_model = st.tabs(["🔮 Predict one interaction", "📂 Score a CSV", "📊 Model & insights"])

# ---------------------------------------------------------------- single prediction
with tab_one:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Interaction details")
        c1, c2 = st.columns(2)
        channel = c1.selectbox("Channel", opts["channels"])
        category = c2.selectbox("Category", opts["categories"],
                                index=opts["categories"].index("Returns"))
        sub = c1.selectbox("Sub-category", opts["subcats"][category])
        product = c2.selectbox("Product category", opts["products"])

        agent_names = sorted(opts["agents"])
        agent = c1.selectbox("Agent", agent_names)
        info = opts["agents"][agent]
        city = c2.selectbox("Customer city", opts["cities"][:300])
        st.caption(f"Supervisor **{info['Supervisor']}** · Manager **{info['Manager']}** · "
                   f"Tenure **{info['Tenure Bucket']}** · Shift **{info['Agent Shift']}**")

        c3, c4, c5 = st.columns(3)
        day = c3.date_input("Issue reported on", date(2023, 8, 15))
        at = c4.time_input("at", time(11, 0))
        resp = c5.number_input("Response time (minutes)", 0, 6000, 10, step=5)
        price = st.number_input("Item price (0 = unknown)", 0, 200000, 0, step=100)
        remarks = st.text_area("Customer remarks (optional)", placeholder="e.g. Refund not received yet, very poor service")

    reported = datetime.combine(day, at)
    row = {
        "channel_name": channel, "category": category, "Sub-category": sub,
        "Customer Remarks": remarks or np.nan,
        "order_date_time": fmt_dt(reported - timedelta(days=7)) if price else np.nan,
        "Issue_reported at": fmt_dt(reported),
        "issue_responded": fmt_dt(reported + timedelta(minutes=int(resp))),
        "Survey_response_Date": reported.strftime("%d-%b-%y"),
        "Customer_City": np.nan if city == "Unknown" else city,
        "Product_category": np.nan if product == "Unknown" else product,
        "Item_price": price or np.nan,
        "Agent_name": agent, **info,
    }
    probs, _ = predict(pd.DataFrame([row]))
    p = probs[0]
    risk = float(p[:2].sum())

    with right:
        st.subheader("Prediction")
        m1, m2, m3 = st.columns(3)
        m1.metric("Most likely CSAT", f"{int(p.argmax()) + 1} / 5")
        m2.metric("Expected score", f"{expected_score(probs)[0]:.2f}")
        m3.metric("Dissatisfaction risk", f"{risk:.0%}")
        if risk >= THRESHOLD:
            st.error(f"⚠️ At-risk customer (risk ≥ {THRESHOLD:.0%}) — recommend a supervisor follow-up.")
        else:
            st.success("✅ Likely satisfied — no follow-up needed.")
        st.bar_chart(pd.DataFrame({"probability": p}, index=[f"CSAT {k}" for k in range(1, 6)]),
                     horizontal=True, height=220)

        st.markdown("**What if we responded faster or slower?**")
        mins = [1, 5, 15, 30, 60, 120, 360, 720, 1440]
        what_if = pd.DataFrame([{**row, "issue_responded": fmt_dt(reported + timedelta(minutes=m))} for m in mins])
        wp, _ = predict(what_if)
        st.line_chart(pd.DataFrame({"dissatisfaction risk": wp[:, :2].sum(1)},
                                   index=pd.Index([m / 60 for m in mins], name="response time (hours)")),
                      height=200)

# ---------------------------------------------------------------- batch scoring
with tab_batch:
    st.subheader("Score many interactions at once")
    st.write("Upload a CSV with the same columns as the Shopzilla dataset (the `CSAT Score` column is optional).")
    up = st.file_uploader("CSV file", type="csv")
    if up is None and st.button("Use 500 sample rows from the dataset"):
        up = ROOT / "data" / "eCommerce_Customer_support_data.csv"
    if up is not None:
        raw = pd.read_csv(up)
        if isinstance(up, Path):  # the built-in sample, not an upload
            raw = raw.sample(500, random_state=7)
        probs, feats = predict(raw)
        out = raw.loc[feats.index].copy()
        out["predicted_csat"] = probs.argmax(1) + 1
        out["expected_score"] = expected_score(probs).round(2)
        out["risk_dissatisfied"] = probs[:, :2].sum(1).round(3)
        out["follow_up"] = out["risk_dissatisfied"] >= THRESHOLD
        a, b, c = st.columns(3)
        a.metric("Interactions", f"{len(out):,}")
        b.metric("Flagged for follow-up", f"{out.follow_up.mean():.1%}")
        c.metric("Avg expected CSAT", f"{out.expected_score.mean():.2f}")
        show = ["channel_name", "category", "Sub-category", "Agent_name", "Customer Remarks",
                "predicted_csat", "expected_score", "risk_dissatisfied", "follow_up"]
        if "CSAT Score" in out:
            show.insert(5, "CSAT Score")
        st.dataframe(out.sort_values("risk_dissatisfied", ascending=False)[show], use_container_width=True)
        st.download_button("Download predictions", out.to_csv(index=False), "csat_predictions.csv", "text/csv")

# ---------------------------------------------------------------- model card
with tab_model:
    st.subheader("How good is the model?")
    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f"{ann['accuracy']:.1%}", f"{ann['accuracy'] - metrics['Majority class']['accuracy']:+.1%} vs always-5")
    b.metric("ROC-AUC (CSAT ≤ 2)", f"{ann['auc_dissatisfied']:.3f}")
    c.metric("MAE of expected score", f"{ann['mae']:.2f}")
    d.metric("5-fold CV accuracy", f"{metrics['cv_mean']['accuracy']:.1%}")
    table = pd.DataFrame({k: v for k, v in metrics.items() if isinstance(v, dict)}).T
    st.dataframe(table.style.format("{:.4f}"), use_container_width=True)
    st.markdown(
        """
**Architecture:** 11 categorical inputs → entity embeddings · 14 engineered numeric features → normalisation ·
customer remarks → text embedding → average pooling · concatenated → Dense 256-128-64 (BatchNorm, ReLU, Dropout)
→ softmax over CSAT 1–5. Trained with Adam, mini-batches of 512, learning-rate reduction and early stopping.
"""
    )
    figs = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2)
    c1.image(str(figs / "drivers.png"), caption="What drives CSAT (EDA)")
    c2.image(str(figs / "importance.png"), caption="Permutation feature importance")
    c1.image(str(figs / "evaluation.png"), caption="Confusion matrix and ROC curve")
    c2.image(str(figs / "training_curves.png"), caption="Training curves")
