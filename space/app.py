"""DeepCSAT - Gradio app for Hugging Face Spaces (free CPU).

The Space only needs this file + requirements.txt + README.md. On first start it
downloads the trained model and the project code from the GitHub repo, so the
Space stays tiny. Run locally from the repo with:  python space/app.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

try:  # ZeroGPU Spaces refuse to start without one @spaces.GPU function.
    import spaces

    @spaces.GPU
    def _zerogpu_check() -> str:
        """Unused: the model is small and runs on CPU. Exists only for ZeroGPU."""
        return "ok"
except ImportError:  # CPU Spaces and local runs don't have the package.
    pass

REPO_RAW = "https://raw.githubusercontent.com/pranatipradhanwork-alt/DeepCSAT-Ecommerce-CSAT-Prediction/main"
NEEDED = [
    "src/__init__.py", "src/features.py", "src/model.py",
    "models/csat_ann.keras", "models/metrics.json", "models/app_options.json",
    "reports/figures/drivers.png", "reports/figures/importance.png", "reports/figures/evaluation.png",
]

HERE = Path(__file__).resolve().parent
if (HERE.parent / "src" / "features.py").exists():  # running inside the repo
    ROOT = HERE.parent
else:  # running on the Space: fetch the files from GitHub once
    ROOT = HERE / "deepcsat_files"
    for rel in NEEDED:
        dest = ROOT / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{REPO_RAW}/{rel}", dest)
sys.path.insert(0, str(ROOT))

import tensorflow as tf  # noqa: E402

from src.features import clean, engineer, to_model_inputs  # noqa: E402
from src.model import expected_score, make_dataset  # noqa: E402

MODEL = tf.keras.models.load_model(ROOT / "models" / "csat_ann.keras")
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text())
OPTS = json.loads((ROOT / "models" / "app_options.json").read_text())
THRESHOLD = METRICS["risk_threshold"]
ANN = METRICS["ANN (multi-input, embeddings)"]
AGENTS = sorted(OPTS["agents"])
FIG = ROOT / "reports" / "figures"
WHAT_IF_MIN = [1, 5, 15, 30, 60, 120, 360, 720, 1440]


def _predict(raw: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    feats = engineer(clean(raw))
    return MODEL.predict(make_dataset(to_model_inputs(feats)), verbose=0), feats


def _fmt(d: datetime) -> str:
    return d.strftime("%d/%m/%Y %H:%M")


def _row(channel, category, sub, product, city, agent, reported, minutes, price, remarks):
    info = OPTS["agents"][agent]
    return {
        "channel_name": channel, "category": category, "Sub-category": sub,
        "Customer Remarks": remarks.strip() or np.nan,
        "order_date_time": _fmt(reported - timedelta(days=7)) if price else np.nan,
        "Issue_reported at": _fmt(reported),
        "issue_responded": _fmt(reported + timedelta(minutes=int(minutes))),
        "Survey_response_Date": reported.strftime("%d-%b-%y"),
        "Customer_City": np.nan if city == "Unknown" else city,
        "Product_category": np.nan if product == "Unknown" else product,
        "Item_price": price or np.nan,
        "Agent_name": agent, **info,
    }


def predict_one(channel, category, sub, product, city, agent, hour, minutes, price, remarks):
    reported = datetime(2023, 8, 15, int(hour), 0)
    row = _row(channel, category, sub, product, city, agent, reported, minutes or 0, price or 0, remarks or "")
    probs, _ = _predict(pd.DataFrame([row]))
    p = probs[0]
    risk = float(p[:2].sum())
    verdict = (
        f"### ⚠️ At-risk customer\nDissatisfaction risk **{risk:.0%}** (threshold {THRESHOLD:.0%}) "
        "— recommend a supervisor follow-up."
        if risk >= THRESHOLD else
        f"### ✅ Likely satisfied\nDissatisfaction risk **{risk:.0%}** — no follow-up needed."
    )
    summary = (
        f"**Most likely CSAT:** {int(p.argmax()) + 1} / 5 &nbsp;·&nbsp; "
        f"**Expected score:** {expected_score(probs)[0]:.2f} / 5"
    )
    label = {f"CSAT {k}": float(p[k - 1]) for k in range(1, 6)}

    what_if = pd.DataFrame([{**row, "issue_responded": _fmt(reported + timedelta(minutes=m))} for m in WHAT_IF_MIN])
    wp, _ = _predict(what_if)
    curve = pd.DataFrame({"response time (hours)": [m / 60 for m in WHAT_IF_MIN],
                          "dissatisfaction risk": wp[:, :2].sum(1).round(3)})
    return verdict, summary, label, curve


def score_csv(file):
    if file is None:
        raw = pd.read_csv(f"{REPO_RAW}/data/eCommerce_Customer_support_data.csv").sample(500, random_state=7)
    else:
        raw = pd.read_csv(file if isinstance(file, str) else file.name)
    probs, feats = _predict(raw)
    out = raw.loc[feats.index].copy()
    out["predicted_csat"] = probs.argmax(1) + 1
    out["expected_score"] = expected_score(probs).round(2)
    out["risk_dissatisfied"] = probs[:, :2].sum(1).round(3)
    out["follow_up"] = out["risk_dissatisfied"] >= THRESHOLD
    out = out.sort_values("risk_dissatisfied", ascending=False)
    path = Path(tempfile.mkdtemp()) / "csat_predictions.csv"
    out.to_csv(path, index=False)
    show = [c for c in ["channel_name", "category", "Sub-category", "Agent_name", "Customer Remarks", "CSAT Score",
                        "predicted_csat", "expected_score", "risk_dissatisfied", "follow_up"] if c in out]
    stats = (f"**{len(out):,}** interactions · **{out.follow_up.mean():.1%}** flagged for follow-up · "
             f"average expected CSAT **{out.expected_score.mean():.2f}**")
    return stats, out[show].head(200), str(path)


def update_subcats(category, current):
    subs = OPTS["subcats"][category]
    return gr.Dropdown(choices=subs, value=current if current in subs else subs[0])


def agent_info(agent):
    i = OPTS["agents"][agent]
    return (f"Supervisor **{i['Supervisor']}** · Manager **{i['Manager']}** · "
            f"Tenure **{i['Tenure Bucket']}** · Shift **{i['Agent Shift']}**")


with gr.Blocks(title="DeepCSAT") as demo:
    gr.Markdown(
        "# ⭐ DeepCSAT: E-commerce Customer Satisfaction Prediction\n"
        "A deep-learning ANN that predicts a customer's CSAT score (1–5) from a support interaction and "
        "flags customers at risk of being dissatisfied (CSAT ≤ 2). "
        "[Code on GitHub](https://github.com/pranatipradhanwork-alt/DeepCSAT-Ecommerce-CSAT-Prediction)"
    )
    with gr.Tab("🔮 Predict one interaction"):
        with gr.Row():
            with gr.Column(scale=11):
                with gr.Row():
                    channel = gr.Dropdown(OPTS["channels"], value="Inbound", label="Channel")
                    category = gr.Dropdown(OPTS["categories"], value="Returns", label="Category")
                with gr.Row():
                    sub = gr.Dropdown(OPTS["subcats"]["Returns"], value=OPTS["subcats"]["Returns"][0],
                                      label="Sub-category", allow_custom_value=True)
                    product = gr.Dropdown(OPTS["products"], value="Unknown", label="Product category")
                with gr.Row():
                    agent = gr.Dropdown(AGENTS, value=AGENTS[0], label="Agent")
                    city = gr.Dropdown(OPTS["cities"], value="Unknown", label="Customer city")
                info = gr.Markdown(agent_info(AGENTS[0]))
                with gr.Row():
                    hour = gr.Slider(0, 23, value=11, step=1, label="Hour the issue was reported")
                    minutes = gr.Number(10, label="Response time (minutes)", minimum=0, maximum=6000)
                    price = gr.Number(0, label="Item price (0 = unknown)", minimum=0)
                remarks = gr.Textbox(label="Customer remarks (optional)", lines=2,
                                     placeholder="e.g. Refund not received yet, very poor service")
                btn = gr.Button("Predict CSAT", variant="primary")
                gr.Examples(
                    [["Inbound", "Returns", "Reverse Pickup Enquiry", "Unknown", "Unknown", AGENTS[0], 11, 3, 0,
                      "Thank you, very quick and helpful"],
                     ["Email", "Refund Related", "Refund Enquiry", "Unknown", "Unknown", AGENTS[0], 22, 900, 0,
                      "Refund not received yet, very poor service"]],
                    [channel, category, sub, product, city, agent, hour, minutes, price, remarks],
                    label="Try an example",
                )
            with gr.Column(scale=10):
                verdict = gr.Markdown()
                summary = gr.Markdown()
                probs = gr.Label(num_top_classes=5, label="Probability of each CSAT score")
                curve = gr.LinePlot(x="response time (hours)", y="dissatisfaction risk",
                                    title="What if we responded faster or slower?", height=260)
        inputs = [channel, category, sub, product, city, agent, hour, minutes, price, remarks]
        outputs = [verdict, summary, probs, curve]
        category.change(update_subcats, [category, sub], sub)
        agent.change(agent_info, agent, info)
        btn.click(predict_one, inputs, outputs)
        demo.load(predict_one, inputs, outputs)

    with gr.Tab("📂 Score a CSV"):
        gr.Markdown("Upload a CSV with the Shopzilla dataset's columns (`CSAT Score` optional), "
                    "or leave it empty and click **Score** to use 500 sample rows.")
        up = gr.File(label="CSV file", file_types=[".csv"])
        go = gr.Button("Score", variant="primary")
        stats = gr.Markdown()
        table = gr.Dataframe(label="Riskiest first (top 200 shown)", wrap=True)
        dl = gr.File(label="Download all predictions")
        go.click(score_csv, up, [stats, table, dl])

    with gr.Tab("📊 Model & insights"):
        gr.Markdown(
            f"""
| Metric (held-out test set) | Value |
|---|---|
| Accuracy | **{ANN['accuracy']:.1%}** (always-5 baseline {METRICS['Majority class']['accuracy']:.1%}) |
| ROC-AUC for dissatisfied customers (CSAT ≤ 2) | **{ANN['auc_dissatisfied']:.3f}** |
| MAE of expected score | **{ANN['mae']:.2f}** |
| 5-fold cross-validation accuracy | **{METRICS['cv_mean']['accuracy']:.1%}** |

**Architecture:** 11 categorical inputs → entity embeddings · 14 engineered numeric features → normalisation ·
customer remarks → text embedding → average pooling · concatenated → Dense 256-128-64
(BatchNorm, ReLU, Dropout) → softmax over CSAT 1–5. Trained with Adam, batches of 512,
learning-rate reduction and early stopping.
"""
        )
        with gr.Row():
            gr.Image(str(FIG / "drivers.png"), label="What drives CSAT (EDA)")
            gr.Image(str(FIG / "importance.png"), label="Permutation feature importance")
        gr.Image(str(FIG / "evaluation.png"), label="Confusion matrix and ROC curve")

if __name__ == "__main__":
    demo.launch()
