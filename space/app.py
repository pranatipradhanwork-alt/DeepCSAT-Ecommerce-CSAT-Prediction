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


# ------------------------------------------------------------------ HTML pieces
STAR_COLORS = ["#E5484D", "#F76B15", "#FFB224", "#46A758", "#30A46C"]


def result_card(p: np.ndarray, exp: float) -> str:
    risk = float(p[:2].sum())
    at_risk = risk >= THRESHOLD
    top = int(p.argmax()) + 1
    stars = "".join(
        f'<span style="color:{STAR_COLORS[top-1] if k <= top else "#DDDDE3"}">★</span>' for k in range(1, 6)
    )
    badge = (
        '<span class="dc-badge dc-badge-risk">At-risk · follow up</span>' if at_risk
        else '<span class="dc-badge dc-badge-ok">Likely satisfied</span>'
    )
    advice = (
        "Route to a supervisor for a call-back before the survey goes out."
        if at_risk else "No action needed — keep the current handling."
    )
    bars = "".join(
        f"""<div class="dc-bar-row"><span>CSAT {k}</span>
        <div class="dc-bar"><div style="width:{p[k-1]*100:.1f}%;background:{STAR_COLORS[k-1]}"></div></div>
        <b>{p[k-1]:.0%}</b></div>"""
        for k in range(5, 0, -1)
    )
    gauge = min(risk, 1.0) * 100
    return f"""
<div class="dc-result {'dc-result-risk' if at_risk else 'dc-result-ok'}">
  <div class="dc-result-top">
    <div>
      <div class="dc-eyebrow">Predicted CSAT</div>
      <div class="dc-score">{top}<small>/5</small></div>
      <div class="dc-stars">{stars}</div>
    </div>
    <div class="dc-right">{badge}
      <div class="dc-exp">Expected score <b>{exp:.2f}</b></div>
    </div>
  </div>
  <div class="dc-eyebrow" style="margin-top:18px">Dissatisfaction risk (CSAT ≤ 2)</div>
  <div class="dc-gauge"><div style="width:{gauge:.1f}%"></div><i style="left:{THRESHOLD*100:.1f}%"></i></div>
  <div class="dc-gauge-legend"><b>{risk:.0%}</b><span>follow-up threshold {THRESHOLD:.0%}</span></div>
  <p class="dc-advice">{advice}</p>
  <div class="dc-eyebrow" style="margin-top:14px">Probability of each score</div>
  {bars}
</div>"""


HEADER = f"""
<div class="dc-nav">
  <div class="dc-logo"><span>D</span>DeepCSAT</div>
  <div class="dc-nav-links">
    <a href="https://github.com/pranatipradhanwork-alt/DeepCSAT-Ecommerce-CSAT-Prediction" target="_blank">GitHub ↗</a>
  </div>
</div>
<div class="dc-hero">
  <div class="dc-hero-text">
    <div class="dc-pill">Deep learning · Customer experience</div>
    <h1>Know how a customer feels <em>before</em> the survey arrives.</h1>
    <p>DeepCSAT is an artificial neural network trained on 85,907 Shopzilla support interactions.
       It predicts the CSAT score (1–5) and flags customers at risk of being dissatisfied, so support
       teams can act while there is still time.</p>
  </div>
  <div class="dc-kpis">
    <div class="dc-kpi"><b>{ANN['accuracy']:.1%}</b><span>Test accuracy</span></div>
    <div class="dc-kpi"><b>{ANN['auc_dissatisfied']:.2f}</b><span>ROC-AUC · unhappy customers</span></div>
    <div class="dc-kpi"><b>{METRICS['cv_mean']['accuracy']:.1%}</b><span>5-fold CV accuracy</span></div>
    <div class="dc-kpi"><b>4×</b><span>Unhappy-customer hit rate in top 10% risk</span></div>
  </div>
</div>
"""

CSS = """
:root, .dark { --dc-brand:#4F46E5; --dc-brand-dark:#3730A3; --dc-ink:#24242C; --dc-muted:#6B6B78; --dc-line:#E6E6EC; }
.gradio-container { width: 100% !important; max-width: 1180px !important; box-sizing: border-box !important; margin: 0 auto !important; padding: 0 20px 40px !important; }
body, .gradio-container { background:#F6F6F8 !important; }
footer { display:none !important; }
.dc-nav { display:flex; justify-content:space-between; align-items:center; padding:18px 2px; }
.dc-logo { display:flex; align-items:center; gap:10px; font-family:Manrope,Inter,sans-serif; font-weight:800 !important; font-size:20px !important; color:var(--dc-ink) !important; }
.dc-logo span { width:34px; height:34px; border-radius:10px; display:grid; place-items:center; color:#fff !important;
  background:linear-gradient(135deg,#6366F1,#4338CA); font-size:18px !important; box-shadow:0 4px 12px rgba(79,70,229,.35); }
.dc-nav-links a { color:var(--dc-muted) !important; text-decoration:none !important; font-weight:600 !important; font-size:14px !important; padding:8px 14px;
  border:1px solid var(--dc-line); border-radius:10px; background:#fff; }
.dc-nav-links a:hover { color:var(--dc-brand) !important; border-color:#C7C4F7; }
.dc-hero { display:grid; grid-template-columns: 1.25fr 1fr; gap:28px; align-items:center; padding:34px 36px; margin-bottom:18px;
  border-radius:20px; color:#fff !important; background:radial-gradient(1200px 400px at 0% 0%, #6366F1 0%, #4338CA 45%, #1E1B4B 100%);
  box-shadow:0 18px 40px rgba(49,46,129,.25); }
.dc-pill { color:#fff !important; display:inline-block; font-size:12px !important; font-weight:600 !important; letter-spacing:.02em; padding:5px 12px; border-radius:99px;
  background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); margin-bottom:14px; }
.dc-hero h1 { font-family:Manrope,Inter,sans-serif; font-size:34px !important; line-height:1.15 !important; font-weight:800 !important; margin:0 0 12px !important; color:#fff !important; }
.dc-hero h1 em { font-style:normal; color:#C7D2FE !important; }
.dc-hero p { color:#E0E7FF !important; font-size:15px !important; line-height:1.6 !important; margin:0 !important; }
.dc-kpis { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.dc-kpi { background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.18); border-radius:14px; padding:16px; }
.dc-kpi b { display:block; font-family:Manrope,Inter,sans-serif; font-size:26px !important; font-weight:800 !important; color:#fff !important; }
.dc-kpi span { font-size:12px !important; color:#C7D2FE !important; }
.dc-card { background:#fff !important; border:1px solid var(--dc-line) !important; border-radius:16px !important;
  box-shadow:0 1px 2px rgba(21,21,27,.05) !important; padding:20px !important; }
.dc-section-title { font-family:Manrope,Inter,sans-serif; font-weight:800 !important; font-size:17px !important; color:var(--dc-ink) !important; margin:0 0 2px !important; }
.dc-section-sub { color:var(--dc-muted) !important; font-size:13px !important; margin:0 0 6px !important; }
.dc-agent { font-size:13px !important; color:var(--dc-muted) !important; background:#F6F6F8; border-radius:10px; padding:10px 12px; }
.dc-agent b { color:var(--dc-ink) !important; }
#dc-predict { height:48px; font-size:15px !important; font-weight:700 !important; border-radius:12px !important;
  background:linear-gradient(135deg,#6366F1,#4338CA) !important; border:none !important; color:#fff !important;
  box-shadow:0 6px 16px rgba(79,70,229,.30) !important; }
#dc-predict:hover { filter:brightness(1.08); }
.dc-result { border-radius:16px; padding:22px; background:#fff; border:1px solid var(--dc-line); }
.dc-result-risk { border-top:5px solid #E5484D; }
.dc-result-ok { border-top:5px solid #30A46C; }
.dc-result-top { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; }
.dc-eyebrow { font-size:11px !important; text-transform:uppercase; letter-spacing:.08em; font-weight:700 !important; color:#8C8C99 !important; }
.dc-score { font-family:Manrope,Inter,sans-serif; font-size:56px !important; font-weight:800 !important; line-height:1 !important; color:var(--dc-ink) !important; margin-top:6px; }
.dc-score small { font-size:22px !important; color:#B9B9C3 !important; font-weight:700 !important; }
.dc-stars { font-size:22px !important; letter-spacing:2px; margin-top:4px; }
.dc-right { text-align:right; }
.dc-badge { display:inline-block; padding:6px 12px; border-radius:99px; font-weight:700 !important; font-size:13px !important; }
.dc-badge-risk { background:#FEECEC; color:#CD2B31 !important; }
.dc-badge-ok { background:#E9F9EE; color:#18794E !important; }
.dc-exp { margin-top:12px; color:var(--dc-muted) !important; font-size:13px !important; }
.dc-exp b { color:var(--dc-ink) !important; font-size:18px !important; margin-left:4px; }
.dc-gauge { position:relative; height:12px; border-radius:99px; background:#EEEEF1; margin-top:8px; overflow:visible; }
.dc-gauge div { height:100%; border-radius:99px; background:linear-gradient(90deg,#30A46C,#FFB224 45%,#E5484D); }
.dc-gauge i { position:absolute; top:-4px; width:2px; height:20px; background:#24242C; border-radius:2px; }
.dc-gauge-legend { display:flex; justify-content:space-between; margin-top:6px; font-size:12px !important; color:var(--dc-muted) !important; }
.dc-gauge-legend b { font-size:16px !important; color:var(--dc-ink) !important; }
.dc-advice { margin:10px 0 0 !important; padding:10px 12px; background:#F6F6F8; border-radius:10px; font-size:13px !important; color:#4E4E5A !important; }
.dc-bar-row { display:grid; grid-template-columns:56px 1fr 40px; align-items:center; gap:10px; font-size:13px !important; color:#4E4E5A !important; margin-top:8px; }
.dc-bar { height:8px; background:#EEEEF1; border-radius:99px; overflow:hidden; }
.dc-bar div { height:100%; border-radius:99px; }
.dc-bar-row b { text-align:right; color:var(--dc-ink) !important; }
.dc-empty { color:var(--dc-muted) !important; font-size:14px !important; padding:30px 10px; text-align:center; }
button[role="tab"] { font-weight:700 !important; font-size:14px !important; }
button[role="tab"][aria-selected="true"] { color:var(--dc-brand) !important; border-color:var(--dc-brand) !important; }
.dc-foot { text-align:center; color:#8C8C99 !important; font-size:12px !important; margin-top:26px; }
.dc-foot a { color:var(--dc-brand) !important; text-decoration:none !important; }
@media (max-width: 860px) {
  .dc-hero { grid-template-columns:1fr; padding:24px; }
  .dc-hero h1 { font-size:26px !important; }
  .gradio-container { padding: 0 12px 32px !important; }
  .dc-kpi b { font-size:22px !important; }
  .dc-score { font-size:46px !important; }
}
"""

THEME = gr.themes.Base(
    primary_hue="indigo", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#F6F6F8",
    block_background_fill="#FFFFFF",
    block_border_color="#E6E6EC",
    block_label_text_color="#6B6B78",
    input_background_fill="#FFFFFF",
    input_border_color="#DDDDE3",
    button_primary_background_fill="#4F46E5",
    button_primary_background_fill_hover="#4338CA",
    button_primary_text_color="#FFFFFF",
)
HEAD = '<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@700;800&display=swap" rel="stylesheet">'


# ------------------------------------------------------------------ callbacks
def predict_one(channel, category, sub, product, city, agent, hour, minutes, price, remarks):
    reported = datetime(2023, 8, 15, int(hour), 0)
    row = _row(channel, category, sub, product, city, agent, reported, minutes or 0, price or 0, remarks or "")
    probs, _ = _predict(pd.DataFrame([row]))
    card = result_card(probs[0], float(expected_score(probs)[0]))

    what_if = pd.DataFrame([{**row, "issue_responded": _fmt(reported + timedelta(minutes=m))} for m in WHAT_IF_MIN])
    wp, _ = _predict(what_if)
    curve = pd.DataFrame({"response time (hours)": [m / 60 for m in WHAT_IF_MIN],
                          "dissatisfaction risk": wp[:, :2].sum(1).round(3)})
    return card, curve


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
    stats = f"""<div class="dc-kpis" style="grid-template-columns:repeat(3,1fr)">
      <div class="dc-kpi" style="background:#fff;border-color:#E6E6EC !important"><b style="color:#24242C !important">{len(out):,}</b><span style="color:#6B6B78 !important">interactions scored</span></div>
      <div class="dc-kpi" style="background:#fff;border-color:#E6E6EC !important"><b style="color:#CD2B31 !important">{out.follow_up.mean():.1%}</b><span style="color:#6B6B78 !important">flagged for follow-up</span></div>
      <div class="dc-kpi" style="background:#fff;border-color:#E6E6EC !important"><b style="color:#4F46E5 !important">{out.expected_score.mean():.2f}</b><span style="color:#6B6B78 !important">average expected CSAT</span></div>
    </div>"""
    return stats, out[show].head(200), str(path)


def update_subcats(category, current):
    subs = OPTS["subcats"][category]
    return gr.Dropdown(choices=subs, value=current if current in subs else subs[0])


def agent_info(agent):
    i = OPTS["agents"][agent]
    return (f'<div class="dc-agent">Supervisor <b>{i["Supervisor"]}</b> · Manager <b>{i["Manager"]}</b> · '
            f'Tenure <b>{i["Tenure Bucket"]}</b> · Shift <b>{i["Agent Shift"]}</b></div>')


def section(title: str, sub: str) -> str:
    return f'<div class="dc-section-title">{title}</div><div class="dc-section-sub">{sub}</div>'


# ------------------------------------------------------------------ layout
with gr.Blocks(title="DeepCSAT · Customer Satisfaction Prediction") as demo:
    gr.HTML(HEADER)
    with gr.Tab("Predict"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=11, elem_classes="dc-card"):
                gr.HTML(section("Support interaction", "Describe the ticket — the model reads the same fields the "
                                                       "support system records."))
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
                info = gr.HTML(agent_info(AGENTS[0]))
                with gr.Row():
                    hour = gr.Slider(0, 23, value=11, step=1, label="Hour reported")
                    minutes = gr.Number(10, label="Response time (min)", minimum=0, maximum=6000)
                    price = gr.Number(0, label="Item price (0 = unknown)", minimum=0)
                remarks = gr.Textbox(label="Customer remarks (optional)", lines=2,
                                     placeholder="e.g. Refund not received yet, very poor service")
                btn = gr.Button("Predict satisfaction", elem_id="dc-predict")
                gr.Examples(
                    [["Inbound", "Returns", "Reverse Pickup Enquiry", "Unknown", "Unknown", AGENTS[0], 11, 3, 0,
                      "Thank you, very quick and helpful"],
                     ["Email", "Refund Related", "Refund Enquiry", "Unknown", "Unknown", AGENTS[0], 22, 900, 0,
                      "Refund not received yet, very poor service"]],
                    [channel, category, sub, product, city, agent, hour, minutes, price, remarks],
                    label="Try an example: a happy and an unhappy customer",
                )
            with gr.Column(scale=10):
                card = gr.HTML('<div class="dc-result dc-empty">Run a prediction to see the result.</div>')
                with gr.Column(elem_classes="dc-card"):
                    gr.HTML(section("What if we replied faster?", "Predicted risk for the same ticket at different "
                                                                  "response times."))
                    curve = gr.LinePlot(x="response time (hours)", y="dissatisfaction risk", height=230, show_label=False)
        inputs = [channel, category, sub, product, city, agent, hour, minutes, price, remarks]
        category.change(update_subcats, [category, sub], sub)
        agent.change(agent_info, agent, info)
        btn.click(predict_one, inputs, [card, curve])
        demo.load(predict_one, inputs, [card, curve])

    with gr.Tab("Batch scoring"):
        with gr.Column(elem_classes="dc-card"):
            gr.HTML(section("Score a whole day of tickets", "Upload a CSV with the Shopzilla columns "
                            "(CSAT Score optional) — or leave it empty to try 500 sample rows."))
            up = gr.File(label="CSV file", file_types=[".csv"])
            go = gr.Button("Score tickets", variant="primary")
        stats = gr.HTML()
        with gr.Column(elem_classes="dc-card"):
            table = gr.Dataframe(label="Riskiest first (top 200 shown)", wrap=True)
            dl = gr.File(label="Download all predictions")
        go.click(score_csv, up, [stats, table, dl])

    with gr.Tab("Model & insights"):
        with gr.Row():
            with gr.Column(elem_classes="dc-card"):
                gr.HTML(section("How the model works", "A multi-input artificial neural network"))
                gr.Markdown(
                    """
- **11 categorical inputs** (channel, category, agent, city …) → learned **entity embeddings**
- **14 engineered numbers** (response time, hour, order age, remark sentiment …) → normalisation
- **Customer remarks** → text embedding → average pooling
- Joined → **Dense 256 → 128 → 64** with BatchNorm, ReLU and Dropout → **softmax over CSAT 1–5**
- Trained with Adam, batches of 512, learning-rate reduction and early stopping
"""
                )
            with gr.Column(elem_classes="dc-card"):
                gr.HTML(section("What drives satisfaction", "Findings from the data and the model"))
                gr.Markdown(
                    """
- **Speed matters most:** replies within 5 min average CSAT 4.5; after 12 h it drops to 3.7
- **Email** support scores lowest — move urgent refund / cancellation cases to calls
- **New agents** (on-job training) score lowest — pair them with seniors on tough tickets
- **Negative words** in remarks (“not”, “refund”, “delay”) are the strongest early warning
"""
                )
        with gr.Row():
            with gr.Column(elem_classes="dc-card"):
                gr.Image(str(FIG / "drivers.png"), show_label=False, buttons=[])
            with gr.Column(elem_classes="dc-card"):
                gr.Image(str(FIG / "importance.png"), show_label=False, buttons=[])
        with gr.Column(elem_classes="dc-card"):
            gr.Image(str(FIG / "evaluation.png"), show_label=False, buttons=[])

    gr.HTML('<div class="dc-foot">DeepCSAT · TensorFlow / Keras ANN · '
            '<a href="https://github.com/pranatipradhanwork-alt/DeepCSAT-Ecommerce-CSAT-Prediction" '
            'target="_blank">Source on GitHub</a></div>')

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=[])
