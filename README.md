# DeepCSAT: E-commerce Customer Satisfaction Score Prediction

This project predicts the **Customer Satisfaction (CSAT) score (1–5)** for an e-commerce customer-service
interaction with an Artificial Neural Network. It also flags customers who are likely to be
**dissatisfied (CSAT ≤ 2)**, so the support team can follow up before the customer leaves.

**Stack:** Python · pandas · scikit-learn · TensorFlow / Keras · Streamlit. Everything runs locally in VS Code on a MacBook Air M2.

| | |
|---|---|
| Live app | https://huggingface.co/spaces/pranatipradhan123/DeepCSAT |
| Notebook | [`notebooks/CSAT_ANN_Shopzilla.ipynb`](notebooks/CSAT_ANN_Shopzilla.ipynb) |
| App | [`app/streamlit_app.py`](app/streamlit_app.py) |

## Results (held-out test set, 12,887 interactions)

| Model | Accuracy | Macro-F1 | MAE (expected score) | ROC-AUC, CSAT ≤ 2 |
|---|---|---|---|---|
| Always predict 5 (baseline) | 69.4% | 0.164 | 1.05 | 0.500 |
| Logistic regression (one-hot + TF-IDF) | 39.6% | 0.261 | 1.36 | 0.782 |
| **ANN (multi-input, embeddings)** | **72.6%** | **0.262** | **0.82** | **0.820** |
| ANN, 5-fold cross-validation (mean) | 72.8% ± 0.2 | 0.264 | 0.82 | 0.812 ± 0.006 |

- **Risk ranking:** among the 10% of interactions the model rates riskiest, 60% are truly dissatisfied,
  against a base rate of 14.6%. That 10% contains 41% of all unhappy customers.
- **Follow-up flag:** the threshold is tuned on the validation set. On the test set it flags 12% of
  interactions with 55% precision and 46% recall.
- **Training cost:** about 10 seconds on a laptop CPU, stopped early after 8 epochs. The model has 444k parameters.

## Dataset

The data covers 85,907 Shopzilla support interactions from August 2023, with 20 columns: channel,
category and sub-category, customer remarks, order and issue timestamps, city, product, price, agent,
supervisor, manager, tenure, shift and CSAT score. The file is in `data/`.

The target is imbalanced: 69% of customers gave 5, 13% gave 1, 13% gave 4, 3% gave 3 and 1.5% gave 2.

## Pipeline

### 1. Data integrity and cleaning (`src/features.py`)
- The data has no duplicate rows or IDs. `Unique id` and `Order_id` are dropped because they are only
  identifiers. `connected_handling_time` is dropped because it is 99.7% empty.
- Order details exist for only about 20% of rows, so they are kept with a "has order details" flag, and missing
  categories become `"Unknown"`.
- **Fixed a timestamp bug:** 3.6% of rows had negative response times, as low as −1,437 minutes. These
  replies were sent after midnight but stamped with the previous day's date, so one day is added back.

### 2. Feature engineering
- **Response time** as minutes (log-scaled) and as buckets: ≤5m, 5–30m, 30m–2h, 2–12h, >12h.
- **Time features:** the hour the issue was reported, the day of the week, the hour of the response, and the gap until the survey.
- **Order features:** days between the order and the complaint, log of the item price, and the order-details flag.
- **Text features from the remarks:** cleaned text, word count, counts of `!` and `?`, hits on positive and
  negative word lists, and a learned text embedding.

### 3. Preprocessing (inside the model)
`StringLookup` turns each category into an index (values seen fewer than 5 times share one "unknown"
bucket), `Normalization` scales the numbers, and `TextVectorization` turns the remarks into tokens. Because
these steps are part of the model, the saved `.keras` file accepts raw values, and the app needs no extra
preprocessing files.

### 4. ANN architecture (`src/model.py`)
```
11 categorical inputs ─ StringLookup ─ Embedding (≈1.6·n^0.56 dims) ─┐
14 numeric inputs ───── Normalization ────────────────────────────────┼─ Concatenate
Customer Remarks ────── TextVectorization ─ Embedding(32) ─ AvgPool ──┘     │
                         Dense 256 → BatchNorm → ReLU → Dropout 0.3
                         Dense 128 → BatchNorm → ReLU → Dropout 0.3
                         Dense  64 → BatchNorm → ReLU
                         Dense   5 → Softmax   P(CSAT = 1…5)
```
- **Entity embeddings** give each of the 1,371 agents and 1,782 cities a small learned vector, instead of
  thousands of sparse one-hot columns.
- **The softmax** gives a probability for each score. From those come an *expected score* (Σ p·k) and a
  *risk* score, P(CSAT ≤ 2).

### 5. Training and optimisation
- Mini-batches of 512 through a `tf.data` pipeline (shuffle, batch, prefetch), with the Adam optimiser.
- `ReduceLROnPlateau` halves the learning rate when validation loss stalls, and `EarlyStopping` (patience 4)
  restores the best weights. L2 regularisation and dropout limit overfitting.
- **Tuning grid:** class weights (none, square-root, full), dropout and L2 strength, network width, and the
  minimum count for a category. The unweighted model scored best on accuracy, MAE and AUC. Class
  imbalance is handled afterwards with the tuned risk threshold.

### 6. Validation
The data is split 70/15/15 (train/validation/test), stratified by CSAT score, and the model is also checked
with 5-fold stratified cross-validation. Metrics: accuracy, macro and weighted F1, MAE of the expected
score, ROC-AUC for dissatisfied customers, and precision and recall of the follow-up flag.

### 7. Interpretability
Permutation importance shuffles one feature at a time and measures how much worse the model gets at
spotting unhappy customers. The most important features are the **customer remarks text**,
**positive-word hits** and **response time**, followed by **agent** and **sub-category**.

## Business insights
1. **Respond faster.** Replies within 5 minutes average CSAT 4.5, while replies after 12 hours fall to
   about 3.7. Predicted risk rises from 9% to 30% across those response-time buckets.
2. **Email has the lowest satisfaction.** Urgent cancellation and refund issues should go to calls or chat instead.
3. **Agents in on-job training score lowest.** Pair them with senior agents for refund and cancellation tickets.
4. **Negative words in remarks** ("not", "refund", "delay") predict unhappiness strongly. Customers with
   2 or more negative words average CSAT 2.4.
5. **Call back the riskiest 10% each day.** That list contains 4× the base rate of unhappy customers.

## The app (local deployment)
The app has three tabs:
- **Predict one interaction:** enter the interaction details to see the likely score, the expected score
  and the risk, plus a *what-if* chart of risk against response time.
- **Score a CSV:** score many interactions at once, sort them by risk and download the predictions.
- **Model & insights:** metrics and charts.

## Online deployment (Hugging Face Spaces, free CPU)
The `space/` folder is the whole Space: `app.py` (a Gradio version of the app), `requirements.txt` and a
`README.md` with the Space settings (Gradio SDK, Python 3.12). When the Space starts, `app.py` downloads the
trained model and `src/` from this GitHub repo, so the Space stays small. To update the live app, push to
GitHub and **restart** the Space. `deploy/Dockerfile` is an alternative for Docker hosts.

Run the Gradio app locally with `python space/app.py`, which opens http://localhost:7860.

## Run it locally
```bash
git clone <this repo> && cd csat-ann
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app/streamlit_app.py          # opens http://localhost:8501
```
To retrain, open `notebooks/CSAT_ANN_Shopzilla.ipynb` in VS Code, choose the `.venv` kernel and use **Run All**.
It takes about 3 minutes on CPU.

## Project structure
```
data/        raw dataset
src/         features.py (cleaning + feature engineering), model.py (ANN, training helpers)
notebooks/   end-to-end notebook (EDA → model → evaluation → insights)
models/      csat_ann.keras + metrics.json
app/         Streamlit app
reports/     saved figures
```

## Limitations and next steps
- The model rarely predicts the exact scores 2, 3 and 4. They are uncommon and look much like the
  neighbouring scores. The model is strongest as a **risk ranker**.
- The data covers only one month, so a time-based split wasn't possible. With more months, the model should
  be validated on future data.
- Possible improvements: pretrained sentence embeddings (for example a MiniLM model) for the remarks,
  an ordinal-regression loss, and a live dashboard on top of the app.
