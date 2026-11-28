"""Data cleaning and feature engineering for the Shopzilla CSAT dataset.

The same functions are used by the notebook (training) and the Streamlit app
(local deployment), so a prediction in the app sees exactly the features the
model was trained on.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TARGET = "CSAT Score"

# Columns that identify a row but carry no signal (or are almost empty).
DROP_COLUMNS = ["Unique id", "Order_id", "connected_handling_time"]

# Categorical columns -> each gets its own learned embedding in the ANN.
CATEGORICAL = [
    "channel_name",
    "category",
    "Sub-category",
    "Product_category",
    "Customer_City",
    "Agent_name",
    "Supervisor",
    "Manager",
    "Tenure Bucket",
    "Agent Shift",
    "response_bucket",
]

# Numeric columns -> standardised and fed to the dense branch.
NUMERIC = [
    "response_minutes_log",
    "reported_hour",
    "reported_dayofweek",
    "responded_hour",
    "survey_lag_days",
    "order_to_report_days",
    "item_price_log",
    "has_order_details",
    "has_remarks",
    "remark_word_count",
    "remark_exclaim",
    "remark_question",
    "remark_positive_hits",
    "remark_negative_hits",
]

TEXT = "remarks_clean"

# Small hand-made word lists: a cheap, explainable sentiment signal that sits
# next to the learned text embedding.
POSITIVE_WORDS = {
    "good", "great", "excellent", "nice", "thanks", "thank", "happy", "best",
    "awesome", "super", "satisfied", "helpful", "quick", "fast", "resolved",
    "perfect", "amazing", "wonderful", "polite", "love",
}
NEGATIVE_WORDS = {
    "not", "no", "bad", "worst", "poor", "never", "delay", "delayed", "late",
    "refund", "cancel", "cancelled", "unresolved", "useless", "pathetic",
    "waste", "rude", "fraud", "wrong", "issue", "problem", "disappointed",
}

DT_FORMAT = "%d/%m/%Y %H:%M"


def clean_text(s: pd.Series) -> pd.Series:
    """Lower-case, keep letters/spaces only, collapse whitespace. Missing -> ''."""
    s = s.fillna("").astype(str).str.lower()
    s = s.str.replace(r"[^a-z\s]", " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def _word_hits(text: str, vocab: set[str]) -> int:
    return sum(w in vocab for w in text.split())


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Integrity checks: drop duplicates / ID columns, tidy strings."""
    df = df.drop_duplicates().copy()
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    for c in df.select_dtypes("object").columns:
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Build model features from a cleaned frame (works on one row too)."""
    out = df.copy()

    reported = pd.to_datetime(out["Issue_reported at"], format=DT_FORMAT, errors="coerce")
    responded = pd.to_datetime(out["issue_responded"], format=DT_FORMAT, errors="coerce")
    survey = pd.to_datetime(out["Survey_response_Date"], format="%d-%b-%y", errors="coerce")
    order = pd.to_datetime(out.get("order_date_time"), format=DT_FORMAT, errors="coerce")

    # Response time. ~3.6% of rows are negative by up to a day: the reply was
    # after midnight but stamped with the previous date. Add the missing day.
    minutes = (responded - reported).dt.total_seconds() / 60
    minutes = minutes.where(~((minutes < 0) & (minutes > -1440)), minutes + 1440)
    minutes = minutes.clip(lower=0).fillna(minutes.median() if minutes.notna().any() else 0)
    out["response_minutes"] = minutes
    out["response_minutes_log"] = np.log1p(minutes)
    out["response_bucket"] = pd.cut(
        minutes, [-1, 5, 30, 120, 720, np.inf],
        labels=["<=5m", "5-30m", "30m-2h", "2-12h", ">12h"],
    ).astype(str)

    out["reported_hour"] = reported.dt.hour.fillna(12)
    out["reported_dayofweek"] = reported.dt.dayofweek.fillna(3)
    out["responded_hour"] = responded.dt.hour.fillna(12)
    out["survey_lag_days"] = (survey - reported.dt.normalize()).dt.days.fillna(0).clip(0, 30)

    # Order details exist for only ~20% of rows: keep a flag + fill with 0.
    order_days = (reported - order).dt.days
    out["has_order_details"] = order_days.notna().astype(float)
    out["order_to_report_days"] = order_days.clip(lower=0).fillna(0)
    price = pd.to_numeric(out.get("Item_price"), errors="coerce")
    out["item_price_log"] = np.log1p(price.clip(lower=0)).fillna(0)

    # Text features from Customer Remarks.
    text = clean_text(out.get("Customer Remarks", pd.Series("", index=out.index)))
    out[TEXT] = text
    out["has_remarks"] = (text.str.len() > 0).astype(float)
    out["remark_word_count"] = np.log1p(text.str.split().str.len())
    raw = out.get("Customer Remarks", pd.Series("", index=out.index)).fillna("").astype(str)
    out["remark_exclaim"] = raw.str.count("!").clip(0, 5)
    out["remark_question"] = raw.str.count(r"\?").clip(0, 5)
    out["remark_positive_hits"] = text.map(lambda t: _word_hits(t, POSITIVE_WORDS))
    out["remark_negative_hits"] = text.map(lambda t: _word_hits(t, NEGATIVE_WORDS))
    # Empty remarks get a placeholder token: an all-padding sequence would be
    # fully masked and average pooling would divide by zero (NaN loss).
    out[TEXT] = text.where(text.str.len() > 0, "noremark")

    for c in CATEGORICAL:
        out[c] = out[c].fillna("Unknown").astype(str)
    for c in NUMERIC:
        out[c] = out[c].astype("float32")
    return out


def to_model_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Dict of arrays keyed by model input name."""
    inputs = {_input_name(c): df[c].astype(str).to_numpy(dtype=str)[:, None] for c in CATEGORICAL}
    inputs["numeric"] = df[NUMERIC].to_numpy(dtype="float32")
    inputs["remarks"] = df[TEXT].astype(str).to_numpy(dtype=str)[:, None]
    return inputs


def _input_name(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")


input_name = _input_name
