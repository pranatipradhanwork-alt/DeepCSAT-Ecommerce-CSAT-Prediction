"""Multi-input ANN for CSAT prediction.

Architecture (one model, three branches joined together):
  * categorical branch - every categorical column -> StringLookup -> Embedding
    (entity embeddings: an agent or sub-category becomes a small learned vector,
    far smaller than one-hot for 1,371 agents / 1,782 cities)
  * numeric branch     - engineered numbers -> Normalization
  * text branch        - Customer Remarks -> TextVectorization -> Embedding ->
    average pooling (a light bag-of-words embedding)
  -> concatenate -> Dense(256) -> BN -> Dropout -> Dense(128) -> BN -> Dropout
  -> Dense(64) -> softmax over the 5 CSAT classes

Preprocessing layers live inside the model, so the saved .keras file accepts
raw strings and numbers - nothing else has to be shipped for deployment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .features import CATEGORICAL, NUMERIC, TEXT, input_name

NUM_CLASSES = 5


def embedding_dim(n_categories: int) -> int:
    """Common rule of thumb: min(50, round(1.6 * n^0.56))."""
    return int(min(50, max(2, round(1.6 * n_categories ** 0.56))))


def build_model(
    train_df: pd.DataFrame,
    hidden: tuple[int, ...] = (256, 128, 64),
    dropout: float = 0.3,
    l2: float = 1e-5,
    text_tokens: int = 8000,
    text_len: int = 40,
    text_dim: int = 32,
    min_count: int = 5,
    learning_rate: float = 1e-3,
) -> keras.Model:
    inputs, encoded = {}, []
    reg = keras.regularizers.l2(l2)

    # Categorical branch.
    for col in CATEGORICAL:
        name = input_name(col)
        inp = keras.Input(shape=(1,), dtype=tf.string, name=name)
        counts = train_df[col].value_counts()
        vocab = counts[counts >= min_count].index.tolist()  # rare -> OOV bucket
        lookup = layers.StringLookup(vocabulary=vocab, num_oov_indices=1, name=f"{name}_lookup")
        dim = embedding_dim(len(vocab) + 1)
        emb = layers.Embedding(len(vocab) + 1, dim, embeddings_regularizer=reg, name=f"{name}_emb")
        encoded.append(layers.Flatten()(emb(lookup(inp))))
        inputs[name] = inp

    # Numeric branch.
    num_in = keras.Input(shape=(len(NUMERIC),), dtype=tf.float32, name="numeric")
    norm = layers.Normalization(name="numeric_norm")
    norm.adapt(train_df[NUMERIC].to_numpy(dtype="float32"))
    encoded.append(norm(num_in))
    inputs["numeric"] = num_in

    # Text branch.
    txt_in = keras.Input(shape=(1,), dtype=tf.string, name="remarks")
    vec = layers.TextVectorization(
        max_tokens=text_tokens, output_sequence_length=text_len,
        standardize=None, name="remarks_vectorizer",
    )
    vec.adapt(train_df[TEXT].to_numpy().astype(str))
    x_txt = layers.Embedding(text_tokens, text_dim, mask_zero=True, name="remarks_emb")(vec(txt_in))
    x_txt = layers.GlobalAveragePooling1D(name="remarks_pool")(x_txt)
    encoded.append(x_txt)
    inputs["remarks"] = txt_in

    # Shared dense trunk.
    x = layers.Concatenate(name="all_features")(encoded)
    for i, units in enumerate(hidden):
        x = layers.Dense(units, kernel_regularizer=reg, name=f"dense_{i+1}")(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_{i+1}")(x)
        if i < len(hidden) - 1:
            x = layers.Dropout(dropout, name=f"dropout_{i+1}")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="csat_probs")(x)

    model = keras.Model(inputs, out, name="csat_ann")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def callbacks(patience: int = 4) -> list[keras.callbacks.Callback]:
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]


def balanced_class_weights(y: np.ndarray, power: float = 0.5) -> dict[int, float]:
    """Inverse-frequency weights, softened by `power` (0 = none, 1 = full).

    CSAT 5 is 69% of rows and CSAT 2 only 1.5%; full balancing hurts overall
    accuracy badly, so a square-root compromise is used.
    """
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(float)
    w = (counts.sum() / (NUM_CLASSES * counts)) ** power
    return {i: float(v) for i, v in enumerate(w / w.mean())}


def expected_score(probs: np.ndarray) -> np.ndarray:
    """Probability-weighted CSAT (1-5) - a smooth score for dashboards/MAE."""
    return probs @ np.arange(1, NUM_CLASSES + 1)


def make_dataset(
    inputs: dict[str, np.ndarray],
    y: np.ndarray | None = None,
    class_weight: dict[int, float] | None = None,
    batch_size: int = 512,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """tf.data pipeline: batching + prefetch; class weights become sample weights."""
    feats = {k: tf.constant(v.astype(str) if v.dtype == object else v) for k, v in inputs.items()}
    if y is None:
        ds = tf.data.Dataset.from_tensor_slices(feats)
    elif class_weight is None:
        ds = tf.data.Dataset.from_tensor_slices((feats, y))
    else:
        w = np.vectorize(class_weight.get)(y).astype("float32")
        ds = tf.data.Dataset.from_tensor_slices((feats, y, w))
    if shuffle:
        ds = ds.shuffle(len(next(iter(inputs.values()))), seed=seed)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
