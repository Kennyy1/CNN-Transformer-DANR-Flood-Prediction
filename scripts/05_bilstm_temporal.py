from pathlib import Path
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import random
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
)

PROJECT = Path("/home/kennycode/my_projects/flood_prediction_journal")
SEQ_DIR = PROJECT / "data" / "sequences_v2"
RESULT_DIR = PROJECT / "results" / "bilstm_v2"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

X = np.load(SEQ_DIR / "X_all_unscaled.npy").astype(np.float32)
y = np.load(SEQ_DIR / "y_all.npy").astype(np.int32)

FOLDS = ["fold1", "fold2", "fold3"]
SEEDS = [42, 123, 2026]

BATCH_SIZE = 16
MAX_EPOCHS = 150


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def scale_sequences(X_train, X_val, X_test):
    n_features = X_train.shape[-1]

    scaler = StandardScaler()

    scaler.fit(
        X_train.reshape(-1, n_features)
    )

    def transform(arr):
        shape = arr.shape
        flat = arr.reshape(-1, n_features)
        scaled = scaler.transform(flat)
        return scaled.reshape(shape).astype(np.float32)

    return (
        transform(X_train),
        transform(X_val),
        transform(X_test),
    )


def build_model(input_shape):
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(
            64,
            return_sequences=True,
        )
    )(inputs)

    x = tf.keras.layers.Dropout(0.30)(x)

    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(32)
    )(x)

    x = tf.keras.layers.Dropout(0.30)(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss="binary_crossentropy",
    )

    return model


def choose_threshold(y_true, probabilities):
    thresholds = np.arange(0.10, 0.91, 0.05)

    candidates = []

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        candidates.append({
            "threshold": float(threshold),
            "f1": f1_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0,
            ),
        })

    best = max(
        candidates,
        key=lambda z: (
            z["f1"],
            z["recall"],
            z["precision"],
            -abs(z["threshold"] - 0.5),
        ),
    )

    return best["threshold"]


def calculate_metrics(y_true, probability, threshold):
    prediction = (
        probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else np.nan
    )

    return {
        "precision": precision_score(
            y_true,
            prediction,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            prediction,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            prediction,
            zero_division=0,
        ),
        "pr_auc": average_precision_score(
            y_true,
            probability,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probability,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            prediction,
        ),
        "specificity": specificity,
        "mcc": matthews_corrcoef(
            y_true,
            prediction,
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


run_results = []
prediction_rows = []

print("=" * 100)
print("FLOOD PREDICTION JOURNAL - STAGE 4B BiLSTM")
print("=" * 100)

for fold in FOLDS:

    train_idx = np.load(
        SEQ_DIR / f"{fold}_train_indices.npy"
    )
    val_idx = np.load(
        SEQ_DIR / f"{fold}_val_indices.npy"
    )
    test_idx = np.load(
        SEQ_DIR / f"{fold}_test_indices.npy"
    )

    X_train_raw = X[train_idx]
    X_val_raw = X[val_idx]
    X_test_raw = X[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    X_train, X_val, X_test = scale_sequences(
        X_train_raw,
        X_val_raw,
        X_test_raw,
    )

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())

    class_weight = {
        0: len(y_train) / (2.0 * negative),
        1: len(y_train) / (2.0 * positive),
    }

    for seed in SEEDS:

        tf.keras.backend.clear_session()
        set_seed(seed)

        model = build_model(
            input_shape=X_train.shape[1:]
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True,
                min_delta=1e-4,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=0,
            ),
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,
        )

        val_prob = model.predict(
            X_val,
            verbose=0,
        ).reshape(-1)

        threshold = choose_threshold(
            y_val,
            val_prob,
        )

        test_prob = model.predict(
            X_test,
            verbose=0,
        ).reshape(-1)

        result = calculate_metrics(
            y_test,
            test_prob,
            threshold,
        )

        result.update({
            "fold": fold,
            "seed": seed,
            "threshold": threshold,
            "epochs": len(history.history["loss"]),
            "train_n": len(train_idx),
            "train_floods": positive,
            "validation_n": len(val_idx),
            "validation_floods": int(y_val.sum()),
            "test_n": len(test_idx),
            "test_floods": int(y_test.sum()),
        })

        run_results.append(result)

        for idx, probability in zip(
            test_idx,
            test_prob,
        ):
            prediction_rows.append({
                "fold": fold,
                "seed": seed,
                "sequence_index": int(idx),
                "y_true": int(y[idx]),
                "probability": float(probability),
                "threshold": float(threshold),
                "prediction": int(
                    probability >= threshold
                ),
            })

        print(
            f"{fold} | seed={seed} | "
            f"epochs={result['epochs']} | "
            f"threshold={threshold:.2f} | "
            f"F1={result['f1']:.3f} | "
            f"Recall={result['recall']:.3f} | "
            f"PR-AUC={result['pr_auc']:.3f} | "
            f"ROC-AUC={result['roc_auc']:.3f}"
        )


results = pd.DataFrame(run_results)

results.to_csv(
    RESULT_DIR / "bilstm_run_results.csv",
    index=False,
)

predictions = pd.DataFrame(prediction_rows)

predictions.to_csv(
    RESULT_DIR / "bilstm_predictions.csv",
    index=False,
)

metric_columns = [
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "balanced_accuracy",
    "specificity",
    "mcc",
]

summary = (
    results
    .groupby("fold")[metric_columns]
    .agg(["mean", "std"])
)

summary.to_csv(
    RESULT_DIR / "bilstm_fold_summary.csv"
)

print("\n" + "=" * 100)
print("MEAN PERFORMANCE ACROSS SEEDS BY FOLD")
print("=" * 100)

for fold in FOLDS:
    r = results[results["fold"] == fold]

    print(
        f"{fold}: "
        f"F1={r['f1'].mean():.3f} +/- {r['f1'].std():.3f}, "
        f"Recall={r['recall'].mean():.3f} +/- {r['recall'].std():.3f}, "
        f"PR-AUC={r['pr_auc'].mean():.3f} +/- {r['pr_auc'].std():.3f}, "
        f"ROC-AUC={r['roc_auc'].mean():.3f} +/- {r['roc_auc'].std():.3f}"
    )

print("\n" + "=" * 100)
print("OVERALL RUN-LEVEL SUMMARY")
print("=" * 100)

for metric in metric_columns:
    print(
        f"{metric:20s}: "
        f"{results[metric].mean():.3f} "
        f"+/- {results[metric].std():.3f}"
    )

print("\nSaved results to:", RESULT_DIR)
print("STAGE 4B COMPLETED SUCCESSFULLY")
