from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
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
RESULT_DIR = PROJECT / "results" / "baseline_v2"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

X = np.load(SEQ_DIR / "X_all_unscaled.npy")
y = np.load(SEQ_DIR / "y_all.npy")

with open(SEQ_DIR / "fold_summary.json") as f:
    fold_summary = json.load(f)

RANDOM_STATE = 42


def metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "precision": precision_score(
            y_true, pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, pred, zero_division=0
        ),
        "pr_auc": average_precision_score(y_true, prob),
        "roc_auc": roc_auc_score(y_true, prob),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, pred
        ),
        "specificity": specificity,
        "mcc": matthews_corrcoef(y_true, pred),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_threshold(y_val, prob_val):
    thresholds = np.arange(0.10, 0.91, 0.05)

    candidates = []

    for threshold in thresholds:
        pred = (prob_val >= threshold).astype(int)

        f1 = f1_score(
            y_val,
            pred,
            zero_division=0,
        )

        recall = recall_score(
            y_val,
            pred,
            zero_division=0,
        )

        precision = precision_score(
            y_val,
            pred,
            zero_division=0,
        )

        candidates.append(
            (
                float(threshold),
                float(f1),
                float(recall),
                float(precision),
            )
        )

    # Primary criterion: validation F1.
    # Tie-break: recall, then precision, then threshold closest to 0.5.
    best = max(
        candidates,
        key=lambda z: (
            z[1],
            z[2],
            z[3],
            -abs(z[0] - 0.5),
        ),
    )

    return best[0]


rows = []
prediction_rows = []

for fold in ["fold1", "fold2", "fold3"]:

    train_idx = np.load(
        SEQ_DIR / f"{fold}_train_indices.npy"
    )
    val_idx = np.load(
        SEQ_DIR / f"{fold}_val_indices.npy"
    )
    test_idx = np.load(
        SEQ_DIR / f"{fold}_test_indices.npy"
    )

    X_train = X[train_idx]
    X_val = X[val_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    # Classical baselines use the complete six-month history
    # represented as a flattened feature vector.
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_val_flat = X_val.reshape(len(X_val), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_val_scaled = scaler.transform(X_val_flat)
    X_test_scaled = scaler.transform(X_test_flat)

    models = {
        "Dummy": DummyClassifier(
            strategy="prior"
        ),

        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    for model_name, model in models.items():

        # Scaling is harmless for RF/Dummy and keeps the
        # preprocessing interface identical across baselines.
        model.fit(X_train_scaled, y_train)

        val_prob = model.predict_proba(
            X_val_scaled
        )[:, 1]

        test_prob = model.predict_proba(
            X_test_scaled
        )[:, 1]

        # Dummy model remains at conventional threshold.
        if model_name == "Dummy":
            threshold = 0.50
        else:
            threshold = choose_threshold(
                y_val,
                val_prob,
            )

        result = metrics(
            y_test,
            test_prob,
            threshold,
        )

        result.update({
            "fold": fold,
            "model": model_name,
            "threshold": threshold,
            "train_n": len(train_idx),
            "train_floods": int(y_train.sum()),
            "validation_n": len(val_idx),
            "validation_floods": int(y_val.sum()),
            "test_n": len(test_idx),
            "test_floods": int(y_test.sum()),
        })

        rows.append(result)

        for idx, probability in zip(
            test_idx,
            test_prob,
        ):
            prediction_rows.append({
                "fold": fold,
                "model": model_name,
                "sequence_index": int(idx),
                "y_true": int(y[idx]),
                "probability": float(probability),
                "threshold": float(threshold),
                "prediction": int(
                    probability >= threshold
                ),
            })


results = pd.DataFrame(rows)

results = results[
    [
        "fold",
        "model",
        "threshold",
        "train_n",
        "train_floods",
        "validation_n",
        "validation_floods",
        "test_n",
        "test_floods",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "balanced_accuracy",
        "specificity",
        "mcc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
]

results.to_csv(
    RESULT_DIR / "baseline_fold_results.csv",
    index=False,
)

predictions = pd.DataFrame(prediction_rows)

predictions.to_csv(
    RESULT_DIR / "baseline_predictions.csv",
    index=False,
)

print("=" * 100)
print("FLOOD PREDICTION JOURNAL - STAGE 4A BASELINES")
print("=" * 100)

display_cols = [
    "fold",
    "model",
    "threshold",
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "balanced_accuracy",
    "mcc",
    "tn",
    "fp",
    "fn",
    "tp",
]

print(
    results[display_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\n" + "=" * 100)
print("AGGREGATED OUT-OF-TIME RESULTS")
print("=" * 100)

aggregate_rows = []

for model_name in results["model"].unique():

    p = predictions[
        predictions["model"] == model_name
    ].copy()

    # Predictions retain the threshold selected independently
    # within each fold.
    pred = p["prediction"].to_numpy()
    truth = p["y_true"].to_numpy()
    prob = p["probability"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        truth, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    aggregate_rows.append({
        "model": model_name,
        "n": len(p),
        "floods": int(truth.sum()),
        "precision": precision_score(
            truth, pred, zero_division=0
        ),
        "recall": recall_score(
            truth, pred, zero_division=0
        ),
        "f1": f1_score(
            truth, pred, zero_division=0
        ),
        "pr_auc": average_precision_score(
            truth, prob
        ),
        "roc_auc": roc_auc_score(
            truth, prob
        ),
        "balanced_accuracy": balanced_accuracy_score(
            truth, pred
        ),
        "specificity": specificity,
        "mcc": matthews_corrcoef(
            truth, pred
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })

aggregate = pd.DataFrame(aggregate_rows)

aggregate.to_csv(
    RESULT_DIR / "baseline_aggregate_results.csv",
    index=False,
)

print(
    aggregate.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\nSaved results to:", RESULT_DIR)
print("STAGE 4A COMPLETED SUCCESSFULLY")
