from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_DIR = Path("/home/kennycode/my_projects/flood_prediction_journal")
DATA_FILE = PROJECT_DIR / "data" / "monthly_weather_flood_v2.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "sequences_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 6

FEATURES = [
    "tempmax",
    "tempmin",
    "temp",
    "humidity",
    "precip",
    "precipprob",
    "precipcover",
    "cloudcover",
    "month_sin",
    "month_cos",
    "precip_lag_1",
    "precip_lag_2",
    "precip_3month_sum",
    "precip_6month_sum",
]

TEST_FOLDS = {
    "fold1": ("2018-01", "2019-12"),
    "fold2": ("2020-01", "2021-12"),
    "fold3": ("2022-01", "2023-12"),
}

print("=" * 72)
print("FLOOD PREDICTION JOURNAL - STAGE 3 SEQUENCE CONSTRUCTION")
print("=" * 72)

df = pd.read_csv(DATA_FILE)

missing_columns = [c for c in FEATURES if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing feature columns: {missing_columns}")

df["period"] = pd.PeriodIndex(df["YM"], freq="M")

X = []
y = []
target_months = []
input_start_months = []
input_end_months = []

for t in range(LOOKBACK - 1, len(df) - 1):

    window = df.iloc[t - LOOKBACK + 1:t + 1]

    # A sequence is eligible only when every model feature is available.
    if window[FEATURES].isna().any().any():
        continue

    target_row = df.iloc[t + 1]

    X.append(window[FEATURES].to_numpy(dtype=np.float32))
    y.append(int(target_row["flood_label"]))

    input_start_months.append(window.iloc[0]["YM"])
    input_end_months.append(window.iloc[-1]["YM"])
    target_months.append(target_row["YM"])

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int64)
target_months = np.asarray(target_months)
input_start_months = np.asarray(input_start_months)
input_end_months = np.asarray(input_end_months)

print(f"\nSequence tensor shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Features per month: {X.shape[2]}")
print(f"Lookback months: {X.shape[1]}")
print(f"Flood targets: {int(y.sum())}")
print(f"Non-flood targets: {int((y == 0).sum())}")
print(f"First target: {target_months[0]}")
print(f"Last target: {target_months[-1]}")

if X.shape != (171, 6, len(FEATURES)):
    raise ValueError(
        f"Unexpected sequence shape: {X.shape}. "
        f"Expected (171, 6, {len(FEATURES)})."
    )

if int(y.sum()) != 27:
    raise ValueError(
        f"Unexpected flood target count: {int(y.sum())}. Expected 27."
    )

# ------------------------------------------------------------
# Save complete unscaled chronological sequence dataset
# ------------------------------------------------------------

np.save(OUTPUT_DIR / "X_all_unscaled.npy", X)
np.save(OUTPUT_DIR / "y_all.npy", y)

metadata = pd.DataFrame({
    "sequence_id": np.arange(len(y)),
    "input_start": input_start_months,
    "input_end": input_end_months,
    "target_month": target_months,
    "target": y,
})

metadata.to_csv(
    OUTPUT_DIR / "sequence_metadata.csv",
    index=False,
)

# ------------------------------------------------------------
# Define chronological expanding-window folds
# ------------------------------------------------------------

fold_summary = {}

target_periods = pd.PeriodIndex(target_months, freq="M")

for fold_name, (test_start, test_end) in TEST_FOLDS.items():

    start = pd.Period(test_start, freq="M")
    end = pd.Period(test_end, freq="M")

    test_mask = (
        (target_periods >= start)
        & (target_periods <= end)
    )

    train_history_mask = target_periods < start

    train_indices = np.where(train_history_mask)[0]
    test_indices = np.where(test_mask)[0]

    if len(train_indices) == 0 or len(test_indices) == 0:
        raise ValueError(f"{fold_name}: empty train or test set.")

    # --------------------------------------------------------
    # Validation = final 24 months of pre-test history.
    #
    # This preserves chronology:
    # earlier history -> training
    # latest pre-test history -> validation
    # future period -> test
    # --------------------------------------------------------

    pretest_periods = target_periods[train_indices]

    validation_start = start - 24

    val_local_mask = pretest_periods >= validation_start

    val_indices = train_indices[val_local_mask]
    final_train_indices = train_indices[~val_local_mask]

    if len(final_train_indices) == 0:
        raise ValueError(f"{fold_name}: training set became empty.")

    if len(val_indices) == 0:
        raise ValueError(f"{fold_name}: validation set is empty.")

    # Explicit chronology assertions.
    train_periods = target_periods[final_train_indices]
    val_periods = target_periods[val_indices]
    test_periods = target_periods[test_indices]

    if not (
        train_periods.max()
        < val_periods.min()
        <= val_periods.max()
        < test_periods.min()
    ):
        raise ValueError(
            f"{fold_name}: temporal ordering violation."
        )

    np.save(
        OUTPUT_DIR / f"{fold_name}_train_indices.npy",
        final_train_indices,
    )

    np.save(
        OUTPUT_DIR / f"{fold_name}_val_indices.npy",
        val_indices,
    )

    np.save(
        OUTPUT_DIR / f"{fold_name}_test_indices.npy",
        test_indices,
    )

    fold_summary[fold_name] = {
        "train_start": str(train_periods.min()),
        "train_end": str(train_periods.max()),
        "train_n": int(len(final_train_indices)),
        "train_floods": int(y[final_train_indices].sum()),

        "validation_start": str(val_periods.min()),
        "validation_end": str(val_periods.max()),
        "validation_n": int(len(val_indices)),
        "validation_floods": int(y[val_indices].sum()),

        "test_start": str(test_periods.min()),
        "test_end": str(test_periods.max()),
        "test_n": int(len(test_indices)),
        "test_floods": int(y[test_indices].sum()),
    }

print("\n" + "=" * 72)
print("TEMPORAL FOLDS")
print("=" * 72)

for fold_name, info in fold_summary.items():
    print(f"\n{fold_name.upper()}")
    print(
        f"Train: {info['train_start']} to {info['train_end']} | "
        f"n={info['train_n']} | floods={info['train_floods']}"
    )
    print(
        f"Validation: {info['validation_start']} to "
        f"{info['validation_end']} | "
        f"n={info['validation_n']} | "
        f"floods={info['validation_floods']}"
    )
    print(
        f"Test: {info['test_start']} to {info['test_end']} | "
        f"n={info['test_n']} | floods={info['test_floods']}"
    )

with open(
    OUTPUT_DIR / "fold_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(fold_summary, f, indent=2)

with open(
    OUTPUT_DIR / "feature_names.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(FEATURES, f, indent=2)

print("\n" + "=" * 72)
print("STAGE 3 COMPLETED SUCCESSFULLY")
print("=" * 72)

print(f"Saved sequence artefacts to: {OUTPUT_DIR}")
print("Sequences remain UNSCALED.")
print("No random split has been performed.")
print("No test observations were used for validation.")
print("Scaling will be fitted separately inside each fold.")
