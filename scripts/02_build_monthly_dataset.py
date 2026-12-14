from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path("/home/kennycode/my_projects/flood_prediction_journal")
DATA_DIR = PROJECT_DIR / "data"

WEATHER_FILE = DATA_DIR / "weather_daily_clean.csv"
FLOOD_FILE = DATA_DIR / "flood_events.xlsx"
OUTPUT_FILE = DATA_DIR / "monthly_weather_flood_v2.csv"

START_DATE = pd.Timestamp("2008-11-01")
END_DATE = pd.Timestamp("2023-12-31")
MIN_COVERAGE = 0.80

CORE_FEATURES = [
    "tempmax",
    "tempmin",
    "temp",
    "humidity",
    "precip",
    "precipprob",
    "precipcover",
    "cloudcover",
]

MEAN_FEATURES = [
    "tempmax",
    "tempmin",
    "temp",
    "humidity",
    "precipprob",
    "precipcover",
    "cloudcover",
]


# ============================================================
# LOAD CLEAN DAILY WEATHER
# ============================================================

print("=" * 72)
print("FLOOD PREDICTION JOURNAL - STAGE 2 MONTHLY DATASET")
print("=" * 72)

weather = pd.read_csv(WEATHER_FILE, parse_dates=["date"])

weather = weather[
    (weather["date"] >= START_DATE)
    & (weather["date"] <= END_DATE)
].copy()

weather = weather.sort_values("date").reset_index(drop=True)

print(f"\nStudy period: {weather['date'].min().date()} to "
      f"{weather['date'].max().date()}")
print(f"Daily rows: {len(weather):,}")


# ============================================================
# MONTH IDENTIFIERS
# ============================================================

weather["Year"] = weather["date"].dt.year
weather["Month"] = weather["date"].dt.month
weather["YM"] = weather["date"].dt.to_period("M")


# ============================================================
# MONTHLY COVERAGE
# ============================================================

calendar_days = weather.groupby("YM")["date"].size()

coverage = weather.groupby("YM")[CORE_FEATURES].count()
coverage = coverage.div(calendar_days, axis=0)

print("\nMinimum monthly coverage by feature:")
for col in CORE_FEATURES:
    print(f"{col:15s}: {coverage[col].min() * 100:6.2f}%")

failed = coverage[CORE_FEATURES].lt(MIN_COVERAGE).any(axis=1)

print(f"\nMonths failing {MIN_COVERAGE:.0%} core-feature coverage rule: "
      f"{int(failed.sum())}")

if failed.any():
    print(coverage.loc[failed].to_string())
    raise ValueError(
        "One or more months fail the predefined monthly coverage rule."
    )


# ============================================================
# MONTHLY WEATHER AGGREGATION
# ============================================================

# Mean aggregation for continuous/percentage meteorological variables.
monthly_mean = (
    weather.groupby("YM")[MEAN_FEATURES]
    .mean()
)

# Precipitation is accumulated monthly.
# min_count=1 prevents an all-missing month from becoming zero.
monthly_precip = (
    weather.groupby("YM")["precip"]
    .sum(min_count=1)
    .rename("precip")
)

monthly = pd.concat(
    [monthly_mean, monthly_precip],
    axis=1,
).reset_index()

monthly["Year"] = monthly["YM"].dt.year
monthly["Month"] = monthly["YM"].dt.month

# Preserve monthly observation coverage for auditability.
for col in CORE_FEATURES:
    monthly[f"{col}_coverage"] = coverage[col].values

monthly["days_in_source"] = calendar_days.values


# ============================================================
# FLOOD LABELS
# ============================================================

flood = pd.read_excel(FLOOD_FILE)

flood["Year"] = pd.to_numeric(flood["Year"], errors="raise").astype(int)

month_text = flood["Month"].astype(str).str.strip()

# Source contains full English month names.
flood["Month_num"] = pd.to_datetime(
    month_text,
    format="%B",
    errors="raise",
).dt.month

# Verify there are no duplicate event-month labels.
duplicate_events = flood.duplicated(
    subset=["Year", "Month_num"],
    keep=False,
)

if duplicate_events.any():
    print("\nDuplicate flood-event months detected:")
    print(
        flood.loc[
            duplicate_events,
            ["Year", "Month", "Event", "Impact Areas"],
        ].to_string(index=False)
    )
    raise ValueError("Duplicate flood-event month labels detected.")

flood_keys = set(
    zip(
        flood["Year"].astype(int),
        flood["Month_num"].astype(int),
    )
)

monthly["flood_label"] = [
    int((int(y), int(m)) in flood_keys)
    for y, m in zip(monthly["Year"], monthly["Month"])
]


# ============================================================
# TEMPORAL / RAINFALL FEATURES
# ============================================================

# Cyclical month representation avoids treating December and January
# as numerically far apart.
monthly["month_sin"] = np.sin(
    2 * np.pi * monthly["Month"] / 12
)

monthly["month_cos"] = np.cos(
    2 * np.pi * monthly["Month"] / 12
)

# Causal rainfall-history features.
# At month t these use only precipitation observed at t or earlier.
monthly["precip_lag_1"] = monthly["precip"].shift(1)
monthly["precip_lag_2"] = monthly["precip"].shift(2)

monthly["precip_3month_sum"] = (
    monthly["precip"]
    .rolling(window=3, min_periods=3)
    .sum()
)

monthly["precip_6month_sum"] = (
    monthly["precip"]
    .rolling(window=6, min_periods=6)
    .sum()
)


# ============================================================
# VALIDATION
# ============================================================

expected_months = pd.period_range(
    START_DATE.to_period("M"),
    END_DATE.to_period("M"),
    freq="M",
)

observed_months = pd.PeriodIndex(monthly["YM"], freq="M")

missing_months = expected_months.difference(observed_months)

print(f"\nMonthly rows constructed: {len(monthly)}")
print(f"Expected months: {len(expected_months)}")
print(f"Missing months: {len(missing_months)}")

if len(missing_months):
    print("Missing:", list(missing_months))
    raise ValueError("Monthly timeline is incomplete.")

print(f"Flood-labelled months: {int(monthly['flood_label'].sum())}")

if int(monthly["flood_label"].sum()) != len(flood):
    raise ValueError(
        "Flood labels in monthly dataset do not match source event count."
    )

# Missing values should exist only in causal rainfall-history columns
# at the beginning of the series.
print("\nMissing values in modelling/weather columns:")
check_cols = (
    CORE_FEATURES
    + [
        "month_sin",
        "month_cos",
        "precip_lag_1",
        "precip_lag_2",
        "precip_3month_sum",
        "precip_6month_sum",
    ]
)

print(monthly[check_cols].isna().sum().to_string())


# ============================================================
# SAVE
# ============================================================

# Convert Period to a portable YYYY-MM string.
monthly["YM"] = monthly["YM"].astype(str)

ordered_columns = [
    "YM",
    "Year",
    "Month",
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
    "flood_label",
    "tempmax_coverage",
    "tempmin_coverage",
    "temp_coverage",
    "humidity_coverage",
    "precip_coverage",
    "precipprob_coverage",
    "precipcover_coverage",
    "cloudcover_coverage",
    "days_in_source",
]

monthly = monthly[ordered_columns]

monthly.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 72)
print("STAGE 2 COMPLETED SUCCESSFULLY")
print("=" * 72)
print(f"Saved: {OUTPUT_FILE}")
print(f"Shape: {monthly.shape}")
print(f"Flood months: {int(monthly['flood_label'].sum())}")
print(f"Non-flood months: {int((monthly['flood_label'] == 0).sum())}")
print("\nNo train/test split or scaling has been performed.")
print("No missing rainfall value has been converted automatically to zero.")
