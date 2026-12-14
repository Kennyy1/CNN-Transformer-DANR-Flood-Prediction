from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(
    "/home/kennycode/my_projects/flood_prediction_journal"
)

DATA_DIR = PROJECT_DIR / "data"

WEATHER_FILE = DATA_DIR / "raw_weather.csv"
FLOOD_FILE = DATA_DIR / "flood_events.xlsx"
CLEAN_DAILY_FILE = DATA_DIR / "weather_daily_clean.csv"


# ============================================================
# LOAD RAW WEATHER DATA
# ============================================================

print("=" * 70)
print("FLOOD PREDICTION JOURNAL - DATASET RECONSTRUCTION")
print("=" * 70)

weather = pd.read_csv(WEATHER_FILE)

print(f"\nRaw weather rows: {len(weather):,}")
print(f"Raw weather columns: {weather.shape[1]}")

if "datetime" not in weather.columns:
    raise ValueError("Required column 'datetime' was not found.")

expected_rows = 8676

if len(weather) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} rows but found {len(weather)}."
    )


# ============================================================
# PARSE VERIFIED DATE BLOCKS
# ============================================================

def parse_block(start, end, date_format):
    block = weather.loc[start:end].copy()

    block["date"] = pd.to_datetime(
        block["datetime"],
        format=date_format,
        errors="raise"
    )

    return block


blocks = [
    parse_block(0, 4017, "%Y-%m-%d"),
    parse_block(4018, 4382, "%d/%m/%Y"),
    parse_block(4383, 6208, "%Y-%m-%d"),
    parse_block(6209, 6573, "%m/%d/%Y"),
    parse_block(6574, 7304, "%Y-%m-%d"),
    parse_block(7305, 8125, "%d/%m/%Y"),
    parse_block(8126, 8675, "%Y-%m-%d"),
]

parsed = pd.concat(blocks, ignore_index=True)

print("\nDate parsing successful.")
print("Minimum date:", parsed["date"].min().date())
print("Maximum date:", parsed["date"].max().date())


# ============================================================
# VALIDATE OVERLAPPING RECORDS
# ============================================================

duplicates = parsed[
    parsed.duplicated("date", keep=False)
].copy()

print(
    "\nOverlapping calendar dates:",
    duplicates["date"].nunique()
)

comparison_columns = [
    c for c in parsed.columns
    if c not in ["datetime", "date"]
]

conflicting_dates = []

for date, group in duplicates.groupby("date"):

    for column in comparison_columns:

        values = group[column]

        if values.isna().all():
            continue

        if values.isna().any():
            conflicting_dates.append(date)
            break

        if values.nunique(dropna=False) > 1:
            conflicting_dates.append(date)
            break


conflicting_dates = sorted(set(conflicting_dates))

if conflicting_dates:
    raise ValueError(
        f"{len(conflicting_dates)} duplicate dates contain "
        f"conflicting observations. First conflict: "
        f"{conflicting_dates[0]}"
    )

print(
    "Overlap validation passed: duplicate records "
    "contain no conflicting observations."
)


# ============================================================
# REMOVE VERIFIED DUPLICATES
# ============================================================

clean = (
    parsed
    .sort_values("date")
    .drop_duplicates(subset="date", keep="first")
    .reset_index(drop=True)
)

print(
    "Rows after duplicate removal:",
    f"{len(clean):,}"
)


# ============================================================
# RETAIN COMPLETE MONTHS ONLY
# ============================================================

START_DATE = pd.Timestamp("2002-01-01")
END_DATE = pd.Timestamp("2024-06-30")

clean = clean[
    clean["date"].between(
        START_DATE,
        END_DATE
    )
].copy()

clean = clean.sort_values("date").reset_index(drop=True)

print(
    "\nJournal weather period:",
    clean["date"].min().date(),
    "to",
    clean["date"].max().date()
)

print(
    "Daily observations retained:",
    f"{len(clean):,}"
)


# ============================================================
# DAILY CONTINUITY CHECK
# ============================================================

expected_dates = pd.date_range(
    START_DATE,
    END_DATE,
    freq="D"
)

observed_dates = pd.DatetimeIndex(clean["date"])

missing_dates = expected_dates.difference(observed_dates)

print(
    "\nExpected calendar days:",
    f"{len(expected_dates):,}"
)

print(
    "Observed calendar days:",
    f"{len(observed_dates):,}"
)

print(
    "Missing calendar dates:",
    len(missing_dates)
)

print(
    "Duplicate dates after cleaning:",
    clean["date"].duplicated().sum()
)

if len(missing_dates) > 0:
    print("\nFirst missing dates:")
    for date in missing_dates[:30]:
        print(" ", date.date())


# ============================================================
# CORE WEATHER VARIABLE CHECK
# ============================================================

core_variables = [
    "tempmax",
    "tempmin",
    "temp",
    "humidity",
    "precip",
    "precipprob",
    "precipcover",
    "windspeed",
    "winddir",
    "sealevelpressure",
    "cloudcover",
    "visibility",
]

missing_columns = [
    c for c in core_variables
    if c not in clean.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

print("\nMissing values in core variables:")

print(
    clean[core_variables]
    .isna()
    .sum()
    .sort_values(ascending=False)
    .to_string()
)


# ============================================================
# MONTHLY COVERAGE CHECK
# ============================================================

clean["year_month"] = clean["date"].dt.to_period("M")

monthly_counts = clean.groupby("year_month").size()

incomplete_months = {}

for period, count in monthly_counts.items():

    expected = period.days_in_month

    if count != expected:
        incomplete_months[period] = (count, expected)


print(
    "\nTotal months:",
    len(monthly_counts)
)

print(
    "Incomplete months:",
    len(incomplete_months)
)

if incomplete_months:

    for period, values in incomplete_months.items():

        observed, expected = values

        print(
            f"  {period}: "
            f"{observed}/{expected} days"
        )


# ============================================================
# SAVE CLEAN DAILY WEATHER
# ============================================================

clean.drop(
    columns=["year_month"]
).to_csv(
    CLEAN_DAILY_FILE,
    index=False
)

print("\nClean daily weather saved to:")
print(CLEAN_DAILY_FILE)


# ============================================================
# CHECK FLOOD-EVENT SOURCE
# ============================================================

flood = pd.read_excel(FLOOD_FILE)

print("\n" + "=" * 70)
print("FLOOD EVENT SOURCE")
print("=" * 70)

print(
    "Flood-event rows:",
    len(flood)
)

print(
    "Columns:",
    list(flood.columns)
)

if "Year" not in flood.columns or "Month" not in flood.columns:
    raise ValueError(
        "Flood-event source must contain Year and Month."
    )

print(
    "Flood-event year range:",
    int(flood["Year"].min()),
    "to",
    int(flood["Year"].max())
)

print("\nStage 1 completed successfully.")
print(
    "No modelling dataset has been generated yet."
)
