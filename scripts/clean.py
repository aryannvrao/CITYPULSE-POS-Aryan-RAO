#!/usr/bin/env python3
"""
City Pulse POS - data cleaning pipeline.

Reads  : data/raw_data.csv
Writes : data/cleaned_pos_data.csv

The script implements the ten cleaning objectives from the capstone brief:
deduplication, text standardisation, city normalisation, mixed-format date
parsing, numeric sanitisation, promo normalisation, domain-driven imputation,
outlier filtering, rating validation, and feature engineering.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw_data.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "cleaned_pos_data.csv"

CITY_MAP = {
    "mumbai": "Mumbai",
    "mumabi": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

REGION_MAP = {
    "Mumbai": "West",
    "Pune": "West",
    "Bengaluru": "South",
    "Hyderabad": "South",
    "Delhi": "North",
}

TENDER_MAP = {
    "upi": "UPI",
    "credit card": "Credit Card",
    "cc": "Credit Card",
    "debit card": "Debit Card",
    "dc": "Debit Card",
    "store wallet": "Store Wallet",
    "wallet": "Store Wallet",
    "cash": "Cash",
}

SHIFT_ORDER = ["Morning", "Afternoon", "Evening", "Weekend-Peak"]
DEPARTMENT_ORDER = ["Electronics", "Apparel", "Fresh Produce", "Home Goods", "Personal Care"]
STATUS_ORDER = ["Settled", "Refunded", "Voided", "Hold"]
REGISTER_ORDER = [f"POS-{i:02d}" for i in range(1, 9)] + ["MOBILE-POS"]
CITY_ORDER = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad"]


def print_header() -> None:
    print("=" * 72)
    print("CITY PULSE POS - DATA CLEANING PIPELINE")
    print("=" * 72)
    print(f"Input : {RAW_PATH}")
    print(f"Output: {CLEAN_PATH}")
    print()


def step(number: int, total: int, message: str) -> None:
    print(f"[{number}/{total}] {message}")


def load_raw() -> pd.DataFrame:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw data not found: {RAW_PATH}")
    return pd.read_csv(RAW_PATH, dtype=str, keep_default_na=True)


def clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and standardise categorical text."""
    text_columns = [
        "Receipt_ID",
        "Store_City",
        "Store_Region",
        "Register_ID",
        "Shift_Name",
        "Department",
        "Item_SKU",
        "Tender_Type",
        "Receipt_Status",
    ]
    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    # Title case, while keeping the hyphenated shift label intact.
    df["Shift_Name"] = df["Shift_Name"].str.title()
    df["Department"] = df["Department"].str.title()
    df["Receipt_Status"] = df["Receipt_Status"].str.title()
    df["Store_Region"] = df["Store_Region"].str.title()

    # Canonical city names (case and spelling variants).
    city_key = df["Store_City"].str.lower()
    df["Store_City"] = city_key.map(CITY_MAP)
    if df["Store_City"].isna().any():
        unknown = sorted(city_key[df["Store_City"].isna()].dropna().unique())
        raise ValueError(f"Unmapped Store_City values: {unknown}")

    # Tender abbreviations and casing.
    tender_key = df["Tender_Type"].str.lower()
    df["Tender_Type"] = tender_key.map(TENDER_MAP).fillna("Unknown")

    return df


def parse_promo(value: object) -> float:
    """Convert 0.15, 15%, 10 and 150 into a decimal in [0, 0.80]."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text == "":
        return np.nan
    try:
        if text.endswith("%"):
            number = float(text[:-1]) / 100.0
        else:
            number = float(text)
            # Whole-number percentages such as 10 or 15 become 0.10 / 0.15.
            # Existing decimals such as 0.15 stay as they are.
            if number > 1:
                number = number / 100.0
    except ValueError:
        return np.nan
    return number


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Run all cleaning steps and return the cleaned frame plus an audit trail."""
    audit: list[tuple[str, int]] = [("Raw rows loaded", len(df))]

    # ------------------------------------------------------------------
    # 1. Receipt deduplication
    # ------------------------------------------------------------------
    df["Receipt_ID"] = df["Receipt_ID"].astype("string").str.strip()
    df["Txn_Date"] = df["Txn_Date"].astype("string").str.strip()

    before = len(df)
    df = df.drop_duplicates().copy()
    audit.append(("Exact duplicate rows removed", before - len(df)))

    # Resolve duplicate Receipt_IDs by keeping the most complete / valid row.
    # A row with a parseable date and fewer missing fields wins; ties keep the
    # first occurrence in the original file.
    df["_completeness"] = df.notna().sum(axis=1)
    df["_date_valid"] = pd.to_datetime(
        df["Txn_Date"], format="mixed", dayfirst=True, errors="coerce"
    ).notna()
    df["_row_order"] = np.arange(len(df))
    before = len(df)
    df = (
        df.sort_values(
            ["Receipt_ID", "_date_valid", "_completeness", "_row_order"],
            ascending=[True, False, False, True],
            kind="stable",
        )
        .drop_duplicates(subset=["Receipt_ID"], keep="first")
        .sort_values("_row_order", kind="stable")
        .drop(columns=["_row_order", "_date_valid", "_completeness"])
        .reset_index(drop=True)
    )
    audit.append(("Duplicate Receipt_ID rows removed", before - len(df)))

    # ------------------------------------------------------------------
    # 2. Whitespace and text standardisation
    # ------------------------------------------------------------------
    df = clean_text_columns(df)

    # ------------------------------------------------------------------
    # 3. Store city normalisation (also handled above; kept explicit here)
    # ------------------------------------------------------------------
    # Store_City is already canonical after clean_text_columns.

    # ------------------------------------------------------------------
    # 4. Multi-format date parsing
    # ------------------------------------------------------------------
    df["Txn_Date"] = pd.to_datetime(
        df["Txn_Date"], format="mixed", dayfirst=True, errors="coerce"
    )
    before = len(df)
    df = df.dropna(subset=["Txn_Date"]).copy()
    audit.append(("Rows with null / invalid Txn_Date removed", before - len(df)))

    # ------------------------------------------------------------------
    # 5. Numeric string sanitisation
    # ------------------------------------------------------------------
    units = df["Units_Sold"].astype("string").str.strip().str.lower()
    units = units.replace(
        {
            "one": "1",
            "two": "2",
            "three": "3",
            "four": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "nine": "9",
            "ten": "10",
        }
    )
    df["Units_Sold"] = pd.to_numeric(units, errors="coerce")

    price = (
        df["Unit_Price"]
        .astype("string")
        .str.replace(r"[\$,]", "", regex=True)
        .str.strip()
    )
    df["Unit_Price"] = pd.to_numeric(price, errors="coerce")

    seconds = (
        df["Checkout_Seconds"]
        .astype("string")
        .str.replace(r"\s*sec\s*$", "", regex=True, case=False)
        .str.strip()
    )
    df["Checkout_Seconds"] = pd.to_numeric(seconds, errors="coerce")
    df["Cashier_Rating"] = pd.to_numeric(df["Cashier_Rating"], errors="coerce")

    # ------------------------------------------------------------------
    # 6. Promo discount normalisation
    # ------------------------------------------------------------------
    df["Promo_Discount"] = df["Promo_Discount"].map(parse_promo)
    df["Promo_Discount"] = df["Promo_Discount"].fillna(0.0)
    invalid_promo = (df["Promo_Discount"] < 0.0) | (df["Promo_Discount"] > 0.80)
    promo_reset_count = int(invalid_promo.sum())
    df.loc[invalid_promo, "Promo_Discount"] = 0.0

    # ------------------------------------------------------------------
    # 7. Domain-driven imputation
    # ------------------------------------------------------------------
    df["Store_Region"] = df["Store_Region"].fillna(df["Store_City"].map(REGION_MAP))
    df["Register_ID"] = df["Register_ID"].fillna("MOBILE-POS")
    df["Shift_Name"] = df["Shift_Name"].fillna("Afternoon")

    # A non-positive shelf price is not usable; impute from the SKU median.
    df.loc[df["Unit_Price"] <= 0, "Unit_Price"] = np.nan
    sku_median = df.groupby("Item_SKU")["Unit_Price"].transform("median")
    df["Unit_Price"] = df["Unit_Price"].fillna(sku_median)
    df["Unit_Price"] = df["Unit_Price"].fillna(df["Unit_Price"].median())

    # ------------------------------------------------------------------
    # 8. Units and checkout-duration outlier handling
    # ------------------------------------------------------------------
    before = len(df)
    df = df[df["Units_Sold"].between(1, 100, inclusive="both")].copy()
    units_dropped = before - len(df)
    df["Units_Sold"] = df["Units_Sold"].astype(int)

    negative_seconds = int((df["Checkout_Seconds"] < 0).sum())
    df.loc[df["Checkout_Seconds"] < 0, "Checkout_Seconds"] = np.nan
    checkout_median = df["Checkout_Seconds"].median()
    df["Checkout_Seconds"] = (
        df["Checkout_Seconds"].fillna(checkout_median).round().astype(int)
    )

    # ------------------------------------------------------------------
    # 9. Cashier rating validation and department-level imputation
    # ------------------------------------------------------------------
    invalid_rating = (df["Cashier_Rating"] < 1.0) | (df["Cashier_Rating"] > 5.0)
    ratings_reset_count = int(invalid_rating.sum())
    df.loc[invalid_rating, "Cashier_Rating"] = np.nan
    department_median = df.groupby("Department")["Cashier_Rating"].transform("median")
    df["Cashier_Rating"] = df["Cashier_Rating"].fillna(department_median)
    df["Cashier_Rating"] = df["Cashier_Rating"].fillna(df["Cashier_Rating"].median())
    df["Cashier_Rating"] = df["Cashier_Rating"].round(1)

    # ------------------------------------------------------------------
    # 10. Feature engineering and export
    # ------------------------------------------------------------------
    df["Gross_Sales"] = (df["Units_Sold"] * df["Unit_Price"]).round(2)
    df["Net_Sales"] = (df["Gross_Sales"] * (1.0 - df["Promo_Discount"])).round(2)
    df["Txn_Month"] = df["Txn_Date"].dt.strftime("%Y-%m")
    df["Txn_DayOfWeek"] = df["Txn_Date"].dt.day_name()

    # Final ordering and safety checks.
    ordered_columns = [
        "Receipt_ID",
        "Txn_Date",
        "Store_City",
        "Store_Region",
        "Register_ID",
        "Shift_Name",
        "Department",
        "Item_SKU",
        "Units_Sold",
        "Unit_Price",
        "Promo_Discount",
        "Tender_Type",
        "Receipt_Status",
        "Cashier_Rating",
        "Checkout_Seconds",
        "Gross_Sales",
        "Net_Sales",
        "Txn_Month",
        "Txn_DayOfWeek",
    ]
    df = df[ordered_columns].reset_index(drop=True)

    if df.isna().any().any():
        remaining = df.isna().sum()
        raise ValueError(f"Null values remain after cleaning:\n{remaining[remaining > 0]}")

    if df["Receipt_ID"].duplicated().any():
        raise ValueError("Duplicate Receipt_ID values remain after cleaning.")

    audit.extend(
        [
            ("Units_Sold outside 1-100 removed", units_dropped),
            ("Negative Checkout_Seconds imputed", negative_seconds),
            ("Invalid Promo_Discount reset to 0", promo_reset_count),
            ("Invalid Cashier_Rating imputed", ratings_reset_count),
            ("Final clean rows", len(df)),
        ]
    )
    return df, audit


def print_audit(audit: list[tuple[str, int]], raw_rows: int, clean_rows: int) -> None:
    print("\n" + "-" * 72)
    print("ROW AUDIT SUMMARY")
    print("-" * 72)
    for label, count in audit:
        print(f"{label:<45} {count:>10,}")
    dropped = raw_rows - clean_rows
    pct = (dropped / raw_rows * 100) if raw_rows else 0.0
    print("-" * 72)
    print(f"{'Rows dropped':<45} {dropped:>10,} ({pct:.2f}%)")
    print(f"{'Rows retained':<45} {clean_rows:>10,}")
    print("-" * 72)


def main() -> int:
    print_header()
    step(1, 10, "Loading raw data")
    raw = load_raw()
    raw_rows = len(raw)
    print(f"  Raw rows: {raw_rows:,} | Columns: {raw.shape[1]}")

    step(2, 10, "Removing exact duplicates and duplicate Receipt_IDs")
    step(3, 10, "Standardising text, cities, shifts, departments and tender types")
    step(4, 10, "Parsing mixed-format dates and dropping invalid dates")
    step(5, 10, "Sanitising numeric strings")
    step(6, 10, "Normalising promo discounts")
    step(7, 10, "Imputing missing regions, registers, shifts and prices")
    step(8, 10, "Filtering units and checkout-duration outliers")
    step(9, 10, "Validating and imputing cashier ratings")
    step(10, 10, "Engineering features and exporting")

    cleaned, audit = clean_data(raw)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)

    print_audit(audit, raw_rows, len(cleaned))
    print(f"\nCleaned dataset written to: {CLEAN_PATH}")
    print(f"Columns: {len(cleaned.columns)} | Nulls remaining: {int(cleaned.isna().sum().sum())}")
    print("\nSample:")
    print(cleaned.head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover - CLI guard
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
