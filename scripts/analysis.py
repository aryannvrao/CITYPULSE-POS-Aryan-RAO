#!/usr/bin/env python3
"""
City Pulse POS - business analysis pipeline.

Reads  : data/cleaned_pos_data.csv
Writes : data/pos_kpi_summary.csv

Usage:
    python scripts/analysis.py
    python scripts/analysis.py --city Mumbai

The script implements the ten analytical objectives from the capstone brief
and prints formatted console tables for each one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = PROJECT_ROOT / "data" / "cleaned_pos_data.csv"
KPI_PATH = PROJECT_ROOT / "data" / "pos_kpi_summary.csv"

CITY_ORDER = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad"]
CITY_LOOKUP = {city.lower(): city for city in CITY_ORDER}
SHIFT_ORDER = ["Morning", "Afternoon", "Evening", "Weekend-Peak"]
DEPARTMENT_ORDER = ["Electronics", "Apparel", "Fresh Produce", "Home Goods", "Personal Care"]
STATUS_ORDER = ["Settled", "Refunded", "Voided", "Hold"]
REGISTER_ORDER = [f"POS-{i:02d}" for i in range(1, 9)] + ["MOBILE-POS"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

kpi_rows: list[dict[str, object]] = []


def add_kpi(section: str, entity: str, metric: str, value: object) -> None:
    """Append one tidy KPI row, rounding numeric values for the CSV."""
    if isinstance(value, (np.floating, float)):
        value = "" if pd.isna(value) else round(float(value), 2)
    elif isinstance(value, (np.integer, int)):
        value = int(value)
    kpi_rows.append(
        {"Section": section, "Entity": entity, "Metric": metric, "Value": value}
    )


def print_section(number: int, title: str) -> None:
    print("\n" + "=" * 76)
    print(f"{number}. {title}")
    print("=" * 76)


def print_table(
    title: str,
    frame: pd.DataFrame,
    money_cols: tuple[str, ...] = (),
    pct_cols: tuple[str, ...] = (),
    int_cols: tuple[str, ...] = (),
) -> None:
    print(f"\n{title}")
    display = frame.copy()
    for column in money_cols:
        if column in display.columns:
            display[column] = display[column].map(
                lambda value: f"{value:,.2f}" if pd.notna(value) else "-"
            )
    for column in pct_cols:
        if column in display.columns:
            display[column] = display[column].map(
                lambda value: f"{value:,.1f}%" if pd.notna(value) else "-"
            )
    for column in int_cols:
        if column in display.columns:
            display[column] = display[column].map(
                lambda value: f"{int(value):,}" if pd.notna(value) else "-"
            )
    print(display.to_string(index=False))


def load_cleaned() -> pd.DataFrame:
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned data not found: {CLEAN_PATH}. Run scripts/clean.py first."
        )
    df = pd.read_csv(CLEAN_PATH, parse_dates=["Txn_Date"])
    required = {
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
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Cleaned data is missing columns: {sorted(missing)}")
    return df


def apply_city_filter(df: pd.DataFrame, city: str) -> pd.DataFrame:
    if city == "ALL":
        return df
    filtered = df[df["Store_City"] == city].copy()
    if filtered.empty:
        raise ValueError(f"No rows found for city: {city}")
    return filtered


def executive_kpis(df: pd.DataFrame, settled: pd.DataFrame) -> None:
    print_section(1, "EXECUTIVE POS TOPLINE KPIs (SETTLED RECEIPTS ONLY)")

    total_receipts = len(settled)
    total_units = int(settled["Units_Sold"].sum())
    gross_sales = float(settled["Gross_Sales"].sum())
    total_promo = float((settled["Gross_Sales"] * settled["Promo_Discount"]).sum())
    net_sales = float(settled["Net_Sales"].sum())
    abv = net_sales / total_receipts if total_receipts else np.nan
    settled_share = len(settled) / len(df) * 100 if len(df) else np.nan

    summary = pd.DataFrame(
        [
            ("Total settled receipts", f"{total_receipts:,}"),
            ("Total units sold", f"{total_units:,}"),
            ("Gross sales", f"${gross_sales:,.2f}"),
            ("Total promo discount", f"${total_promo:,.2f}"),
            ("Net sales", f"${net_sales:,.2f}"),
            ("Average basket value (ABV)", f"${abv:,.2f}"),
            ("Settled share of all receipts", f"{settled_share:.1f}%"),
        ],
        columns=["KPI", "Value"],
    )
    print(summary.to_string(index=False))

    add_kpi("Executive", "ALL", "Total Settled Receipts", total_receipts)
    add_kpi("Executive", "ALL", "Total Units Sold", total_units)
    add_kpi("Executive", "ALL", "Gross Sales", gross_sales)
    add_kpi("Executive", "ALL", "Total Promo Discount", total_promo)
    add_kpi("Executive", "ALL", "Net Sales", net_sales)
    add_kpi("Executive", "ALL", "Average Basket Value (ABV)", abv)
    add_kpi("Executive", "ALL", "Settled Share of All Receipts (%)", settled_share)


def city_and_region_leaderboard(settled: pd.DataFrame) -> None:
    print_section(2, "CITY & REGION SALES LEADERBOARD (SETTLED)")

    def leaderboard(group_col: str, order: list[str] | None = None) -> pd.DataFrame:
        table = (
            settled.groupby(group_col)
            .agg(
                Receipt_Count=("Receipt_ID", "count"),
                Units_Sold=("Units_Sold", "sum"),
                Gross_Sales=("Gross_Sales", "sum"),
                Net_Sales=("Net_Sales", "sum"),
            )
            .reset_index()
        )
        table["ABV"] = table["Net_Sales"] / table["Receipt_Count"]
        table["Share (%)"] = table["Net_Sales"] / table["Net_Sales"].sum() * 100
        table = table.sort_values("Net_Sales", ascending=False).reset_index(drop=True)
        if order is not None:
            table[group_col] = pd.Categorical(table[group_col], categories=order, ordered=True)
        return table

    cities = leaderboard("Store_City")
    print_table(
        "City ranking by net sales",
        cities,
        money_cols=("Gross_Sales", "Net_Sales", "ABV"),
        pct_cols=("Share (%)",),
        int_cols=("Receipt_Count", "Units_Sold"),
    )

    regions = leaderboard("Store_Region")
    print_table(
        "Region ranking by net sales",
        regions,
        money_cols=("Gross_Sales", "Net_Sales", "ABV"),
        pct_cols=("Share (%)",),
        int_cols=("Receipt_Count", "Units_Sold"),
    )

    for _, row in cities.iterrows():
        add_kpi("City", row["Store_City"], "Net Sales", row["Net_Sales"])
        add_kpi("City", row["Store_City"], "ABV", row["ABV"])
        add_kpi("City", row["Store_City"], "Sales Share (%)", row["Share (%)"])
    for _, row in regions.iterrows():
        add_kpi("Region", row["Store_Region"], "Net Sales", row["Net_Sales"])
        add_kpi("Region", row["Store_Region"], "Sales Share (%)", row["Share (%)"])


def department_and_sku(settled: pd.DataFrame) -> None:
    print_section(3, "DEPARTMENT & TOP 5 SKU PERFORMANCE (SETTLED)")

    departments = (
        settled.groupby("Department")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Units_Sold=("Units_Sold", "sum"),
            Gross_Sales=("Gross_Sales", "sum"),
            Net_Sales=("Net_Sales", "sum"),
            Avg_Promo_Pct=("Promo_Discount", lambda values: values.mean() * 100),
        )
        .reindex(DEPARTMENT_ORDER)
        .reset_index()
        .sort_values("Net_Sales", ascending=False)
    )
    departments["Share (%)"] = departments["Net_Sales"] / departments["Net_Sales"].sum() * 100
    print_table(
        "Department performance",
        departments,
        money_cols=("Gross_Sales", "Net_Sales"),
        pct_cols=("Avg_Promo_Pct", "Share (%)"),
        int_cols=("Receipt_Count", "Units_Sold"),
    )

    top_skus = (
        settled.groupby(["Item_SKU", "Department"])
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Units_Sold=("Units_Sold", "sum"),
            Net_Sales=("Net_Sales", "sum"),
        )
        .reset_index()
        .sort_values("Net_Sales", ascending=False)
        .head(5)
    )
    print_table(
        "Top 5 SKUs by net sales",
        top_skus,
        money_cols=("Net_Sales",),
        int_cols=("Receipt_Count", "Units_Sold"),
    )

    for _, row in departments.iterrows():
        add_kpi("Department", row["Department"], "Net Sales", row["Net_Sales"])
        add_kpi("Department", row["Department"], "Avg Promo (%)", row["Avg_Promo_Pct"])
    for rank, (_, row) in enumerate(top_skus.iterrows(), start=1):
        add_kpi("Top SKU", f"#{rank} {row['Item_SKU']}", "Net Sales", row["Net_Sales"])


def monthly_trend(settled: pd.DataFrame) -> None:
    print_section(4, "MONTHLY POS SALES TREND & MONTH-OVER-MONTH GROWTH (SETTLED)")

    monthly = (
        settled.groupby("Txn_Month")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Units_Sold=("Units_Sold", "sum"),
            Net_Sales=("Net_Sales", "sum"),
        )
        .reset_index()
        .sort_values("Txn_Month")
    )
    monthly["MoM Growth (%)"] = monthly["Net_Sales"].pct_change() * 100
    print_table(
        "Monthly trend",
        monthly,
        money_cols=("Net_Sales",),
        pct_cols=("MoM Growth (%)",),
        int_cols=("Receipt_Count", "Units_Sold"),
    )

    for _, row in monthly.iterrows():
        add_kpi("Monthly", row["Txn_Month"], "Net Sales", row["Net_Sales"])
        add_kpi("Monthly", row["Txn_Month"], "MoM Growth (%)", row["MoM Growth (%)"])


def day_and_shift(settled: pd.DataFrame) -> None:
    print_section(5, "DAY-OF-WEEK & SHIFT PERFORMANCE (SETTLED)")

    days = (
        settled.groupby("Txn_DayOfWeek")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Net_Sales=("Net_Sales", "sum"),
        )
        .reindex(DAY_ORDER)
        .reset_index()
    )
    days["ABV"] = days["Net_Sales"] / days["Receipt_Count"]
    print_table(
        "Day-of-week performance",
        days,
        money_cols=("Net_Sales", "ABV"),
        int_cols=("Receipt_Count",),
    )

    shifts = (
        settled.groupby("Shift_Name")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Net_Sales=("Net_Sales", "sum"),
        )
        .reindex(SHIFT_ORDER)
        .reset_index()
    )
    shifts["ABV"] = shifts["Net_Sales"] / shifts["Receipt_Count"]
    print_table(
        "Shift performance",
        shifts,
        money_cols=("Net_Sales", "ABV"),
        int_cols=("Receipt_Count",),
    )

    for _, row in days.iterrows():
        add_kpi("Day of Week", row["Txn_DayOfWeek"], "Net Sales", row["Net_Sales"])
    for _, row in shifts.iterrows():
        add_kpi("Shift", row["Shift_Name"], "Net Sales", row["Net_Sales"])


def register_throughput(settled: pd.DataFrame) -> None:
    print_section(6, "REGISTER UTILISATION & TERMINAL THROUGHPUT (SETTLED)")

    registers = (
        settled.groupby("Register_ID")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Net_Sales=("Net_Sales", "sum"),
            Median_Checkout_Seconds=("Checkout_Seconds", "median"),
        )
        .reindex(REGISTER_ORDER)
        .reset_index()
    )
    registers["Receipt_Count"] = registers["Receipt_Count"].fillna(0).astype(int)
    registers["Net_Sales"] = registers["Net_Sales"].fillna(0.0)
    print_table(
        "Register comparison",
        registers,
        money_cols=("Net_Sales",),
        int_cols=("Receipt_Count", "Median_Checkout_Seconds"),
    )

    for _, row in registers.iterrows():
        add_kpi("Register", row["Register_ID"], "Receipt Count", row["Receipt_Count"])
        add_kpi("Register", row["Register_ID"], "Net Sales", row["Net_Sales"])


def status_audit(df: pd.DataFrame) -> None:
    print_section(7, "RECEIPT STATUS, VOID / REFUND LOSS AUDIT")

    status = (
        df.groupby("Receipt_Status")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Gross_Sales=("Gross_Sales", "sum"),
            Net_Sales=("Net_Sales", "sum"),
        )
        .reindex(STATUS_ORDER)
        .reset_index()
    )
    status["Share (%)"] = status["Receipt_Count"] / len(df) * 100
    status["Gross Sales Lost"] = status.apply(
        lambda row: row["Gross_Sales"]
        if row["Receipt_Status"] in ("Refunded", "Voided")
        else 0.0,
        axis=1,
    )
    print_table(
        "Status summary",
        status,
        money_cols=("Gross_Sales", "Net_Sales", "Gross Sales Lost"),
        pct_cols=("Share (%)",),
        int_cols=("Receipt_Count",),
    )

    status_by_department = (
        pd.crosstab(df["Department"], df["Receipt_Status"], normalize="index") * 100
    ).reindex(index=DEPARTMENT_ORDER, columns=STATUS_ORDER, fill_value=0)
    print("\nStatus mix by department (% of department receipts)")
    print(status_by_department.to_string(float_format=lambda value: f"{value:5.1f}%"))

    lost_by_department = (
        df[df["Receipt_Status"].isin(["Refunded", "Voided"])]
        .groupby("Department")["Gross_Sales"]
        .sum()
        .reindex(DEPARTMENT_ORDER)
        .fillna(0.0)
    )
    print("\nGross sales lost to refunds + voids by department")
    print(lost_by_department.map(lambda value: f"${value:,.2f}").to_string())

    total_lost = float(status["Gross Sales Lost"].sum())
    print(f"\nTotal gross sales lost to refunds + voids: ${total_lost:,.2f}")
    print(f"Loss as % of gross sales across all receipts: {total_lost / df['Gross_Sales'].sum() * 100:.2f}%")

    for _, row in status.iterrows():
        add_kpi("Status", row["Receipt_Status"], "Receipt Count", row["Receipt_Count"])
        add_kpi("Status", row["Receipt_Status"], "Share (%)", row["Share (%)"])
        add_kpi("Status", row["Receipt_Status"], "Gross Sales Lost", row["Gross Sales Lost"])
    add_kpi("Status", "Refunded + Voided", "Total Gross Sales Lost", total_lost)


def speed_vs_rating(df: pd.DataFrame) -> None:
    print_section(8, "CHECKOUT SPEED VS. CASHIER RATING")

    correlation = df["Checkout_Seconds"].corr(df["Cashier_Rating"])
    print(f"Pearson correlation (Checkout_Seconds vs Cashier_Rating): {correlation:.4f}")

    speed_bucket = pd.cut(
        df["Checkout_Seconds"],
        bins=[-1, 30, 60, 120, np.inf],
        labels=["<=30s", "31-60s", "61-120s", ">120s"],
        right=True,
    )
    speed = (
        df.assign(Speed_Bucket=speed_bucket)
        .groupby("Speed_Bucket", observed=True)
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Mean_Rating=("Cashier_Rating", "mean"),
            Mean_Checkout_Seconds=("Checkout_Seconds", "mean"),
        )
        .reset_index()
        .rename(columns={"Speed_Bucket": "Speed Bucket"})
    )
    speed["Mean_Rating"] = speed["Mean_Rating"].round(2)
    speed["Mean_Checkout_Seconds"] = speed["Mean_Checkout_Seconds"].round(1)
    print_table(
        "Rating and receipt count by checkout speed",
        speed,
        money_cols=(),
        pct_cols=(),
        int_cols=("Receipt_Count",),
    )
    print(
        f"Mean rating: {df['Cashier_Rating'].mean():.2f} | "
        f"Mean checkout duration: {df['Checkout_Seconds'].mean():.1f}s"
    )

    add_kpi("Speed vs Rating", "ALL", "Pearson Correlation", correlation)
    for _, row in speed.iterrows():
        add_kpi("Speed vs Rating", row["Speed Bucket"], "Mean Rating", row["Mean_Rating"])
        add_kpi("Speed vs Rating", row["Speed Bucket"], "Receipt Count", row["Receipt_Count"])


def promo_elasticity(settled: pd.DataFrame) -> None:
    print_section(9, "PROMO DISCOUNT TIER BASKET ELASTICITY (SETTLED)")

    tier = pd.cut(
        settled["Promo_Discount"],
        bins=[-0.0001, 0.0, 0.10, 0.20, 1.0],
        labels=["0% (Full Price)", "1%-10% (Low)", "11%-20% (Medium)", ">20% (Deep)"],
        right=True,
    )
    promo = (
        settled.assign(Promo_Tier=tier)
        .groupby("Promo_Tier", observed=True)
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Avg_Units_per_Basket=("Units_Sold", "mean"),
            Avg_Net_Sales_per_Basket=("Net_Sales", "mean"),
            Avg_Discount_Pct=("Promo_Discount", lambda values: values.mean() * 100),
        )
        .reset_index()
        .rename(columns={"Promo_Tier": "Promo Tier"})
    )
    promo["Avg_Units_per_Basket"] = promo["Avg_Units_per_Basket"].round(2)
    promo["Avg_Net_Sales_per_Basket"] = promo["Avg_Net_Sales_per_Basket"].round(2)
    promo["Avg_Discount_Pct"] = promo["Avg_Discount_Pct"].round(1)
    print_table(
        "Basket behaviour by promo tier",
        promo,
        money_cols=("Avg_Net_Sales_per_Basket",),
        pct_cols=("Avg_Discount_Pct",),
        int_cols=("Receipt_Count",),
    )

    for _, row in promo.iterrows():
        add_kpi("Promo Tier", row["Promo Tier"], "Avg Units per Basket", row["Avg_Units_per_Basket"])
        add_kpi("Promo Tier", row["Promo Tier"], "Avg Net Sales per Basket", row["Avg_Net_Sales_per_Basket"])
        add_kpi("Promo Tier", row["Promo Tier"], "Receipt Count", row["Receipt_Count"])


def tender_adoption(settled: pd.DataFrame) -> None:
    print_section(10, "TENDER TYPE ADOPTION & CITY CROSS-TABULATION (SETTLED)")

    tender = (
        settled.groupby("Tender_Type")
        .agg(
            Receipt_Count=("Receipt_ID", "count"),
            Net_Sales=("Net_Sales", "sum"),
        )
        .reset_index()
        .sort_values("Net_Sales", ascending=False)
    )
    tender["Sales Share (%)"] = tender["Net_Sales"] / tender["Net_Sales"].sum() * 100
    tender["ABV"] = tender["Net_Sales"] / tender["Receipt_Count"]
    print_table(
        "Tender performance",
        tender,
        money_cols=("Net_Sales", "ABV"),
        pct_cols=("Sales Share (%)",),
        int_cols=("Receipt_Count",),
    )

    tender_city = (
        pd.crosstab(settled["Store_City"], settled["Tender_Type"], normalize="index") * 100
    )
    tender_city = tender_city.reindex(
        index=[city for city in CITY_ORDER if city in tender_city.index]
    )
    print("\nTender type share (%) by city (receipt count basis)")
    print(tender_city.to_string(float_format=lambda value: f"{value:5.1f}%"))

    for _, row in tender.iterrows():
        add_kpi("Tender", row["Tender_Type"], "Receipt Count", row["Receipt_Count"])
        add_kpi("Tender", row["Tender_Type"], "Net Sales", row["Net_Sales"])
        add_kpi("Tender", row["Tender_Type"], "Sales Share (%)", row["Sales Share (%)"])
        add_kpi("Tender", row["Tender_Type"], "ABV", row["ABV"])


def print_key_findings(
    df: pd.DataFrame,
    settled: pd.DataFrame,
    city: str,
) -> None:
    print("\n" + "=" * 76)
    print("KEY FINDINGS")
    print("=" * 76)

    city_sales = settled.groupby("Store_City")["Net_Sales"].sum().sort_values(ascending=False)
    dept_sales = settled.groupby("Department")["Net_Sales"].sum().sort_values(ascending=False)
    sku_sales = settled.groupby("Item_SKU")["Net_Sales"].sum().sort_values(ascending=False)
    month_sales = settled.groupby("Txn_Month")["Net_Sales"].sum().sort_values(ascending=False)
    day_sales = settled.groupby("Txn_DayOfWeek")["Net_Sales"].sum().sort_values(ascending=False)
    shift_sales = settled.groupby("Shift_Name")["Net_Sales"].sum().sort_values(ascending=False)
    register_counts = settled.groupby("Register_ID")["Receipt_ID"].count().sort_values(ascending=False)
    tender_sales = settled.groupby("Tender_Type")["Net_Sales"].sum().sort_values(ascending=False)
    lost = float(
        df[df["Receipt_Status"].isin(["Refunded", "Voided"])]["Gross_Sales"].sum()
    )
    correlation = df["Checkout_Seconds"].corr(df["Cashier_Rating"])
    abs_correlation = abs(correlation)
    if abs_correlation < 0.20:
        strength = "negligible"
    elif abs_correlation < 0.40:
        strength = "weak"
    elif abs_correlation < 0.70:
        strength = "moderate"
    else:
        strength = "strong"
    direction = "negative" if correlation < 0 else "positive"

    print(f"Scope: {city}")
    print(f"Top city by net sales:       {city_sales.index[0]} (${city_sales.iloc[0]:,.2f})")
    print(f"Top department:              {dept_sales.index[0]} (${dept_sales.iloc[0]:,.2f})")
    print(f"Top SKU:                     {sku_sales.index[0]} (${sku_sales.iloc[0]:,.2f})")
    print(f"Best month:                  {month_sales.index[0]} (${month_sales.iloc[0]:,.2f})")
    print(f"Best day of week:            {day_sales.index[0]} (${day_sales.iloc[0]:,.2f})")
    print(f"Best shift:                  {shift_sales.index[0]} (${shift_sales.iloc[0]:,.2f})")
    print(f"Busiest register:            {register_counts.index[0]} ({int(register_counts.iloc[0]):,} receipts)")
    print(f"Top tender by net sales:     {tender_sales.index[0]} (${tender_sales.iloc[0]:,.2f})")
    print(f"Refund + void gross loss:    ${lost:,.2f}")
    print(
        f"Speed vs rating correlation: {correlation:.4f} "
        f"({strength} {direction})"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="City Pulse POS - business analysis pipeline"
    )
    parser.add_argument(
        "--city",
        default="ALL",
        help="Filter analysis to one city: ALL, Mumbai, Pune, Bengaluru, Delhi, Hyderabad",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    requested = args.city.strip()
    if requested.upper() == "ALL":
        city = "ALL"
    else:
        city = CITY_LOOKUP.get(requested.lower())
        if city is None:
            raise ValueError(
                f"Unknown city '{args.city}'. Choose from: ALL, {', '.join(CITY_ORDER)}"
            )

    print("=" * 76)
    print("CITY PULSE POS - BUSINESS ANALYSIS PIPELINE")
    print("=" * 76)
    print(f"Input : {CLEAN_PATH}")
    print(f"Scope : {city}")

    df = load_cleaned()
    df = apply_city_filter(df, city)
    settled = df[df["Receipt_Status"] == "Settled"].copy()

    if settled.empty:
        raise ValueError(f"No settled receipts found for scope: {city}")

    print(f"Rows in scope: {len(df):,} | Settled receipts: {len(settled):,}")

    executive_kpis(df, settled)
    city_and_region_leaderboard(settled)
    department_and_sku(settled)
    monthly_trend(settled)
    day_and_shift(settled)
    register_throughput(settled)
    status_audit(df)
    speed_vs_rating(df)
    promo_elasticity(settled)
    tender_adoption(settled)
    print_key_findings(df, settled, city)

    KPI_PATH.parent.mkdir(parents=True, exist_ok=True)
    kpi_frame = pd.DataFrame(kpi_rows, columns=["Section", "Entity", "Metric", "Value"])
    kpi_frame.to_csv(KPI_PATH, index=False)

    print("\n" + "=" * 76)
    print(f"KPI summary written to: {KPI_PATH}")
    print(f"KPI rows exported: {len(kpi_frame):,}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover - CLI guard
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
