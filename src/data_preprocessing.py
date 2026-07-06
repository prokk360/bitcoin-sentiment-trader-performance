"""
data_preprocessing.py
----------------------
Loading, cleaning, validation, and merging of the two raw data sources:

    1. fear_greed_index.csv   - daily Bitcoin market sentiment score
    2. historical_data.csv    - Hyperliquid tick-level trade executions

Design principles
~~~~~~~~~~~~~~~~~~
- Every cleaning step is explicit and logged so the transformation from raw
  to processed data is fully auditable (no silent modification of values).
- Nothing is deleted without a documented reason. Rows that look unusual
  (e.g. zero trade size) are investigated and classified rather than
  dropped blindly.
- Functions are pure where possible (input DataFrame -> output DataFrame)
  so they can be unit tested in isolation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class DataQualityReport:
    """Collects data-quality findings so they can be printed or exported
    instead of silently disappearing inside the cleaning functions."""

    notes: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        logger.info(message)
        self.notes.append(message)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"data_quality_note": self.notes})


# 1. Fear & Greed index

def load_fear_greed(path=config.FEAR_GREED_FILE, dqr: DataQualityReport | None = None) -> pd.DataFrame:
    """Load and clean the daily Fear & Greed sentiment index.

    Steps: parse dates, enforce dtypes, drop exact duplicates, sanity-check
    the 0-100 value range, and standardize category labels.
    """
    dqr = dqr or DataQualityReport()
    df = pd.read_csv(path)

    before = len(df)
    df = df.drop_duplicates()
    if before != len(df):
        dqr.log(f"fear_greed_index: removed {before - len(df)} exact duplicate rows.")

    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["classification"] = df["classification"].str.strip()

    out_of_range = df[(df["value"] < 0) | (df["value"] > 100)]
    if len(out_of_range):
        dqr.log(f"fear_greed_index: {len(out_of_range)} rows outside the valid 0-100 score range.")

    missing_dates = df["date"].isna().sum()
    if missing_dates:
        dqr.log(f"fear_greed_index: {missing_dates} rows with unparseable dates dropped.")
        df = df.dropna(subset=["date"])

    # Guarantee one sentiment reading per calendar day (keep first if dupes).
    dup_days = df.duplicated(subset=["date"]).sum()
    if dup_days:
        dqr.log(f"fear_greed_index: {dup_days} duplicate calendar-day entries collapsed to first occurrence.")
        df = df.drop_duplicates(subset=["date"], keep="first")

    df = df.sort_values("date").reset_index(drop=True)
    dqr.log(f"fear_greed_index: final shape {df.shape}, date range {df['date'].min()} to {df['date'].max()}.")
    return df[["date", "value", "classification"]]


# 2. Hyperliquid trade executions

def load_trades(path=config.HISTORICAL_TRADES_FILE, dqr: DataQualityReport | None = None) -> pd.DataFrame:
    """Load and clean the raw trade-execution log.

    Steps: standardize column names to snake_case, parse the IST timestamp,
    enforce numeric dtypes, remove exact duplicate executions, and flag
    (without deleting) rows with unusual values such as zero trade size.
    """
    dqr = dqr or DataQualityReport()
    df = pd.read_csv(path)

    rename_map = {
        "Account": "account",
        "Coin": "coin",
        "Execution Price": "execution_price",
        "Size Tokens": "size_tokens",
        "Size USD": "size_usd",
        "Side": "side",
        "Timestamp IST": "timestamp_ist_raw",
        "Start Position": "start_position",
        "Direction": "direction",
        "Closed PnL": "closed_pnl",
        "Transaction Hash": "tx_hash",
        "Order ID": "order_id",
        "Crossed": "crossed",
        "Fee": "fee",
        "Trade ID": "trade_id",
        "Timestamp": "timestamp_epoch_ms",
    }
    df = df.rename(columns=rename_map)

    before = len(df)
    df = df.drop_duplicates()
    if before != len(df):
        dqr.log(f"historical_data: removed {before - len(df)} exact duplicate execution rows.")

    # Timestamp parsing: the IST column is the authoritative, human-readable
    # field (day-first format). The epoch column is kept only as a secondary
    # reference since it appears truncated to millisecond-scale floats.
    df["timestamp"] = pd.to_datetime(df["timestamp_ist_raw"], format="%d-%m-%Y %H:%M", errors="coerce")
    bad_ts = df["timestamp"].isna().sum()
    if bad_ts:
        dqr.log(f"historical_data: {bad_ts} rows had unparseable timestamps and were dropped.")
        df = df.dropna(subset=["timestamp"])

    numeric_cols = ["execution_price", "size_tokens", "size_usd", "start_position",
                     "closed_pnl", "fee", "order_id", "trade_id"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["crossed"] = df["crossed"].astype(bool)
    df["side"] = df["side"].str.strip().str.upper()
    df["direction"] = df["direction"].str.strip()
    df["coin"] = df["coin"].str.strip()

    # Zero / near-zero size_usd rows: verified during EDA to correspond
    # exclusively to "Spot Dust Conversion" events (residual balances too
    # small to round to a cent), not data errors. They are flagged, not
    # removed, so downstream analysis can decide whether to exclude them.
    zero_size = (df["size_usd"] <= 0).sum()
    if zero_size:
        dust_share = (df.loc[df["size_usd"] <= 0, "direction"] == "Spot Dust Conversion").mean()
        dqr.log(
            f"historical_data: {zero_size} rows have size_usd <= 0; "
            f"{dust_share:.0%} of these are legitimate 'Spot Dust Conversion' events."
        )

    negative_price = (df["execution_price"] < 0).sum()
    if negative_price:
        dqr.log(f"historical_data: {negative_price} rows have a negative execution price (data error) - dropped.")
        df = df[df["execution_price"] >= 0]

    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_name()

    dqr.log(f"historical_data: final shape {df.shape}, {df['account'].nunique()} unique accounts, "
            f"{df['coin'].nunique()} unique symbols, date range {df['date'].min()} to {df['date'].max()}.")

    return df


# ---------------------------------------------------------------------------
# 3. Outlier detection (flag only, IQR-based, reported not silently dropped)
# ---------------------------------------------------------------------------
def flag_outliers(df: pd.DataFrame, column: str, factor: float = 3.0) -> pd.Series:
    """Return a boolean mask flagging extreme outliers in `column` using an
    IQR rule. A wide factor (3x IQR, vs. the conventional 1.5x) is used
    deliberately: crypto trade size and PnL distributions are naturally
    fat-tailed, and a 1.5x rule would flag routine large trades as errors.
    """
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    return (df[column] < lower) | (df[column] > upper)


# ---------------------------------------------------------------------------
# 4. Merge trades with daily sentiment
# ---------------------------------------------------------------------------
def merge_trades_with_sentiment(trades: pd.DataFrame, sentiment: pd.DataFrame,
                                 dqr: DataQualityReport | None = None) -> pd.DataFrame:
    """Left-join each trade to that calendar day's sentiment reading."""
    dqr = dqr or DataQualityReport()
    merged = trades.merge(sentiment, on="date", how="left")

    unmatched = merged["classification"].isna().sum()
    if unmatched:
        dqr.log(f"merge: {unmatched} trades ({unmatched/len(merged):.2%}) have no matching sentiment "
                 f"reading for their trade date and were dropped from sentiment-based analysis.")
    merged_complete = merged.dropna(subset=["classification"]).copy()

    merged_complete["classification"] = pd.Categorical(
        merged_complete["classification"], categories=config.SENTIMENT_ORDER, ordered=True
    )
    dqr.log(f"merge: final merged dataset shape {merged_complete.shape}.")
    return merged_complete


# ---------------------------------------------------------------------------
# 5. Orchestration
# ---------------------------------------------------------------------------
def run_preprocessing() -> tuple[pd.DataFrame, DataQualityReport]:
    """Full preprocessing pipeline: load both sources, clean, merge, and
    persist the result to data/processed/merged_trades.csv."""
    dqr = DataQualityReport()
    sentiment = load_fear_greed(dqr=dqr)
    trades = load_trades(dqr=dqr)

    size_outliers = flag_outliers(trades, "size_usd")
    pnl_outliers = flag_outliers(trades, "closed_pnl")
    dqr.log(f"outliers: {size_outliers.sum()} trades ({size_outliers.mean():.2%}) flagged as extreme "
             f"on trade size (kept in dataset, tagged via 'size_outlier' column).")
    dqr.log(f"outliers: {pnl_outliers.sum()} trades ({pnl_outliers.mean():.2%}) flagged as extreme "
             f"on realized PnL (kept in dataset, tagged via 'pnl_outlier' column).")
    trades["size_outlier"] = size_outliers
    trades["pnl_outlier"] = pnl_outliers

    merged = merge_trades_with_sentiment(trades, sentiment, dqr=dqr)
    merged.to_csv(config.MERGED_TRADES_FILE, index=False)
    dqr.to_frame().to_csv(config.TABLES_DIR / "data_quality_report.csv", index=False)

    return merged, dqr


if __name__ == "__main__":
    merged_df, report = run_preprocessing()
    print(merged_df.head())
