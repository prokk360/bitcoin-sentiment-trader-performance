"""
feature_engineering.py
------------------------
Derives analytically useful features from the cleaned, merged trade data.

All features are computed directly from raw columns already present after
preprocessing - nothing here is assumed or fabricated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def add_trade_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-trade features used throughout the EDA and statistical
    analysis stages."""
    df = df.copy()

    # A trade is "realized" (closes/reduces a position) if its Direction is
    # one of the closing directions defined in config. Realized trades are
    # the only ones where closed_pnl is analytically meaningful.
    df["is_realized"] = df["direction"].isin(config.CLOSING_DIRECTIONS)

    df["is_win"] = np.where(df["is_realized"], df["closed_pnl"] > 0, np.nan)
    df["is_loss"] = np.where(df["is_realized"], df["closed_pnl"] < 0, np.nan)

    # Net PnL after fees - the actual economic outcome of a realized trade.
    df["net_pnl"] = df["closed_pnl"] - df["fee"]

    # Return on the notional traded, only meaningful for realized trades
    # with non-zero size (guards against division by zero on dust rows).
    safe_size = df["size_usd"].replace(0, np.nan)
    df["pnl_pct_of_size"] = np.where(df["is_realized"], df["closed_pnl"] / safe_size, np.nan)

    df["fee_pct_of_size"] = df["fee"] / safe_size

    df["is_weekend"] = df["timestamp"].dt.dayofweek.isin([5, 6])
    df["trade_direction_side"] = np.where(df["direction"].str.contains("Long"), "Long",
                                   np.where(df["direction"].str.contains("Short"), "Short", "Spot/Other"))

    return df


def build_daily_account_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to one row per (account, date) - the grain used for most
    of the sentiment-vs-performance statistical tests, since it avoids
    over-weighting accounts that simply trade more frequently on a given
    day."""
    realized = df[df["is_realized"]]

    daily = (
        realized.groupby(["account", "date", "classification"], observed=True)
        .agg(
            trades=("closed_pnl", "size"),
            wins=("is_win", "sum"),
            total_closed_pnl=("closed_pnl", "sum"),
            total_fees=("fee", "sum"),
            total_net_pnl=("net_pnl", "sum"),
            total_volume_usd=("size_usd", "sum"),
        )
        .reset_index()
    )
    daily["win_rate"] = daily["wins"] / daily["trades"]
    daily["is_profitable_day"] = daily["total_net_pnl"] > 0
    return daily


def build_sentiment_performance_table(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per sentiment class summarizing aggregate trader performance
    - the core table behind most of the report's headline findings."""
    summary = (
        daily.groupby("classification", observed=True)
        .agg(
            trading_days=("date", "nunique"),
            account_days=("account", "size"),
            avg_daily_win_rate=("win_rate", "mean"),
            median_daily_win_rate=("win_rate", "median"),
            avg_daily_net_pnl=("total_net_pnl", "mean"),
            median_daily_net_pnl=("total_net_pnl", "median"),
            total_net_pnl=("total_net_pnl", "sum"),
            total_volume_usd=("total_volume_usd", "sum"),
            pct_profitable_days=("is_profitable_day", "mean"),
        )
        .reset_index()
    )
    summary = summary.sort_values(
        "classification", key=lambda s: s.map({v: i for i, v in enumerate(config.SENTIMENT_ORDER)})
    )
    return summary


if __name__ == "__main__":
    merged = pd.read_csv(config.MERGED_TRADES_FILE, parse_dates=["timestamp"])
    merged["date"] = pd.to_datetime(merged["date"]).dt.date
    merged["classification"] = pd.Categorical(merged["classification"], categories=config.SENTIMENT_ORDER, ordered=True)

    trades = add_trade_level_features(merged)
    trades.to_csv(config.TRADES_WITH_FEATURES_FILE, index=False)

    daily = build_daily_account_summary(trades)
    daily.to_csv(config.DAILY_SUMMARY_FILE, index=False)

    summary = build_sentiment_performance_table(daily)
    summary.to_csv(config.SENTIMENT_SUMMARY_FILE, index=False)
    print(summary)
