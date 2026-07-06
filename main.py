"""
main.py
-------
End-to-end pipeline entry point. Running this script reproduces every
processed dataset, table, and figure in the repository from the two raw
CSV files in data/raw/.

Usage:
    python main.py
"""

from src.data_preprocessing import run_preprocessing
from src.feature_engineering import (
    add_trade_level_features,
    build_daily_account_summary,
    build_sentiment_performance_table,
)
from src.eda import run_eda
from src.statistical_analysis import run_statistical_analysis
from src import config


def main() -> None:
    print("=" * 70)
    print("STEP 1/4 — Data preprocessing & merging")
    print("=" * 70)
    merged, dqr = run_preprocessing()

    print("\n" + "=" * 70)
    print("STEP 2/4 — Feature engineering")
    print("=" * 70)
    trades = add_trade_level_features(merged)
    trades.to_csv(config.TRADES_WITH_FEATURES_FILE, index=False)
    daily = build_daily_account_summary(trades)
    daily.to_csv(config.DAILY_SUMMARY_FILE, index=False)
    sentiment_summary = build_sentiment_performance_table(daily)
    sentiment_summary.to_csv(config.SENTIMENT_SUMMARY_FILE, index=False)
    print(sentiment_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("STEP 3/4 — Exploratory Data Analysis (figures -> outputs/figures)")
    print("=" * 70)
    run_eda()

    print("\n" + "=" * 70)
    print("STEP 4/4 — Statistical analysis (tables -> outputs/tables)")
    print("=" * 70)
    run_statistical_analysis()

    print("\nPipeline complete. See outputs/figures and outputs/tables for results.")


if __name__ == "__main__":
    main()
