"""
test_data_pipeline.py
-----------------------
Lightweight sanity tests for the preprocessing and feature engineering
pipeline. Run with: pytest tests/

These are not exhaustive unit tests, but they catch the most likely
regressions: broken merges, unexpected nulls, and out-of-range values.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_preprocessing import load_fear_greed, load_trades, merge_trades_with_sentiment
from src.feature_engineering import add_trade_level_features, build_daily_account_summary


def test_fear_greed_values_in_range():
    sentiment = load_fear_greed()
    assert sentiment["value"].between(0, 100).all()


def test_fear_greed_no_duplicate_dates():
    sentiment = load_fear_greed()
    assert sentiment["date"].is_unique


def test_trades_no_negative_price():
    trades = load_trades()
    assert (trades["execution_price"] >= 0).all()


def test_merge_preserves_most_rows():
    sentiment = load_fear_greed()
    trades = load_trades()
    merged = merge_trades_with_sentiment(trades, sentiment)
    # We expect to keep at least 99% of trades after the sentiment join.
    assert len(merged) / len(trades) > 0.99


def test_feature_engineering_win_loss_mutually_exclusive():
    sentiment = load_fear_greed()
    trades = load_trades()
    merged = merge_trades_with_sentiment(trades, sentiment)
    feat = add_trade_level_features(merged)
    realized = feat[feat["is_realized"]]
    both_true = (realized["is_win"] == True) & (realized["is_loss"] == True)  # noqa: E712
    assert not both_true.any()


def test_daily_summary_win_rate_bounded():
    sentiment = load_fear_greed()
    trades = load_trades()
    merged = merge_trades_with_sentiment(trades, sentiment)
    feat = add_trade_level_features(merged)
    daily = build_daily_account_summary(feat)
    assert daily["win_rate"].between(0, 1).all()


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
