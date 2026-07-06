"""
eda.py
------
Exploratory Data Analysis: generates all figures used in the README and
final report. Each function builds one figure and saves it via
visualization.savefig so figures land in outputs/figures/.

Run as a script to regenerate every figure from the processed dataset.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.visualization import SENTIMENT_PALETTE, savefig, set_style


def plot_sentiment_timeline(sentiment: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(pd.to_datetime(sentiment["date"]), sentiment["value"], color="#34495E", lw=1)
    ax.axhspan(0, 25, color=SENTIMENT_PALETTE["Extreme Fear"], alpha=0.15)
    ax.axhspan(25, 45, color=SENTIMENT_PALETTE["Fear"], alpha=0.15)
    ax.axhspan(45, 55, color=SENTIMENT_PALETTE["Neutral"], alpha=0.15)
    ax.axhspan(55, 75, color=SENTIMENT_PALETTE["Greed"], alpha=0.15)
    ax.axhspan(75, 100, color=SENTIMENT_PALETTE["Extreme Greed"], alpha=0.15)
    ax.set_ylim(0, 100)
    ax.set_title("Bitcoin Fear & Greed Index (2018-2025)")
    ax.set_ylabel("Index value (0=Extreme Fear, 100=Extreme Greed)")
    ax.set_xlabel("")
    savefig(fig, "01_sentiment_timeline")


def plot_sentiment_distribution(sentiment: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = sentiment["classification"].value_counts().reindex(config.SENTIMENT_ORDER)
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                palette=SENTIMENT_PALETTE, legend=False, ax=ax)
    ax.set_title("Frequency of Each Sentiment Class (full history)")
    ax.set_ylabel("Number of days")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "02_sentiment_class_frequency")


def plot_trade_volume_by_sentiment(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    vol = daily.groupby("classification", observed=True)["total_volume_usd"].sum().reindex(config.SENTIMENT_ORDER)
    sns.barplot(x=vol.index, y=vol.values / 1e6, hue=vol.index,
                palette=SENTIMENT_PALETTE, legend=False, ax=ax)
    ax.set_title("Total Trading Volume by Market Sentiment")
    ax.set_ylabel("Volume (USD, millions)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "03_volume_by_sentiment")


def plot_winrate_by_sentiment(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=daily, x="classification", y="win_rate", hue="classification",
                order=config.SENTIMENT_ORDER, palette=SENTIMENT_PALETTE, legend=False, ax=ax)
    ax.set_title("Distribution of Daily Win Rate by Market Sentiment")
    ax.set_ylabel("Win rate (per account-day)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "04_winrate_by_sentiment_boxplot")


def plot_avg_pnl_by_sentiment(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = daily.groupby("classification", observed=True)["total_net_pnl"].mean().reindex(config.SENTIMENT_ORDER)
    colors = [SENTIMENT_PALETTE[c] for c in agg.index]
    ax.bar(agg.index, agg.values, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Average Net PnL per Account-Day by Market Sentiment")
    ax.set_ylabel("Average net PnL (USD)")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "05_avg_net_pnl_by_sentiment")


def plot_pnl_distribution_by_sentiment(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    clipped = daily.copy()
    lo, hi = clipped["total_net_pnl"].quantile([0.02, 0.98])
    clipped["total_net_pnl_clipped"] = clipped["total_net_pnl"].clip(lo, hi)
    sns.violinplot(data=clipped, x="classification", y="total_net_pnl_clipped", hue="classification",
                   order=config.SENTIMENT_ORDER, palette=SENTIMENT_PALETTE, legend=False, ax=ax, cut=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Net PnL per Account-Day by Sentiment (2nd-98th percentile)")
    ax.set_ylabel("Net PnL (USD)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "06_pnl_distribution_by_sentiment")


def plot_trade_size_by_sentiment(trades: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = trades.groupby("classification", observed=True)["size_usd"].median().reindex(config.SENTIMENT_ORDER)
    colors = [SENTIMENT_PALETTE[c] for c in agg.index]
    ax.bar(agg.index, agg.values, color=colors)
    ax.set_title("Median Trade Size by Market Sentiment (Risk-Taking Proxy)")
    ax.set_ylabel("Median trade size (USD)")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "07_median_trade_size_by_sentiment")


def plot_long_short_mix_by_sentiment(trades: pd.DataFrame) -> None:
    dir_trades = trades[trades["trade_direction_side"].isin(["Long", "Short"])]
    mix = (dir_trades.groupby(["classification", "trade_direction_side"], observed=True)
           .size().unstack(fill_value=0))
    mix_pct = mix.div(mix.sum(axis=1), axis=0).reindex(config.SENTIMENT_ORDER) * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    mix_pct.plot(kind="bar", stacked=True, ax=ax, color=["#2E86C1", "#CB4335"])
    ax.set_title("Long vs Short Trade Mix by Market Sentiment")
    ax.set_ylabel("Share of trades (%)")
    ax.set_xlabel("")
    ax.legend(title="")
    ax.tick_params(axis="x", rotation=20)
    savefig(fig, "08_long_short_mix_by_sentiment")


def plot_correlation_scatter(daily_by_date: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(daily_by_date["value"], daily_by_date["net_pnl_sum"], alpha=0.5, s=25, color="#2E86C1")
    z = np.polyfit(daily_by_date["value"], daily_by_date["net_pnl_sum"], 1)
    xs = np.linspace(daily_by_date["value"].min(), daily_by_date["value"].max(), 50)
    ax.plot(xs, np.poly1d(z)(xs), color="#CB4335", lw=2, label="linear trend")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Fear & Greed Index value (0-100)")
    ax.set_ylabel("Total market-wide net PnL that day (USD)")
    ax.set_title("Daily Sentiment Score vs. Aggregate Trader PnL")
    ax.legend()
    savefig(fig, "09_sentiment_score_vs_daily_pnl_scatter")


def plot_activity_heatmap(trades: pd.DataFrame) -> None:
    order_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = trades.pivot_table(index="day_of_week", columns="hour", values="account",
                                aggfunc="count", observed=True).reindex(order_days)
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(pivot, cmap="YlGnBu", ax=ax, cbar_kws={"label": "Number of trades"})
    ax.set_title("Trading Activity Heatmap (Hour of Day x Day of Week, IST)")
    ax.set_xlabel("Hour of day (IST)")
    ax.set_ylabel("")
    savefig(fig, "10_activity_heatmap")


def plot_account_behavior_scatter(account_summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(account_summary["avg_sentiment_value"], account_summary["overall_win_rate"],
                     s=account_summary["total_volume_usd"] / account_summary["total_volume_usd"].max() * 800 + 30,
                     alpha=0.6, c=account_summary["total_net_pnl"], cmap="RdYlGn",
                     vmin=-account_summary["total_net_pnl"].abs().quantile(0.9),
                     vmax=account_summary["total_net_pnl"].abs().quantile(0.9))
    ax.set_xlabel("Average sentiment score of days traded (0-100)")
    ax.set_ylabel("Overall win rate")
    ax.set_title("Trader Behavior: Avg. Sentiment Traded vs. Win Rate\n(bubble size = volume, color = total net PnL)")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Total net PnL (USD)")
    savefig(fig, "11_account_behavior_bubble")


def run_eda() -> None:
    set_style()

    sentiment = pd.read_csv(config.FEAR_GREED_FILE)
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.date
    sentiment["classification"] = sentiment["classification"].str.strip()

    trades = pd.read_csv(config.TRADES_WITH_FEATURES_FILE, parse_dates=["timestamp"])
    trades["date"] = pd.to_datetime(trades["date"]).dt.date
    trades["classification"] = pd.Categorical(trades["classification"], categories=config.SENTIMENT_ORDER, ordered=True)

    daily = pd.read_csv(config.DAILY_SUMMARY_FILE)
    daily["date"] = pd.to_datetime(daily["date"]).dt.date
    daily["classification"] = pd.Categorical(daily["classification"], categories=config.SENTIMENT_ORDER, ordered=True)

    plot_sentiment_timeline(sentiment)
    plot_sentiment_distribution(sentiment)
    plot_trade_volume_by_sentiment(daily)
    plot_winrate_by_sentiment(daily)
    plot_avg_pnl_by_sentiment(daily)
    plot_pnl_distribution_by_sentiment(daily)
    plot_trade_size_by_sentiment(trades)
    plot_long_short_mix_by_sentiment(trades)

    daily_by_date = (
        daily.groupby("date", observed=True)
        .agg(net_pnl_sum=("total_net_pnl", "sum"))
        .reset_index()
        .merge(sentiment[["date", "value"]], on="date", how="left")
        .dropna(subset=["value"])
    )
    plot_correlation_scatter(daily_by_date)
    plot_activity_heatmap(trades)

    account_summary = (
        trades.groupby("account")
        .agg(avg_sentiment_value=("value", "mean"),
             total_volume_usd=("size_usd", "sum"),
             total_net_pnl=("net_pnl", "sum"))
        .reset_index()
    )
    realized = trades[trades["is_realized"] == True]  # noqa: E712
    win_rate_by_acc = realized.groupby("account")["is_win"].mean().rename("overall_win_rate")
    account_summary = account_summary.merge(win_rate_by_acc, on="account", how="left")
    account_summary.to_csv(config.TABLES_DIR / "account_level_summary.csv", index=False)
    plot_account_behavior_scatter(account_summary)


if __name__ == "__main__":
    run_eda()
