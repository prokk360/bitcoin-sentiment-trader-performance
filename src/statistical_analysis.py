"""
statistical_analysis.py
-------------------------
Descriptive statistics, correlation analysis, and hypothesis testing for the
relationship between Bitcoin market sentiment and trader performance.

All tests are computed on the (account, date) grain produced by
feature_engineering.build_daily_account_summary, which prevents accounts
that simply trade more often from dominating the sentiment-level averages.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def descriptive_statistics(daily: pd.DataFrame) -> pd.DataFrame:
    """Full descriptive statistics table (mean, std, quartiles, skew) for
    win rate and net PnL, split by sentiment class."""
    desc = (
        daily.groupby("classification", observed=True)[["win_rate", "total_net_pnl"]]
        .describe(percentiles=[0.25, 0.5, 0.75])
    )
    return desc.reindex(config.SENTIMENT_ORDER)


def correlation_analysis(daily: pd.DataFrame, sentiment: pd.DataFrame) -> dict:
    """Pearson and Spearman correlation between the raw 0-100 sentiment
    score and same-day aggregate performance metrics, at the market level
    (all accounts pooled per date) to avoid pseudo-replication across the
    many rows per account-day."""
    by_date = (
        daily.groupby("date", observed=True)
        .agg(net_pnl_sum=("total_net_pnl", "sum"),
             win_rate_mean=("win_rate", "mean"),
             volume_sum=("total_volume_usd", "sum"))
        .reset_index()
        .merge(sentiment[["date", "value"]], on="date", how="left")
        .dropna(subset=["value"])
    )

    results = {}
    for metric in ["net_pnl_sum", "win_rate_mean", "volume_sum"]:
        pear_r, pear_p = stats.pearsonr(by_date["value"], by_date[metric])
        spear_r, spear_p = stats.spearmanr(by_date["value"], by_date[metric])
        results[metric] = {
            "pearson_r": round(pear_r, 4), "pearson_p": round(pear_p, 4),
            "spearman_r": round(spear_r, 4), "spearman_p": round(spear_p, 4),
            "n": len(by_date),
        }
    return results


def hypothesis_tests(daily: pd.DataFrame) -> dict:
    """
    Three hypothesis tests addressing whether sentiment class relates to
    trader performance:

    1. Kruskal-Wallis H-test: does win_rate differ across the 5 sentiment
       classes? (non-parametric ANOVA analogue - safer given the skew in
       win-rate/PnL data).
    2. Kruskal-Wallis H-test: does daily net PnL differ across the 5
       sentiment classes?
    3. Mann-Whitney U test: Extreme Fear vs. Extreme Greed net PnL, the two
       behaviorally opposite regimes.
    4. Chi-square test of independence: is the proportion of profitable
       account-days independent of sentiment class?
    """
    groups_wr = [g["win_rate"].dropna().values for _, g in daily.groupby("classification", observed=True)]
    groups_pnl = [g["total_net_pnl"].dropna().values for _, g in daily.groupby("classification", observed=True)]

    h_wr, p_wr = stats.kruskal(*groups_wr)
    h_pnl, p_pnl = stats.kruskal(*groups_pnl)

    ef = daily.loc[daily["classification"] == "Extreme Fear", "total_net_pnl"]
    eg = daily.loc[daily["classification"] == "Extreme Greed", "total_net_pnl"]
    u_stat, u_p = stats.mannwhitneyu(ef, eg, alternative="two-sided")

    contingency = pd.crosstab(daily["classification"], daily["is_profitable_day"])
    chi2, chi_p, dof, _ = stats.chi2_contingency(contingency)

    return {
        "kruskal_wallis_win_rate_by_sentiment": {"H": round(h_wr, 4), "p_value": round(p_wr, 6),
                                                   "significant_at_0.05": bool(p_wr < 0.05)},
        "kruskal_wallis_net_pnl_by_sentiment": {"H": round(h_pnl, 4), "p_value": round(p_pnl, 6),
                                                  "significant_at_0.05": bool(p_pnl < 0.05)},
        "mannwhitney_extreme_fear_vs_extreme_greed_pnl": {
            "U": round(u_stat, 2), "p_value": round(u_p, 6),
            "significant_at_0.05": bool(u_p < 0.05),
            "median_extreme_fear": round(ef.median(), 2), "median_extreme_greed": round(eg.median(), 2),
        },
        "chi_square_profitable_day_vs_sentiment": {
            "chi2": round(chi2, 4), "dof": dof, "p_value": round(chi_p, 6),
            "significant_at_0.05": bool(chi_p < 0.05),
        },
    }


def profitability_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    """Risk/return style metrics per sentiment class: mean/std of daily net
    PnL (per account-day), a Sharpe-like ratio, and max drawdown-style worst
    day, giving a risk-adjusted view rather than raw averages alone."""
    rows = []
    for cls in config.SENTIMENT_ORDER:
        sub = daily.loc[daily["classification"] == cls, "total_net_pnl"]
        if len(sub) == 0:
            continue
        mean, std = sub.mean(), sub.std()
        rows.append({
            "classification": cls,
            "n_account_days": len(sub),
            "mean_net_pnl": mean,
            "std_net_pnl": std,
            "sharpe_like_ratio": mean / std if std else np.nan,
            "worst_day_pnl": sub.min(),
            "best_day_pnl": sub.max(),
            "pct_profitable": (sub > 0).mean(),
        })
    return pd.DataFrame(rows)


def run_statistical_analysis() -> dict:
    daily = pd.read_csv(config.DAILY_SUMMARY_FILE)
    daily["date"] = pd.to_datetime(daily["date"]).dt.date
    daily["classification"] = pd.Categorical(daily["classification"], categories=config.SENTIMENT_ORDER, ordered=True)

    sentiment = pd.read_csv(config.FEAR_GREED_FILE)
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.date

    desc = descriptive_statistics(daily)
    desc.to_csv(config.TABLES_DIR / "descriptive_statistics.csv")

    corr = correlation_analysis(daily, sentiment)
    tests = hypothesis_tests(daily)
    profitability = profitability_metrics(daily)
    profitability.to_csv(config.TABLES_DIR / "profitability_metrics.csv", index=False)

    report = {"correlation_analysis": corr, "hypothesis_tests": tests}
    with open(config.TABLES_DIR / "statistical_analysis_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    result = run_statistical_analysis()
    print(json.dumps(result, indent=2))
