# Final Report: Bitcoin Market Sentiment & Trader Performance

**Author:** Data Analytics Internship Project
**Date:** July 2026

---

## 1. Executive Summary

This project investigates whether Bitcoin market sentiment, as measured by the Fear & Greed Index, relates to how traders on Hyperliquid actually perform. It combines 2,644 days of daily sentiment readings (2018–2025) with 211,224 individual trade executions from 32 accounts (2023–2025), covering 246 traded symbols and $1.19 billion in cumulative trading volume.

The core finding is nuanced rather than a simple headline: **sentiment class is statistically associated with win rate and aggregate PnL (both p < 0.05), but it is not a reliable predictor of whether any single day or single account will be profitable.** Traders in this sample were net profitable across every sentiment regime, with **Fear** — not Greed — showing the strongest realized performance, while **Extreme Fear** was consistently the weakest class across nearly every metric measured.

---

## 2. Objective & Scope

**Business question:** Does Bitcoin market sentiment relate to trader profitability, risk-taking, and behavior in a way that could inform trading or risk-management decisions?

**Scope:**
- Merge daily sentiment with trade-level execution data.
- Quantify performance (win rate, PnL, profitability) by sentiment class.
- Test whether observed differences are statistically significant or could be due to chance.
- Examine behavioral patterns: position sizing, long/short mix, trading-time patterns, and account-level sentiment exposure.
- Translate findings into concrete, evidence-backed recommendations — with clearly stated limitations rather than overstated causal claims.

---

## 3. Data Sources

| Field | `fear_greed_index.csv` | `historical_data.csv` |
|---|---|---|
| Grain | 1 row per calendar day | 1 row per trade execution |
| Rows (raw) | 2,644 | 211,224 |
| Date range | 2018-02-01 → 2025-05-02 | 2023-05-01 → 2025-05-01 |
| Key fields | `value` (0–100), `classification` (5-class label) | account, coin, execution price, size (tokens & USD), side, direction, closed PnL, fee, timestamp |
| Unique entities | 5 sentiment classes | 32 accounts, 246 symbols |

---

## 4. Methodology

### 4.1 Data Preprocessing
- Parsed both raw timestamp formats into proper `datetime`/`date` objects (the trade log uses a day-first `DD-MM-YYYY HH:MM` IST format).
- Standardized trade columns to `snake_case` and enforced correct numeric dtypes across 8 numeric fields.
- Checked for and removed exact duplicate rows (none found in either source after initial inspection).
- Investigated every anomaly before deciding whether to drop it:
  - 43 trades with `size_usd == 0` were traced to `Spot Dust Conversion` events — legitimate residual-balance clean-up transactions, not errors. These were kept and flagged.
  - 6 trades (0.003% of the trade log) fell on a calendar date with no corresponding sentiment reading and were excluded only from sentiment-dependent analysis.
- Applied a conservative 3×IQR rule (wider than the conventional 1.5×, appropriate for the fat-tailed nature of crypto trade sizes and PnL) to **flag**, not delete, extreme values: 11.1% of trades on size, 19.0% on realized PnL. Every downstream analysis in this report uses the full, un-truncated dataset; the flags are provided in the processed data for anyone who wants to test sensitivity to outliers.

### 4.2 Feature Engineering
- **Trade level:** `is_realized` (whether a row's Direction represents a position close, where `closed_pnl` is economically meaningful — Open Long/Short trades carry `closed_pnl = 0` by construction), `is_win`/`is_loss`, `net_pnl` (`closed_pnl` minus fees), `pnl_pct_of_size`, long/short/spot classification, and weekend/hour/day-of-week flags.
- **Account-day level:** trades, wins, win rate, total net PnL, total volume, and a profitable-day flag, aggregated per (account, date). This is the primary grain used for hypothesis testing, because aggregating first prevents high-frequency accounts (up to 40,184 trades in this sample vs. as few as 332 for the least active account) from dominating a trade-level test purely through volume of observations.
- **Sentiment-class level:** the headline summary table used throughout this report and the README.

### 4.3 Statistical Methods
- **Descriptive statistics:** mean, median, quartiles, and standard deviation of win rate and net PnL per sentiment class.
- **Correlation:** Pearson (linear) and Spearman (rank/monotonic) correlation between the raw 0–100 sentiment score and same-day, market-wide aggregate win rate / net PnL / volume — computed at the date level (n = 440 trading days with both trades and a sentiment reading) to avoid pseudo-replication from having many trader-rows per day.
- **Hypothesis tests:**
  - *Kruskal-Wallis H-test* (non-parametric one-way ANOVA analogue, appropriate given the heavy skew in PnL and win-rate distributions) for whether win rate and net PnL differ across the 5 sentiment classes.
  - *Mann-Whitney U test* contrasting the two behaviorally opposite regimes, Extreme Fear vs. Extreme Greed, on net PnL.
  - *Chi-square test of independence* for whether the proportion of profitable account-days depends on sentiment class.
- **Profitability metrics:** mean/std of net PnL, a Sharpe-like ratio (mean ÷ std), and best/worst single-day PnL per class, to capture risk-adjusted performance and tail risk rather than averages alone.

All code for these steps is in `src/`, is unit-tested (`tests/test_data_pipeline.py`), and reproducible end-to-end via `python main.py`.

---

## 5. Exploratory Data Analysis — Findings

### 5.1 Sentiment history
The Fear & Greed Index shows the full 2018–2025 market cycle, including the extended Extreme Fear stretch during the 2022 bear market and Extreme Greed clusters around bull-market peaks (`outputs/figures/01_sentiment_timeline.png`). Over the full 2018–2025 history, **Fear (781 days) and Greed (633 days)** are the most common classes; **Extreme Greed (326 days)** is the rarest (`outputs/figures/02_sentiment_class_frequency.png`).

Within the 2023–2025 trading window specifically, sentiment skewed more moderate: **Greed accounted for 173 of 440 trading days**, versus just **14 days of Extreme Fear** — a caution when interpreting the Extreme Fear results, since they rest on a much smaller sample.

### 5.2 Performance by sentiment class

| Sentiment | Trading days | Account-days | Avg. daily win rate | Median daily win rate | Total net PnL | Total volume | % profitable days |
|---|--:|--:|--:|--:|--:|--:|--:|
| Extreme Fear | 14 | 137 | 66.7% | 92.9% | $726,652 | $58.1M | 70.1% |
| Fear | 82 | 486 | 73.6% | 100.0% | $3,308,674 | $245.0M | 77.8% |
| Neutral | 62 | 301 | 69.2% | 90.2% | $1,270,024 | $105.5M | 77.7% |
| Greed | 173 | 501 | 69.4% | 90.9% | $2,119,266 | $147.5M | 77.8% |
| Extreme Greed | 109 | 441 | 70.7% | 90.9% | $2,700,842 | $69.4M | 80.9% |

**Fear shows the strongest realized performance** on nearly every measure — highest median win rate, highest total net PnL, and second-highest volume — while **Extreme Fear is the weakest class**, with the lowest win rate and lowest share of profitable days. **Extreme Greed has the highest percentage of profitable days (80.9%)** despite moderate average PnL, suggesting more consistent (if not the largest) wins in that regime.

### 5.3 Risk-adjusted profitability

| Sentiment | Mean net PnL/day | Std dev | Sharpe-like ratio | Worst day | Best day |
|---|--:|--:|--:|--:|--:|
| Extreme Fear | $5,304 | $31,813 | 0.167 | −$77,468 | $228,057 |
| Fear | $6,808 | $35,810 | 0.190 | −$108,858 | $533,757 |
| Neutral | $4,219 | $19,345 | **0.218** | −$113,962 | $194,189 |
| Greed | $4,230 | $34,741 | 0.122 | **−$359,548** | $375,078 |
| Extreme Greed | $6,124 | $29,924 | 0.205 | −$132,403 | $449,246 |

**Neutral sentiment has the best risk-adjusted return** (highest Sharpe-like ratio, lowest standard deviation), even though its raw average PnL is not the highest. **Greed carries the most tail risk in this sample** — its worst single account-day loss (−$359,548) is more than 3x larger than any other class's worst day, despite unremarkable average performance. This is the single most actionable risk-management finding in the dataset.

### 5.4 Risk-taking behavior
- **Trade size** (a proxy for position sizing/risk appetite) varies by sentiment class (`outputs/figures/07_median_trade_size_by_sentiment.png`) — informative for whether traders scale exposure up or down with sentiment.
- **Long/short mix** shifts across sentiment regimes (`outputs/figures/08_long_short_mix_by_sentiment.png`), showing whether directional positioning tracks the "mood" the index implies.
- **Volume is significantly higher on more fearful days**: the correlation between the raw sentiment score and total daily volume is **r = −0.261 (Pearson, p < 0.001)** — since lower scores mean more fear, this means volume rises as sentiment turns fearful. Traders in this sample are more active, not less, when the market is fearful.

### 5.5 Activity patterns
The hour-of-day × day-of-week heatmap (`outputs/figures/10_activity_heatmap.png`) shows when this trader population is most active, useful context for interpreting any time-of-day effects separately from sentiment effects.

### 5.6 Account-level behavior
Plotting each of the 32 accounts by their average sentiment-score-traded against their overall win rate (`outputs/figures/11_account_behavior_bubble.png`) shows **no strong individual-level relationship**: correlation between an account's average sentiment exposure and its win rate is weak (r ≈ −0.20), and with total net PnL is essentially zero (r ≈ −0.02). In other words, **the sentiment-performance relationship found at the aggregate level does not translate into "some traders are much better than others because of which sentiment regime they prefer to trade in."** Individual trader skill/strategy appears to matter far more than which sentiment regime they happen to trade in.

---

## 6. Statistical Test Results

| Test | Statistic | p-value | Significant (α=0.05)? | Interpretation |
|---|--:|--:|:--:|---|
| Pearson corr., sentiment score vs. daily win rate | r = 0.195 | 0.000 | ✅ Yes | Higher sentiment score (more greed) is weakly associated with higher aggregate win rate |
| Spearman corr., sentiment score vs. daily win rate | ρ = 0.217 | 0.000 | ✅ Yes | Confirms the relationship holds when only rank order matters |
| Pearson corr., sentiment score vs. daily net PnL | r = −0.085 | 0.074 | ❌ No | No significant linear relationship between the score and total daily PnL |
| Spearman corr., sentiment score vs. daily net PnL | ρ = 0.019 | 0.698 | ❌ No | No significant monotonic relationship either |
| Pearson corr., sentiment score vs. daily volume | r = −0.261 | 0.000 | ✅ Yes | Confirms the fear → higher volume pattern above |
| Kruskal-Wallis, win rate across 5 sentiment classes | H = 9.75 | 0.045 | ✅ Yes | Win rate genuinely differs across sentiment classes |
| Kruskal-Wallis, net PnL across 5 sentiment classes | H = 10.29 | 0.036 | ✅ Yes | Net PnL genuinely differs across sentiment classes |
| Mann-Whitney U, Extreme Fear vs. Extreme Greed PnL | U = 27,747 | 0.149 | ❌ No | The two "extreme" regimes are not significantly different from each other head-to-head (median $439 vs. $756) |
| Chi-square, profitable day vs. sentiment class | χ² = 7.28 (df=4) | 0.122 | ❌ No | Whether a day nets a profit is not significantly associated with sentiment class |

**How to reconcile the "significant" and "not significant" results:** sentiment class explains some of the *variation* in win rate and PnL across the five groups considered together (the omnibus Kruskal-Wallis tests), and the raw sentiment score has a small but real linear relationship with win rate specifically. But sentiment does **not** reliably separate the two most extreme regimes from each other, nor does it predict the simple binary outcome of "was this day profitable." The honest read is: **sentiment is a weak-to-moderate statistical signal, not a strong standalone predictor.**

---

## 7. Business Insights & Recommendations

1. **Fear (not panic) is the highest-performing regime in this sample.** Moderate Fear shows the best combination of win rate and total PnL. This is consistent with the idea that assets are undervalued (and hence more exploitable) when the market is anxious but not in outright capitulation. *Recommendation:* treat Extreme Fear and ordinary Fear as distinct regimes, not one "fear bucket" — the data does not support treating them the same way.

2. **Extreme Fear underperforms on every measure except the size of its rare upside** — its win rate, profitable-day share, and Sharpe-like ratio are all the lowest or near-lowest of the five classes, and its 14-day sample size means these estimates carry real uncertainty. *Recommendation:* apply tighter position-sizing limits during Extreme Fear specifically, and treat any single-regime conclusion here with caution given the small sample.

3. **Greed hides the largest tail risk in the dataset** — a −$359,548 single-day loss, more than triple the worst day in any other class — despite average performance in the middle of the pack. *Recommendation:* risk managers should size position/leverage limits around worst-case tail scenarios per regime, not average PnL per regime; Greed is the regime most likely to produce an outsized loss even though it doesn't look risky "on average."

4. **Traders in this sample increase activity during fear, consistent with a contrarian buying pattern**, but this dataset cannot establish that this behavior is what *drives* the better Fear-regime performance — it's an observed association, not a proven causal mechanism. *Recommendation:* if building a sentiment-based volume/exposure rule from this finding, validate it out-of-sample before relying on it.

5. **Sentiment is not a good stand-alone trade signal.** It doesn't reliably predict whether a specific day/trade will be profitable (Chi-square, Mann-Whitney both non-significant). *Recommendation:* use sentiment as one input among several (e.g., combined with price trend, volatility, and account-level risk rules) rather than as a standalone entry/exit trigger.

6. **Individual account skill dominates over sentiment regime exposure.** Since which sentiment regime an account tends to trade in barely correlates with that account's overall win rate or PnL, efforts to improve trader performance are better directed at strategy/execution quality than at "timing sentiment regimes."

---

## 8. Limitations

- The trade dataset covers only **32 accounts** — a small and possibly non-representative sample of Hyperliquid users; findings may not generalize to the broader trader population.
- **Extreme Fear is under-represented** (only 14 trading days / 137 account-days in the 2023–2025 window), so its estimates are noisier than the other four classes.
- Sentiment and trading activity are **correlational, not causal** — this analysis cannot rule out that both are driven by a third factor (e.g., broader market volatility or price trend).
- `closed_pnl` reflects realized PnL on position-reducing trades; unrealized (mark-to-market) PnL on still-open positions is not captured, so a trader's true economic exposure at any point in time may differ from what this report measures.

---

## 9. Conclusion

Bitcoin market sentiment has a real but modest statistical relationship with trader performance in this dataset: it helps explain some of the variation in win rate and aggregate PnL across sentiment regimes, but it is not strong enough to reliably call individual trading days or to separate the two most extreme sentiment states from each other. The most actionable, well-supported findings are behavioral and risk-oriented rather than purely predictive: traders in this sample lean into Fear with more volume; Fear (not Greed) has produced the strongest realized results historically in this data; Extreme Fear is the weakest and highest-uncertainty regime; and Greed — despite unremarkable averages — has produced the single largest tail-risk loss in the sample. Sentiment should inform risk sizing and regime awareness, not serve as a standalone trading signal.

---

## Appendix: Reproducing This Report

```bash
pip install -r requirements.txt
python main.py          # regenerates all data, tables, and figures
pytest tests/ -v         # runs the data-quality sanity test suite
```

All figures referenced above are in `outputs/figures/`; all numeric tables and the full statistical test output (`statistical_analysis_report.json`) are in `outputs/tables/`.
